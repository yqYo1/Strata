#!/usr/bin/env python3
"""Check VTune GPU characterization on the retained ordinary graph fixture."""

import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import select
import sys
import time

sys.dont_write_bytecode = True
CHECKOUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CHECKOUT / 'tools/sycl'))
import profile_compat_device as retained

B, RESULT, adapter = retained.B, retained.RESULT, retained.adapter
KEY = 'compat_profile_vtune_v1'
ROOT = B / 'compat-profile-vtune-v1'
RECORD = ROOT / 'record.json'
VTUNE_HOME = Path('/opt/intel/oneapi/vtune/2026.6')
VTUNE = VTUNE_HOME / 'bin64/vtune'
SOURCE = ('tools/sycl', Path(__file__).resolve().relative_to(CHECKOUT).as_posix())
ARMS = ('direct', 'vtune')
BUDGET = dict(wall=150, cpu=100, rss_cap=3 << 30, text_cap=2 << 20,
              file_cap=32 << 20, total_cap=96 << 20)
MARKERS = (
    'route=compat-ordinary profile=0',
    'graph_nodes=2 native_recording=0 profiled_instantiate=0',
    'clean_replays=3 kernels=6 readbacks=3 numerical=PASS guards=PASS',
    'post_window_replays=1 kernels=2 readbacks=1 numerical=PASS guards=PASS',
    'fixture_status=PASS mode=compat-profile-window checked_teardown=PASS',
)
require, digest, write, signature = retained.require, retained.digest, retained.write, retained.active.signature


def environment(basis, arm):
    return {k: v.replace(str(retained.ROOT), str(ROOT / arm))
            for k, v in basis['environment'].items() if not k.startswith('UNITRACE_')}


def under_vtune(path):
    candidate = Path(path)
    return candidate.is_absolute() and candidate.resolve().is_relative_to(VTUNE_HOME.resolve())


def native_environment(row, arm, inherited):
    base = row['environments'][arm]
    native = adapter.engine_once.native_environment(row['basis'], base)
    if arm == 'direct':
        return native
    for key, value in base.items():
        supplied = inherited.get(key, '')
        if key in ('LD_LIBRARY_PATH', 'PATH'):
            # Permit the collector's own paths while preserving provider order.
            pieces = supplied.split(':')
            native[key] = ':'.join([value, *(path for path in pieces if under_vtune(path))])
            supplied = ':'.join(path for path in pieces if not under_vtune(path))
        require(supplied == value, 'VTune changed the fixture environment: ' + key)
    extra = {k: v for k, v in inherited.items() if k not in base and k != 'LD_PRELOAD'}
    tracing_layer = extra.pop('ZE_ENABLE_TRACING_LAYER', None)
    if tracing_layer is not None:
        require(tracing_layer == '1', 'VTune supplied an invalid Level Zero tracing switch')
        native['ZE_ENABLE_TRACING_LAYER'] = tracing_layer
    require(not any(k.startswith(('LD_', 'UR_', 'ZE_', 'SYCL_', 'STRATA_', 'UNITRACE_'))
                    for k in extra), 'unplanned loader or runtime switch from VTune')
    preloads = inherited.get('LD_PRELOAD', '').replace(' ', ':').split(':')
    preloads = [path for path in preloads if path]
    require(all(under_vtune(path) and Path(path).is_file() for path in preloads),
            'unexpected VTune preload')
    return dict(native, **extra, LD_PRELOAD=':'.join([native['LD_PRELOAD'], *preloads]))


def basis():
    value = retained.basis()
    return {k: v for k, v in value.items() if k not in ('assets', 'pti_revision')}


def external_inputs():
    return [dict(path=str(path), sha256=digest(path)) for path in (VTUNE, Path(sys.executable))]


def commands(binary):
    result = ROOT / 'vtune/result'
    return dict(direct=[binary], vtune=[str(VTUNE), '-collect', 'gpu-hotspots',
                '-knob', 'gpu-profiling-mode=characterization',
                '-knob', 'characterization-mode=global-memory-accesses',
                '-knob', 'dump-compute-task-binaries=false',
                '-knob', 'collect-programming-api=true',
                '-data-limit', '24', '-r', str(result), '-no-summary', '-return-app-exitcode', '--',
                sys.executable, '-B', str(Path(__file__).resolve()), 'native'],
                report=[str(VTUNE), '-report', 'hotspots', '-r', str(result),
                        '-group-by', 'computing-task', '-format', 'csv', '-q'])


def compact(row):
    result = {k: v for k, v in row.items() if k not in ('basis', 'environments', 'source')}
    result['basis_sha256'] = signature(row['basis'])
    result['environment_sha256'] = {k: signature(v) for k, v in row['environments'].items()}
    result['source'] = {k: v for k, v in row['source'].items() if k != 'source_sha256'}
    result['binary'] = row['basis']['binary']
    return result


def save(row):
    write(RECORD, row)
    results = json.loads(RESULT.read_text())
    results[KEY] = compact(row)
    write(RESULT, results)


def prepare():
    require(not ROOT.exists() and KEY not in adapter.validation.committed(RESULT), 'fresh VTune plan required')
    inputs = basis()
    source = adapter.source.pin(CHECKOUT, SOURCE)
    require(SOURCE[1] in source['source_sha256'], 'commit the VTune controller first')
    plan = dict(basis=inputs, source=source,
                external_inputs=external_inputs(), budget=BUDGET,
                commands=commands(inputs['binary']['path']),
                environments={arm: environment(inputs, arm) for arm in ARMS},
                order=list(ARMS), outcomes={}, stage='prepared',
                qualification='Require both checked fixture runs with quiet runtime and no fresh Xe faults. '
                              'Require four reported instances of each fixture kernel for task coverage. '
                              'Any reported counters still need a sustained-work calibration.')
    ROOT.mkdir(mode=0o700)
    for arm in ARMS:
        (ROOT / arm).mkdir(mode=0o700)
        for folder in ('tmp', 'cache'):
            (ROOT / arm / folder).mkdir(mode=0o700)
    save(plan)


def verify(row, arm):
    require(adapter.validation.committed(RESULT, (KEY,)) == compact(row)
            and row['stage'] == ('prepared' if arm == 'direct' else 'direct')
            and list(row['outcomes']) == list(ARMS[:ARMS.index(arm)]),
            'commit the exact predecessor before launching the isolated fixture')
    pin = row['source']
    live = adapter.source.pin(CHECKOUT, SOURCE)
    require(all(live[k] == pin[k] for k in ('count', 'aggregate_sha256', 'source_sha256'))
            and {name: hashlib.sha256(raw).hexdigest() for name, raw in adapter.source.blobs(
                CHECKOUT, pin['revision'], pin['source_sha256'])} == pin['source_sha256'],
            'fixture controller inputs changed')
    inputs = basis()
    require(inputs == row['basis'] and external_inputs() == row['external_inputs']
            and row['commands'] == commands(inputs['binary']['path'])
            and row['budget'] == BUDGET and row['environments'][arm] == environment(inputs, arm),
            'fixture, VTune or command changed')


def fixture_process(io, entry, row, arm, result):
    binary = Path(row['basis']['binary']['path'])
    for phase in adapter.PHASES:
        while not (line := io.line(25)).startswith('COMPAT_PROFILE_GATE '):
            pass
        require(line == 'COMPAT_PROFILE_GATE ' + phase, 'native gate sequence changed')
        deadline = time.monotonic() + 2
        matches = []
        while not matches and time.monotonic() < deadline:
            io.poll()
            for identity in entry['owners']:
                proc = Path('/proc') / str(identity['pid'])
                live = adapter.ownership.identity(identity['pid'])
                if (live and live['sid'] == entry['pid'] and live['start_ticks'] == identity['start_ticks']
                        and (proc / 'exe').resolve() == binary.resolve()):
                    matches.append((proc, identity))
            if not matches:
                time.sleep(.03)
        require(len(matches) == 1, 'one exact fixture must be owned at each gate')
        proc, identity = matches[0]
        require(result.get('fixture', identity) == identity and
                (proc / 'cmdline').read_bytes().split(b'\0')[:-1] == [os.fsencode(binary)],
                'fixture identity or arguments changed')
        actual = dict(v.split('=', 1) for v in (proc / 'environ').read_text().split('\0') if '=' in v)
        expected = adapter.engine_once.native_environment(row['basis'], row['environments'][arm])
        validation_preload = expected.pop('LD_PRELOAD')
        preloads = actual.pop('LD_PRELOAD', '').split(':')
        require(preloads[0] == validation_preload
                and all(arm == 'vtune' and under_vtune(path) for path in preloads[1:]),
                'fixture preload changed')
        if arm == 'vtune':
            for key in ('LD_LIBRARY_PATH', 'PATH'):
                base_path = expected[key].split(':')
                actual_path = actual[key].split(':')
                require(actual_path[:len(base_path)] == base_path and
                        all(under_vtune(path) for path in actual_path[len(base_path):]),
                        'fixture provider search order changed')
                expected[key] = actual[key]
        require(all(actual.get(k) == v for k, v in expected.items()), 'fixture safety environment changed')
        providers = adapter.profile.d.runtime.executable_mappings((proc / 'maps').read_text())
        allowed = row['basis']['runtime_files']
        require(all(path in allowed or path == str(binary) or (arm == 'vtune' and under_vtune(path))
                    for path in providers), 'fixture loaded an unqualified runtime provider')
        if phase == 'before-runtime':
            stderr = (ROOT / arm / 'owned' / (arm + '.stderr')).read_text()
            proof = adapter.validation.preload_evidence(stderr, identity['pid'])
            require(proof['loader'] == row['basis']['native_validation_probe']['loader']['path'],
                    'fixture did not initialize the expected validation loader')
        if phase == 'before-exit':
            require({validation_preload, row['basis']['native_validation_probe']['loader']['path'],
                     expected['ZE_ENABLE_ALT_DRIVERS']} <= providers, 'missing qualified runtime provider')
        result['fixture'] = identity
        result['gates'].append(phase)
        io.send(b'X')
    io.proc.stdin.close()
    deadline = time.monotonic() + 40
    while not io.exit_watch.poll(0) or not io.eof:
        io.poll()
        require(time.monotonic() < deadline, 'fixture or VTune result drain did not close')
        if select.select([io.proc.stdout], [], [], .02)[0]:
            io.read()
            require(b'COMPAT_PROFILE_GATE ' not in io.pending, 'unexpected additional fixture gate')
            io.pending.clear()
    io.exit(1)


def report_fields(stdout):
    report = csv.DictReader(stdout.splitlines())
    columns = report.fieldnames or []
    count_columns = [name for name in columns if name.strip().casefold().endswith('instance count')]
    by_kernel = {}
    for row in report:
        name = row.get(columns[0], '') or ''
        for kernel in adapter.NAMES:
            if kernel in name:
                require(kernel not in by_kernel, 'duplicate reported compute task: ' + kernel)
                by_kernel[kernel] = row
    counts = {}
    if len(count_columns) == 1:
        for kernel, row in by_kernel.items():
            raw = (row[count_columns[0]] or '').replace(',', '').strip()
            if raw.isdecimal():
                counts[kernel] = int(raw)
    counters = [column for column in columns
                if re.search(r'\b(?:l3|vram|gddr|dram|slm|eu|bandwidth|transactions)\b', column, re.I)
                and any(re.search(r'\d', row.get(column) or '') for row in by_kernel.values())]
    return dict(task_names=list(by_kernel), instance_counts=counts, populated_counter_columns=counters,
                task_coverage=counts == dict.fromkeys(adapter.NAMES, 4),
                sustained_counter_calibration=False)


def run(arm):
    row = json.loads(RECORD.read_text())
    verify(row, arm)
    root = ROOT / arm
    result = dict(gates=[], host_probe_accepted=False)
    owner = adapter.ownership.Owner(root / 'owned')
    owner.persist = lambda: write(root / 'execution.json', dict(
        result, active=owner.active is not None, commands=owner.commands))
    fault_cursor = adapter.profile.cursor()
    env = row['environments'][arm]
    if arm == 'direct':
        env = native_environment(row, arm, {})
    try:
        entry, out, err = owner.run(arm, row['commands'][arm], env, CHECKOUT,
            interaction=lambda io, entry: fixture_process(io, entry, row, arm, result), **BUDGET)
        result['exit_code'] = entry.get('exit_code')
        if entry.get('error'):
            result.update(owner_error=entry['error'], cleanup_used=bool(entry.get('cleanup')))
        stderr = err.read_text()
        stdout = out.read_text()
        if arm == 'vtune':
            result['collector_diagnostics'] = [line[:512] for line in (stderr + '\n' + stdout).splitlines()
                if line.startswith('vtune:') and re.search(r'warning|error|failed|permission', line, re.I)][:8]
        require(adapter.ownership.closed(entry) and entry['exit_code'] == 0
                and tuple(result['gates']) == adapter.PHASES
                and all(stdout.count(marker) == 1 for marker in MARKERS)
                and not re.search(r'UR_RESULT_ERROR_|ZE_RESULT_ERROR_|\[(?:WARNING|ERROR)\]', stderr)
                and not ((root / 'validation.log').exists() and (root / 'validation.log').stat().st_size),
                'fixture execution, numerics, runtime or teardown failed')
        result['validation'] = adapter.validation.preload_evidence(stderr, result['fixture']['pid'])
        require(result['validation']['loader'] == row['basis']['native_validation_probe']['loader']['path'],
                'the qualified runtime loader did not initialize')
        result['fixture_passed'] = True
        if arm == 'vtune':
            entry, out, _ = owner.run('report', row['commands']['report'], env, CHECKOUT,
                                     **dict(BUDGET, wall=45))
            require(adapter.ownership.closed(entry) and entry['exit_code'] == 0,
                    'VTune did not produce a computing-task report')
            result['report'] = report_fields(out.read_text())
        result['host_probe_accepted'] = True
    except BaseException as error:
        result['error'] = repr(error)
        raise
    finally:
        adapter.validation.finish(result, owner, fault_cursor, row['basis']['boot'])
        result['output_bytes'] = adapter.ownership.artifact_bytes(ROOT)
        result['passed'] &= (result.get('driver_after') == row['basis']['driver']
                             and result['output_bytes'] <= BUDGET['total_cap'])
        row['outcomes'][arm] = result
        row['stage'] = ('closed' if arm == 'vtune' else 'direct') if result['passed'] else 'failed'
        save(row)
    require(result['passed'], 'fixture or collector closure failed')


if __name__ == '__main__':
    action, = sys.argv[1:]
    if action == 'native':
        plan = json.loads(RECORD.read_text())
        receipt = json.loads((ROOT / 'vtune/execution.json').read_text())
        collector, = receipt['commands']
        anchor = adapter.ownership.identity(collector['pid'])
        require(receipt['active'] and collector['argv'] == plan['commands']['vtune']
                and anchor and anchor['start_ticks'] == collector['direct_identity']['start_ticks']
                and anchor['pid'] == os.getsid(0)
                and adapter.validation.committed(RESULT, (KEY,)) == compact(plan),
                'the native handoff requires the active owner and its committed launch')
        executable = plan['basis']['binary']
        require(digest(executable['path']) == executable['sha256'], 'the exact fixture changed')
        os.execve(executable['path'], [executable['path']], native_environment(plan, 'vtune', os.environ))
    require(action in ('prepare', *ARMS), 'select one isolated profiling stage')
    with (B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        adapter.guards.no_model_owners([])
        prepare() if action == 'prepare' else run(action)
