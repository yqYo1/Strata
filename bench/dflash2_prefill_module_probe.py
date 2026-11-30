"""Check bounded module attribution with the retained primary DFlash2 fixture.

Main-authored composition of the existing owned tools under repository LICENSE.
"""

import fcntl
import json
from pathlib import Path
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import dflash2_primary_retained as retained
import build_module_metadata_collector as metadata_build
import current_pti_admission as pti
import decode_window_trace as device_trace
import module_metadata
import module_timeline
import request_profile_reader as reader
import runtime_probe

primary = retained.checks
bank, builder, require = primary.bank, primary.builder, primary.require
validation = bank.basis.validation
THIS = str(Path(__file__).resolve().relative_to(bank.P))
PREVIOUS = 'dflash2_prefill_module_probe_v1'
KEY = 'dflash2_prefill_module_probe_v2'
ROOT = bank.B / KEY.replace('_', '-')
HOST_KEY = 'dflash2_prefill_module_host_probe_v1'
HOST_ROOT = bank.B / HOST_KEY.replace('_', '-')
METADATA_KEY = 'dflash2_prefill_module_metadata_probe_v1'
METADATA_ROOT = bank.B / METADATA_KEY.replace('_', '-')
METADATA_BUILD = '8890841c1'
TARGET = 'sycl_dflash2_test'
ORDER = ('control', 'trace')
MODULE_APIS = module_timeline.MODULE_APIS
LIMITS = dict(wall=120, cpu=120, rss_cap=4 << 30, text_cap=16 << 20,
              file_cap=64 << 20, total_cap=128 << 20)
PLAN = dict(scope='Reuse the exact primary executable fixture in one control and one active-from-exec '
                  'Level Zero host/device profile, with private caches and no metric request.',
            gate='Verify the original 16 cases, native/collector/provider identities, quiet validation, '
                 'closed ownership and no fresh fault. Require module calls and joined GPU kernels in the '
                 'same supervised RAW capture. Keep API and kernel service intervals separate.',
            limits='Fixture clock/schema and safety check only. Module API time can include cached loading '
                   'or JIT. Actual long-prefill contribution and observer overhead need matched model runs.')
HOST_PLAN = dict(scope='Reuse the closed exact primary control. Repeat the same fixture with only '
                      'Level Zero host calls enabled from exec, without device events or counters.',
                 gate='Require the same 16 numerical cases, original providers, quiet validation, '
                      'closed ownership, no fresh fault and timed module creation in the owned RAW lifetime.',
                 limits='Host callbacks only; this does not measure runtime attribution on the model.')
METADATA_PLAN = dict(HOST_PLAN,
    scope='Repeat the exact 16-case host trace with the bounded descriptor collector.',
    gate='Match every descriptor create interval and kernel count to the host timeline, '
         'and resolve the DFlash2 tile and tap kernel names against their live module IDs.')


def metadata_assets(dossier, original):
    receipt = dossier[metadata_build.KEY]
    old = json.loads(pti.blob(bank.P, METADATA_BUILD, str(pti.RESULT.relative_to(bank.P))))
    require(receipt == old[metadata_build.KEY] == bank.previous.read(metadata_build.ROOT / 'record.json')
            and receipt['stage'] == 'built' and receipt['passed'] and receipt['ownership_closed']
            and not receipt['active'], 'require the exact pinned metadata collector build')
    plan, generated = metadata_build.inputs(dossier, receipt['plan']['source_commit'])
    artifacts = receipt['artifacts']
    require(plan == receipt['plan'] and plan['original_collector']['artifacts'] == original
            and artifacts['unitrace']['sha256'] == original['unitrace']['sha256']
            and all((metadata_build.ROOT / name).read_bytes() == value for name, value in generated.items())
            and all(bank.sha(item['path']) == item['sha256'] and Path(item['path']).stat().st_size == item['bytes']
                    for item in artifacts.values()), 'metadata collector build inputs or artifacts changed')
    return artifacts, bank.signature(receipt)


def basis(*, metadata=False):
    selected = retained.baseline()
    native = bank.previous.read(retained.PRIMARY.ROOT / 'record.json')
    envelope = primary.parameters(native, selected['native_validation_probe'])
    proof = validation.committed(bank.RESULT, (primary.KEY,))
    require(proof['complete'] and proof['passed'] and proof['ownership_closed'] and not proof['active']
            and proof['build_sha256'] == envelope['build_sha256'] == selected['native_build_sha256'],
            'require the original closed same-build Arc fixture')
    dossier = pti.committed_json(pti.RESULT, bank.P)
    tools = pti.verify_tools(dossier)
    previous = dossier['unitrace_current_runtime_probe_v2']
    require(previous['complete'] and previous['passed'] and previous['ownership_closed']
            and not previous['active'] and previous['admission']['tools'] == tools
            and previous['driver'] == envelope['driver'] and previous['boot'] == envelope['boot'],
            'require this workstation’s current closed PTI probe and reviewed tooling')
    providers = bank.previous.read(Path(envelope['runtime_manifest']['path']))
    drivers = {str(Path(path).resolve()) for path in providers
               if Path(path).name.startswith('libze_intel_gpu.so.')}
    require(len(drivers) == 1, 'the qualified manifest must identify one Intel GPU provider')
    base = dict(envelope, level_zero_driver=next(iter(drivers)), fixture=native['binaries'][TARGET],
                tools=tools['artifacts'])
    if metadata:
        base['tools'], base['metadata_build_sha256'] = metadata_assets(dossier, base['tools'])
    return base


def source_pins(revision):
    paths = validation.git('ls-tree', '-r', '--name-only', revision, '--', 'bench', 'tools').decode().splitlines()
    names = [name for name in paths if name.endswith('.py')]
    names.extend(('AGENTS.md', 'docs/ARTIFACT_RETENTION.md', 'tools/sycl/measurement_environment.json'))
    require(THIS in names, 'commit the exact probe controller')
    return bank.stage.hashed(dict(bank.stage.source.blobs(bank.P, revision, names)))


def launch(row, arm, *, host_only=False, campaign=None):
    path = (campaign or (HOST_ROOT if host_only else ROOT)) / arm
    env = dict(row['environment'], TMPDIR=str(path / 'tmp'), XDG_CACHE_HOME=str(path / 'cache'),
               STRATA_MEASUREMENT_ROOT=str(path),
               UR_LOG_VALIDATION='level:warning;flush:warning;output:file,' + str(path / 'validation.log'))
    require(env['ZES_ENABLE_SYSMAN'] == '0' and env['UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD'] == '1'
            and env['EnableDirectSubmission'] == '0', 'preserve qualified pre-exec controls')
    argv = [row['fixture']['path'], '--supervised']
    if arm == 'trace':
        env.update(STRATA_UNITRACE_TARGET_PRELOAD=env.pop('LD_PRELOAD'), UNITRACE_SystemTime='1',
                   UNITRACE_FollowChildProcess='1', UNITRACE_TraceOutputDir=str(path / 'trace'))
        flags = ['--chrome-call-logging']
        if not host_only:
            flags.append('--chrome-kernel-logging')
        argv = [row['tools']['unitrace']['path'], *flags, '--chrome-event-buffer-size', '128', *argv]
    return argv, env


def compact(row):
    return dict({k: v for k, v in row.items() if k not in ('environment', 'sources')},
                source_inputs=dict(files=len(row['sources']), sha256=bank.signature(row['sources'])))


def save(row, root=ROOT, key=KEY):
    bank.stage.write(root / 'record.json', row)
    data = bank.previous.read(pti.RESULT)
    data[key] = compact(row)
    bank.stage.write(pti.RESULT, data)


def prepare():
    dossier = pti.committed_json(pti.RESULT, bank.P)
    require(not ROOT.exists() and KEY not in dossier, 'fresh bounded module probe only')
    previous = dossier[PREVIOUS]
    old_owner = bank.B / PREVIOUS.replace('_', '-') / 'control' / 'execution.json'
    old_execution = bank.previous.read(old_owner)
    old_command, = old_execution['commands']
    require(previous['stage'] == 'failed' and not previous['active'] and not previous['passed']
            and not old_execution['active'] and old_command['error'] == "KeyError('ZE_ENABLE_ALT_DRIVERS')"
            and old_command['direct_child_reaped'] and old_command['session_empty'] and not old_command['survivors'],
            'preserve the failed provider selection and its actual terminal owner receipt')
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    row = dict(basis(), stage='prepared', source_commit=revision, sources=source_pins(revision),
               plan=PLAN, budgets=LIMITS, outcomes=[], active=False, ownership_closed=True,
               complete=False, passed=False, launches={}, previous_attempt=dict(key=PREVIOUS,
               receipt_sha256=bank.sha(old_owner), reason='Require the pinned GPU provider without requiring an override.'))
    require(all(bank.sha(bank.P / name) == h for name, h in row['sources'].items()),
            'commit exact fixture controller and readers')
    for arm in ORDER:
        argv, env = launch(row, arm)
        row['launches'][arm] = dict(argv=argv, environment_sha256=bank.signature(env))
    ROOT.mkdir(mode=0o700)
    for arm in ORDER:
        for child in ('tmp', 'cache', 'trace'):
            (ROOT / arm / child).mkdir(mode=0o700, parents=True)
    save(row)


def prepare_host(*, metadata=False):
    dossier = pti.committed_json(pti.RESULT, bank.P)
    root, key, plan = ((METADATA_ROOT, METADATA_KEY, METADATA_PLAN) if metadata
                       else (HOST_ROOT, HOST_KEY, HOST_PLAN))
    require(not root.exists() and key not in dossier, 'fresh host-only module fixture required')
    closed = dossier[HOST_KEY if metadata else KEY]
    base = basis(metadata=metadata)
    expected_order = ('trace',) if metadata else ORDER
    require(retained.closed(closed, 'closed') and tuple(s['arm'] for s in closed['outcomes']) == expected_order
            and all(s['passed'] and not s['fresh_faults'] for s in closed['outcomes'])
            and all(closed[k] == base[k] for k in ('build_sha256', 'fixture', 'runtime_manifest',
                                                  'boot', 'driver', 'level_zero_driver'))
            and (metadata or closed['tools'] == base['tools']),
            'require the closed same-build module fixture reference')
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    row = dict(base, stage='prepared', source_commit=revision, sources=source_pins(revision),
               plan=plan, budgets=LIMITS, outcomes=[], active=False, ownership_closed=True,
               complete=False, passed=False, launches={}, reference_sha256=bank.signature(closed),
               reference_coverage=closed['outcomes'][0]['coverage'])
    require(all(bank.sha(bank.P / name) == h for name, h in row['sources'].items()),
            'commit exact host-only fixture and parser')
    argv, env = launch(row, 'trace', host_only=True, campaign=root)
    row['launches']['trace'] = dict(argv=argv, environment_sha256=bank.signature(env))
    root.mkdir(mode=0o700)
    for child in ('tmp', 'cache', 'trace'):
        (root / 'trace' / child).mkdir(mode=0o700, parents=True)
    save(row, root, key)


def summarize(trace, pid, begin, end):
    events = trace['traceEvents']
    require(type(events) is list and 0 < len(events) <= reader.MAX_EVENTS, 'bounded trace required')
    # The maintained window reader verifies the ownership joins and PCI lane.
    # It uses JSON floats for times; retain decimal conversion below for modules.
    window_events = [dict(e, ts=float(e['ts']), dur=float(e['dur']))
                     if e.get('ph') == 'X' and e.get('cat') in ('cpu_op', 'gpu_op') else e
                     for e in events]
    service = device_trace.summarize(window_events, native_pid=pid, begin_ns=begin, end_ns=end,
                                     capture_begin_ns=begin, capture_end_ns=end)
    spans = {name: [] for name in MODULE_APIS}
    for event in events:
        name = event.get('name')
        if event.get('cat') == 'cpu_op' and name in spans:
            require(event.get('pid') == pid and event.get('ph') == 'X', 'foreign or incomplete module call')
            start = reader.nanoseconds(event['ts'])
            stop = start + reader.nanoseconds(event['dur'])
            require(begin <= start <= stop <= end, 'module call outside the owned RAW capture')
            spans[name].append((start, stop))
    require(spans['zeModuleCreate'] and reader.union_ns(spans['zeModuleCreate']) > 0,
            'nonempty timed module creation required')
    first = min((reader.nanoseconds(e['ts']), reader.nanoseconds(e['dur']), e['name'])
                for e in events if e.get('ph') == 'X' and e.get('cat') == 'gpu_op'
                and device_trace.kind(e['name']) == 'kernel')
    require(begin <= first[0] < first[0] + first[1] <= end, 'first kernel outside owned capture')
    first_kernel = dict(start_from_capture_ns=first[0] - begin, service_ns=first[1], name=first[2][:512])
    return dict(first_kernel=first_kernel, module_apis={name: dict(calls=len(intervals),
                                      service_ns=sum(stop - start for start, stop in intervals),
                                      interval_union_ns=reader.union_ns(intervals))
                             for name, intervals in spans.items()}, device=service)


def mapped_providers(pid, row, env, arm):
    providers = bank.previous.read(Path(row['runtime_manifest']['path']))
    probe = row['native_validation_probe']
    expected = [probe['loader'], probe['library'], row['fixture']]
    if arm == 'trace':
        expected.append(row['tools']['libunitrace_tool.so'])
    allowed = {str(Path(path).resolve()): h for path, h in providers.items()}
    required = {row['level_zero_driver'],
                str(Path(env['UR_ADAPTERS_FORCE_LOAD']).resolve())}
    for file in expected:
        path = str(Path(file['path']).resolve())
        allowed[path] = file['sha256']
        required.add(path)
    actual = runtime_probe.executable_mappings(Path('/proc', str(pid), 'maps').read_text())
    require(required <= actual <= allowed.keys() and all(bank.sha(path) == allowed[path] for path in actual),
            'the live native fixture, collector or providers differ')
    return dict(files=len(actual), sha256=bank.signature({path: allowed[path] for path in sorted(actual)}))


def traced_session(root, pid, begin, end, *, host_only=False, metadata_log=None):
    files = list((root / 'trace').glob('*.json'))
    require(len(files) == 1 and 0 < files[0].stat().st_size <= LIMITS['file_cap'], 'one flushed bounded trace required')
    data = reader.load_json(files[0])
    if host_only:
        spans, host_count = module_timeline.read_intervals(data, pid, begin, end)
        trace = dict(module_apis=module_timeline.totals(spans), host_calls=host_count)
        if metadata_log is not None:
            modules = module_metadata.read(metadata_log, pid, begin, end)
            module_metadata.match(modules, spans['zeModuleCreate'])
            summary = module_metadata.summarize(modules)
            require(summary['kernels'] == len(spans['zeKernelCreate']), 'descriptor kernel count differs')
            names = [kernel['name'] for module in modules for kernel in module['kernels']]
            families = ('df2_q4_tile', 'df2_tap_rows')
            require(all(any(family in name for name in names) for family in families),
                    'expected DFlash2 kernel names missing from the descriptor join')
            trace['metadata'] = dict(summary, matched_kernel_families=list(families))
    else:
        trace = summarize(data, pid, begin, end)
    return dict(trace, sha256=bank.sha(files[0]), bytes=files[0].stat().st_size)

def execute(arm, *, host_only=False, metadata=False):
    campaign, key, order, plan = (HOST_ROOT, HOST_KEY, ('trace',), HOST_PLAN) if host_only else (ROOT, KEY, ORDER, PLAN)
    if metadata:
        require(host_only, 'metadata coverage requires host-only Chrome calls')
        campaign, key, plan = METADATA_ROOT, METADATA_KEY, METADATA_PLAN
    row = bank.previous.read(campaign / 'record.json')
    reference = validation.committed(pti.RESULT, (key,))
    require(compact(row) == reference and row['stage'] == ('prepared' if arm == order[0] else 'ready')
            and len(row['outcomes']) == order.index(arm) and not row['active']
            and row['ownership_closed'] and all(x['passed'] for x in row['outcomes']),
            'commit the preceding probe state and run in frozen order')
    require(source_pins(row['source_commit']) == row['sources']
            and all(bank.sha(bank.P / name) == h for name, h in row['sources'].items())
            and all(row[k] == v for k, v in basis(metadata=metadata).items())
            and row['plan'] == plan and row['budgets'] == LIMITS, 'probe source or qualification changed')
    if host_only:
        closed = validation.committed(pti.RESULT, (HOST_KEY if metadata else KEY,))
        require(row['reference_sha256'] == bank.signature(closed)
                and row['reference_coverage'] == closed['outcomes'][0]['coverage'], 'fixture reference changed')
    argv, env = launch(row, arm, host_only=host_only, campaign=campaign)
    root = campaign / arm
    require(row['launches'][arm] == dict(argv=argv, environment_sha256=bank.signature(env))
            and not (root / 'execution.json').exists(), 'changed or already used process plan')
    cursor, = [l.removeprefix('-- cursor: ') for l in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15).splitlines()
        if l.startswith('-- cursor: ')]
    outcome = dict(arm=arm, host_probe_accepted=False)
    owner = builder.ownership.Owner(root / 'owned', lambda: bank.stage.write(
        root / 'execution.json', dict(active=bool(owner.active), commands=owner.commands)))
    def interact(io, entry):
        lines = []
        while not lines or lines[-1] != 'DF2_WAIT':
            require(len(lines) < 24, 'unexpected fixture protocol')
            lines.append(io.line(seconds=90))
        primary.coverage(TARGET, '\n'.join(lines))
        outcome['providers'] = mapped_providers(entry['pid'], row, env, arm)
        io.send(b'QUIT\n')
        io.exit(20)

    try:
        begin = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        item, out, err = owner.run(arm, argv, env, root, interaction=interact, **LIMITS)
        end = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        require(builder.ownership.closed(item) and item['exit_code'] == 0,
                item.get('error') or 'bounded fixture or native ownership failed')
        errors = err.read_text()
        coverage = primary.coverage(TARGET, out.read_text())
        proof = validation.preload_evidence(errors, item['pid'])
        layer = root / 'validation.log'
        require(proof['loader'] == row['native_validation_probe']['loader']['path'] and
                (not layer.exists() or layer.stat().st_size == 0), 'quiet same-loader validation required')
        primary.device.diagnostics.diagnostics(errors, item['pid'])
        if arm == 'trace':
            expected = row['reference_coverage'] if host_only else row['outcomes'][0]['coverage']
            require(coverage == expected, 'observed fixture numerics differ')
            require(not re.search(r'(?i)(lost events|dropped events|trace.{0,16}overflow)', errors),
                    'collector reported lost events')
            outcome['trace'] = traced_session(root, item['pid'], begin, end,
                                              host_only=host_only, metadata_log=errors if metadata else None)
        outcome.update(coverage=coverage, validation=proof, native_exit_code=0,
                       capture_raw_ns=[begin, end], host_probe_accepted=True)
    except Exception as error:
        outcome['error'] = repr(error)
    finally:
        validation.finish(outcome, owner, cursor, row['boot'])
        outcome['passed'] &= outcome.get('driver_after') == row['driver']
        done = arm == 'trace' and outcome['passed']
        row['outcomes'].append(outcome)
        row.update(stage='closed' if done else 'ready' if outcome['passed'] else 'failed',
                   passed=done, complete=done, active=bool(owner.active),
                   ownership_closed=outcome['ownership_closed'])
        save(row, campaign, key)
    require(outcome['passed'], outcome.get('error', 'module fixture validation, driver or ownership failed'))
    print(arm + ' module-attribution fixture passes; commit the result.', flush=True)


if __name__ == '__main__':
    require(sys.executable == primary.bank.basis.reference.model.PYTHON
            and len(sys.argv) == 2 and sys.argv[1] in ('prepare', *ORDER, 'host-prepare', 'host-trace',
                                                     'metadata-prepare', 'metadata-trace'),
            'use pinned Python and a declared probe stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        if sys.argv[1] == 'prepare':
            prepare()
        elif sys.argv[1] == 'host-prepare':
            prepare_host()
        elif sys.argv[1] == 'host-trace':
            execute('trace', host_only=True)
        elif sys.argv[1] == 'metadata-prepare':
            prepare_host(metadata=True)
        elif sys.argv[1] == 'metadata-trace':
            execute('trace', host_only=True, metadata=True)
        else:
            execute(sys.argv[1])
