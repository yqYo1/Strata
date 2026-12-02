"""Check the B570 copy-only queue, dependencies and bounded cancellation."""

import fcntl
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_rolling_slot_build as build
import engine_once


bank, basis, require = build.bank, build.basis, build.require
P, B, RESULT, supervision = build.P, build.B, build.RESULT, build.supervision
validation = basis.validation
guards = bank.builder.guards
THIS = Path(__file__).resolve().relative_to(P).as_posix()
KEY = 'prefill_rolling_slot_data_v2'
ROOT = B / KEY.replace('_', '-')
BUDGET = dict(wall=45, cpu=45, rss_cap=2 << 30, text_cap=2 << 20,
              file_cap=2 << 20, total_cap=16 << 20)
BOOT = Path('/proc/sys/kernel/random/boot_id')
SYCL = '/opt/intel/oneapi/compiler/2026.2/lib/libsycl.so.9.0.0'
NEO = '/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1.17.39758'
SAFETY = dict(NEOReadDebugKeys='1', EnableDirectSubmission='0',
              UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD='1', ZES_ENABLE_SYSMAN='0',
              STRATA_SYCL_PREFILL_SAME_QUEUE='1', STRATA_SYCL_VERIFY_NATIVE_CAPTURE='0')
RUNTIME_KEYS = ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH', 'ONEAPI_DEVICE_SELECTOR',
                'UR_ADAPTERS_FORCE_LOAD', 'SYCL_CACHE_PERSISTENT', *SAFETY)
SUMMARY = re.compile(r'rolling slot metadata PASS compute_group=0 compute_index=0 '
                     r'stock_group=(\d+) stock_index=(\d+) explicit_copy_group=1 explicit_copy_index=0 '
                     r'application_enqueues=0')
PAYLOADS = {'small': 1510400, 'large': 2662400}
CASES = [('metadata', ['metadata']), *((f'{schedule}-{shape}', [schedule, shape])
         for shape in PAYLOADS for schedule in ('serial', 'overlap', 'cancel')),
         *((f'profile-{schedule}-{shape}', [schedule, shape, 'profile'])
           for shape in PAYLOADS for schedule in ('serial', 'overlap'))]
INTERVAL = re.compile(r'rolling slot interval expert=(\d+) tick_ns=(\d+) copy_ns=(\d+) '
                      r'consumer_ns=(\d+) overlap_ns=(\d+)')


def plan(revision):
    receipt = validation.committed(RESULT, (build.KEY,))
    require(receipt == bank.previous.read(build.ROOT / 'record.json') and
            receipt['stage'] == 'built' and receipt['passed'] and receipt['complete'] and
            receipt['ownership_closed'] and not receipt['active'], 'commit the exact closed fixture build')
    require(build.source_inputs(receipt['source_commit']) == receipt['source_inputs'], 'fixture source changed')
    actual = bank.previous.read(build.ROOT / 'actual-inputs.json')
    require(bank.signature(actual) == receipt['actual_inputs_sha256'] and
            len(actual) == receipt['actual_inputs_count'] and
            all(bank.sha(path) == sha for path, sha in (actual | receipt['objects']).items()),
            'fixture compiler input or object changed')
    binary = receipt['binary']
    require(bank.sha(binary['path']) == binary['sha256'] and
            Path(binary['path']).stat().st_size == binary['bytes'], 'fixture executable changed')
    sources = {}
    for name, original in bank.stage.source.blobs(P, revision, (THIS, 'tools/sycl/engine_once.py',
                                                               'tools/sycl/ur_validation.py')):
        require((P / name).read_bytes() == original, 'commit exact metadata input: ' + name)
        sources[name] = bank.sha(P / name)

    speed = validation.committed(bank.RESULT, (build.TIMING_KEY,))
    current = bank.previous.read(B / build.TIMING_KEY.replace('_', '-') / 'record.json')
    template = current['environment_template']
    require(bank.signature(template) == speed['environment_template_sha256'] and
            all(template[name] == value for name, value in SAFETY.items()), 'qualified GPU environment changed')
    require(guards.driver_guard() == speed['driver'] and BOOT.read_text().strip() == speed['boot'],
            'current Xe boot/driver differs')
    manifest = speed['runtime_manifest']
    require(manifest == receipt['runtime_manifest'] and bank.sha(manifest['path']) == manifest['sha256'],
            'runtime inventory differs from the build')
    providers = bank.previous.read(Path(manifest['path']))
    probe = speed['native_validation_probe']
    required = {str(Path(p).resolve()) for p in (SYCL, NEO, build.L0, template['UR_ADAPTERS_FORCE_LOAD'],
                                                 probe['library']['path'], probe['loader']['path'])}
    providers[str(Path(probe['library']['path']).resolve())] = probe['library']['sha256']
    require(required <= providers.keys() and all(bank.sha(p) == providers[p] for p in required),
            'current provider bytes differ')

    parent = {name: template[name] for name in RUNTIME_KEYS}
    parent.update(CUDA_MODULE_LOADING='EAGER', LD_DEBUG='libs',
                  UR_ENABLE_LAYERS='UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION')
    env = engine_once.native_environment({'native_validation_probe': probe}, parent)
    row = dict(source_commit=revision, sources=sources, native_source_commit=receipt['native_source_commit'],
               fixture_build_sha256=bank.signature(receipt), binary=binary, runtime_manifest=manifest,
               environment=env, boot=speed['boot'], driver=speed['driver'], probe=probe,
               cases=[dict(label=label, command=[binary['path'], *args]) for label, args in CASES],
               expected_providers=sorted(required), budgets=BUDGET,
               scope='Metadata, six data cases, then four device timestamp cases on the same fixed work. '
                     'Verify the dependency edges and quantify interval overlap separately from speed.')
    return row, providers


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    result = bank.previous.read(RESULT)
    result[KEY] = row
    bank.stage.write(RESULT, result)


def prepare():
    require(not ROOT.exists() and KEY not in validation.committed(RESULT), 'fresh copy-only fixture gate required')
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    row, _ = plan(revision)
    ROOT.mkdir(mode=0o700)
    for label, _ in CASES:
        for name in ('tmp', 'cache'):
            (ROOT / label / name).mkdir(parents=True, mode=0o700)
    save(dict(row, stage='prepared', results=[], active=False, passed=False, complete=False, ownership_closed=True))


def check_case(result, out, err, row, allowed, case):
    root = ROOT / case['label']
    require(supervision.closed(result) and result['exit_code'] == 0, 'copy-only fixture process failed')
    stderr = err.read_text()
    proof = validation.preload_evidence(stderr, result['pid'])
    require(Path(proof['loader']).resolve() == Path(row['probe']['loader']['path']).resolve(),
            'actual pre-main loader differs')
    initialized = {str(Path(name.strip()).resolve()) for name in
                   re.findall(r'^\s*\d+:\s+calling init:\s*(/[^\n]+)$', stderr, re.M)}
    require(set(row['expected_providers']) <= initialized and
            all(bank.sha(p) == allowed.get(p) for p in initialized), 'actual initialized provider differs')
    trace = (root / 'ur.trace').read_text()
    warnings = root / 'validation.log'
    created = re.findall(r'^\s*<--- urQueueCreateWithNativeHandle\(.*?\.phQueue = 0x[0-9a-f]+ '
                         r'\((0x[0-9a-f]+)\)\) -> UR_RESULT_SUCCESS;', trace, re.M)
    require(len(created) == 1 and (not warnings.exists() or not warnings.read_bytes().strip()),
            'native queue trace or validation differs')
    observed = dict(label=case['label'], native_exit_code=0, initialized_providers=len(initialized),
                    preload=proof, copy_group=1, copy_index=0)
    text = out.read_text().strip()
    if case['label'] == 'metadata':
        line = SUMMARY.fullmatch(text)
        require(line and 'urEnqueue' not in trace and line.group(1, 2) == ('0', '0'), 'metadata coverage differs')
        return dict(observed, application_enqueues=0, stock_group=0, compute_group=0)
    _, schedule, shape, *profile = case['command']
    payload = PAYLOADS[shape]
    copies, completed = (2, 0) if schedule == 'cancel' else (3, 3)
    *intervals, summary = text.splitlines()
    require(summary == (f'rolling slot safety PASS schedule={schedule} bytes={payload} copies={copies} '
                        f'completed={completed} copy_group=1 copy_index=0'), 'packed data or guard coverage differs')
    copy_events = re.findall(r'^\s*<--- urEnqueueUSMMemcpy\(\.hQueue = (0x[0-9a-f]+),.*?\.size = (\d+),'
                             r'.*?\) -> UR_RESULT_SUCCESS;', trace, re.M)
    packed = [queue for queue, size in copy_events if int(size) == payload]
    require(packed == created * copies, 'expected packed upload calls on the explicit queue absent')
    outcome = dict(observed, schedule=schedule, payload_bytes=payload, packed_uploads=copies,
                   completed_experts=completed, source_packed_scratch_tail_and_guards_checked=True)
    if not profile:
        require(not intervals, 'unplanned device timestamps')
        return outcome
    require(len(intervals) == 2 and 'urEventGetProfilingInfo' in trace, 'device profiling receipts absent')
    clocks = []
    for i, line in enumerate(intervals):
        m = INTERVAL.fullmatch(line)
        require(m, 'unexpected device interval receipt')
        expert, tick, copy, consumer, overlap = map(int, m.groups())
        require(expert == i and 0 < tick <= 1000 and copy > 0 and consumer > 0 and overlap <= min(copy, consumer),
                'device interval bounds differ')
        require(schedule != 'serial' or overlap <= 2 * tick, 'serialized arm reports intersecting actions')
        clocks.append(dict(expert=expert, tick_ns=tick, copy_ns=copy, consumer_ns=consumer, overlap_ns=overlap))
    return dict(outcome, intervals=clocks, observed_overlap=any(v['overlap_ns'] > 2 * v['tick_ns'] for v in clocks))


def run():
    row = bank.previous.read(ROOT / 'record.json')
    planned, allowed = plan(row['source_commit'])
    require(row['stage'] == 'prepared' and row == validation.committed(RESULT, (KEY,)) and
            all(row[key] == value for key, value in planned.items()), 'commit the exact fixture gate before execution')
    require(not (ROOT / 'ownership.json').exists(), 'one fixture attempt per plan')
    owner = supervision.Owner(ROOT / 'owned', lambda: bank.stage.write(ROOT / 'ownership.json', owner.commands))
    row['active'] = True
    save(row)
    try:
        for case in row['cases']:
            label = case['label']
            root = ROOT / label
            text = subprocess.check_output(['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'],
                                           timeout=15, text=True)
            cursor, = re.findall(r'^-- cursor: (.+)$', text, re.M)
            env = dict(row['environment'], TMPDIR=str(root / 'tmp'), XDG_CACHE_HOME=str(root / 'cache'),
                       UR_LOG_TRACING='level:info;flush:info;output:file,' + str(root / 'ur.trace'),
                       UR_LOG_VALIDATION='level:warning;flush:warning;output:file,' + str(root / 'validation.log'))
            observed = dict(label=label)
            try:
                result, out, err = owner.run(label, case['command'], env, P, **BUDGET)
                require(bank.sha(row['binary']['path']) == row['binary']['sha256'], 'fixture executable changed')
                observed.update(check_case(result, out, err, row, allowed, case), host_probe_accepted=True)
            finally:
                validation.finish(observed, owner, cursor, row['boot'])
                row['results'].append(observed)
            require(observed['passed'] and observed['driver_after'] == row['driver'], 'case or Xe closure failed: ' + label)
            save(row)
            print('rolling-slot', label, 'closed', flush=True)
    except BaseException as error:
        row['error'] = str(error)
    finally:
        row['active'] = False
        row['ownership_closed'] = owner.active is None and all(supervision.closed(entry) for entry in owner.commands)
        row['passed'] = row['ownership_closed'] and 'error' not in row and len(row['results']) == len(CASES)
        row['complete'] = row['passed']
        row['stage'] = 'closed' if row['passed'] else 'failed'
        if row['passed']:
            row['positive_overlap_shapes'] = [v['payload_bytes'] for v in row['results']
                                              if v.get('observed_overlap') and v['schedule'] == 'overlap']
        save(row)
    print(f"rolling-slot data fixture {row['stage']}", flush=True)
    return int(not row['passed'])


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'run'),
            'use the pinned Python and a declared fixture stage')
    with (B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guards.no_model_owners([])
        if action == 'prepare':
            prepare()
        else:
            raise SystemExit(run())
