"""Check QSA query packing on the fixture and both decode selections."""

import fcntl
from hashlib import sha256
import math
from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_qsa_grid_admission as suite
import dflash2_decode_query_drafter_build as build


bank, basis, primary, require = suite.bank, suite.basis, suite.primary, suite.require
validation = basis.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_qsa_query_pack_admission_v3'
ROOT = bank.B / KEY.replace('_', '-')
FLAG = 'STRATA_SYCL_DECODE_QSA_PACK_QUERIES'
REFERENCE, PACKED = 'reference', 'packed'
GRAPH_ARMS = ('pitched', PACKED, PACKED, 'pitched', 'pitched', PACKED)
GRAPH_ORDER = tuple(f'graph-{arm}-{index}' for index, arm in enumerate(GRAPH_ARMS))
ORDER = ('component', 'graph-smoke', *GRAPH_ORDER, REFERENCE, PACKED)
LAYERS, INPUT, OUTPUT = 12, 82, 32
GRAPH_BATCHES, GRAPH_WINDOWS, GRAPH_MIN_MS = 5, 512, 10.0
GRAPH_SMOKE_CALLS = {
    'urCommandBufferAppendUSMMemcpyExp': 96 * LAYERS,
    'urCommandBufferAppendKernelLaunchWithArgsExp': LAYERS,
    'urEnqueueCommandBufferExp': 2 * LAYERS,
}
CAPTURE = re.compile(r'^strata verify: captured the (\d+)-token window in (\d+) event-completed segments$', re.M)
PHASE = re.compile(r'^strata verify: phase=(prompt|decode) tokens=(\d+) q6_reference_calls=\d+ q6_columns_calls=\d+$', re.M)
PACK = re.compile(r'^strata verify QSA_QUERY_PACK: phase=decode tokens=4 calls=(\d+)$', re.M)
CLOCK = re.compile(r'^strata verify: capture (\d+) tokens (\d+\.\d+) ms, free VRAM (\d+\.\d+) MiB$', re.M)
PLAN = dict(order=list(ORDER), input=INPUT, output=OUTPUT,
            scope='Run the same-build attention fixture under API tracing and validation. Compare isolated '
                  'query copy graph clocks without observers in three independent counterbalanced pairs. '
                  'Then run the short thinking-enabled target request in independent DFlash2 processes.',
            graph_gate='12 separate width-four layer captures and five batches of 512 completed replays per process. '
                       'Keep capture, first replay and warmed replay separate. Require parity and guards, each batch '
                       'at least 10 ms and timer overhead at most 1% of each clock. Advance if startup or replay is '
                       'faster in all three pairs. Disable persistent SYCL and NEO caches in each clean process. '
                       'Shared scratch makes this a component result.',
            checks='Require exact fixture exit, successful pinned UR command-buffer call counts, '
                   'checked runtime and owners, unchanged boot and driver, '
                   'real width-four decode captures with zero or twelve packed calls, and short output-ID '
                   'and draft-count parity. Capture times here are diagnostic.',
            stop='Stop at any input, output, route, provider, ownership or new Xe fault mismatch.')


def capture_routes(text, arm):
    captures = list(CAPTURE.finditer(text))
    routes = []
    checked_markers = 0
    for i, capture in enumerate(captures):
        end = captures[i + 1].start() if i + 1 < len(captures) else len(text)
        section = text[capture.end():end]
        phase, = PHASE.findall(section)
        clock, = CLOCK.findall(section)
        width, segments = map(int, capture.groups())
        capture_ms = float(clock[1])
        require(int(phase[1]) == int(clock[0]) == width and capture_ms > 0, 'invalid capture, phase or clock')
        packed_calls = PACK.findall(section)
        if phase[0] == 'decode' and width == 4:
            require(segments == 49 and packed_calls == [str(LAYERS if arm == PACKED else 0)],
                    'wrong four-token query packing capture')
            checked_markers += 1
        else:
            require(not packed_calls, 'query packing must be absent outside the width-four decode capture')
        routes.append(dict(phase=phase[0], width=width, segments=segments, packed_calls=int(packed_calls[0])
                           if packed_calls else 0, capture_ms=capture_ms, free_vram_mib=float(clock[2])))
    require(checked_markers > 0 and checked_markers == text.count('strata verify QSA_QUERY_PACK:'),
            'missing or unbound width-four query packing capture')
    return routes


def graph_cost(stdout, arm):
    lines = stdout.splitlines()
    require(len(lines) == GRAPH_BATCHES + 2 and lines[-1] == 'query_copy_parity=passed',
            'missing graph-cost output or bit-exact payload and guard check')
    capture = lines[0].split()
    require(capture[:4] == ['query_copy_capture', f'arm={arm}', 'rows=96', f'layers={LAYERS}']
            and [token.partition('=')[0] for token in capture[4:]] == ['ms', 'first_replay_ms', 'timer_ms'],
            'invalid graph capture scope')
    capture_ms, first_ms, timer_ms = (float(token.split('=', 1)[1]) for token in capture[4:])
    require(all(math.isfinite(x) for x in (capture_ms, first_ms, timer_ms))
            and 0 < timer_ms <= min(capture_ms, first_ms) / 100,
            'capture timer overhead or interval is invalid')
    replay_ms = []
    for batch, line in enumerate(lines[1:-1]):
        fields = line.split()
        require(fields[:4] == ['query_copy_replay', f'arm={arm}', f'batch={batch}', f'windows={GRAPH_WINDOWS}']
                and len(fields) == 5 and fields[4].startswith('ms='), 'invalid completed graph batch')
        ms = float(fields[4][3:])
        require(math.isfinite(ms) and ms >= GRAPH_MIN_MS and timer_ms <= ms / 100,
                'graph replay is below its time or timer-overhead floor')
        replay_ms.append(ms)
    return dict(capture_ms=capture_ms, first_replay_ms=first_ms, timer_ms=timer_ms, replay_ms=replay_ms)


def graph_decision(outcomes):
    pairs = []
    for reference, candidate in ((0, 1), (3, 2), (4, 5)):
        a, b = (outcomes[GRAPH_ORDER[i]]['copy_graph_cost'] for i in (reference, candidate))
        pairs.append(dict(startup=(b['capture_ms'] + b['first_replay_ms']) / (a['capture_ms'] + a['first_replay_ms']),
                          replay=statistics.median(b['replay_ms']) / statistics.median(a['replay_ms'])))
    return dict(pairs=pairs, eligible=any(all(pair[clock] < 1 for pair in pairs) for clock in ('startup', 'replay')))


def graph_smoke(stdout, trace):
    require(stdout.strip() == 'query_copy_parity=passed', 'the graph payload or guard differs')
    calls = {}
    for name, expected in GRAPH_SMOKE_CALLS.items():
        started = len(re.findall(rf'^[ \t]*---> {name}$', trace, re.M))
        succeeded = len(re.findall(rf'^[ \t]*<--- {name}\([^\n]* -> UR_RESULT_SUCCESS;[ \t]*$', trace, re.M))
        require(started == succeeded == expected, 'wrong completed command-buffer count for ' + name)
        calls[name] = succeeded
    return calls


def native_build():
    native = bank.previous.read(build.ROOT / 'record.json')
    build.check(native, historical=True)
    return native, bank.signature(build.builder.compact(native))


def inputs(revision):
    reference = build.retained.baseline()
    native, identity = native_build()
    require(native['base_binary'] == reference['binary'] and native['base_build_sha256'] == reference['native_build_sha256'],
            'the candidate and primary fallback receipt differ')
    pins = primary.experiment().pins(revision)
    for name in (THIS, suite.THIS, build.THIS, 'tools/sycl/check_dflash2_model.py',
                 'tools/sycl/engine_once.py', 'tools/sycl/ur_validation.py'):
        require((bank.P / name).read_bytes() == validation.git('show', f'{revision}:{name}'),
                'commit the exact query packing admission input ' + name)
        pins[name] = bank.sha(bank.P / name)

    device = primary.speed.generation.model
    cfg = primary.speed.generation.configuration(reference, dict(root=str(ROOT), index=0))
    prompt = suite.request_ids(Path(cfg['tokenizer']))
    request = (prompt['ids'], OUTPUT)
    require(len(request[0]) == prompt['prompt_tokens'] == INPUT and prompt['generated'] == OUTPUT
            and sha256(suite.wire(*request)).hexdigest() == prompt['wire_sha256'], 'the short request changed')
    cases, environments = [], {}
    for index, arm in enumerate(ORDER):
        root = ROOT / arm
        graph = arm in GRAPH_ORDER
        component = arm in ('component', 'graph-smoke') or graph
        binary = native['binaries'][build.QSA_FIXTURE if component else 'strata']
        env = primary.curve.environment(reference, dict(root=str(root), index=index))
        require(FLAG not in env and build.TRIM_FLAG not in env and 'STRATA_TRACE' not in env,
                'unexpected inherited query packing, drafter trimming or tracing setting')
        if graph:
            require(env['UR_ENABLE_LAYERS'] == 'UR_LAYER_PARAMETER_VALIDATION'
                    and env['SYCL_CACHE_PERSISTENT'] == '0' and env['NEOReadDebugKeys'] == '1'
                    and not any(key in env for key in ('UR_LOG_TRACING', 'LD_PRELOAD')),
                    'remove only the quiet validation observers for clean component timing')
            env.pop('UR_ENABLE_LAYERS')
            env.pop('UR_LOG_VALIDATION', None)
            env['NEO_CACHE_PERSISTENT'] = '0'
            args = [f'--decode-query-copy-{GRAPH_ARMS[GRAPH_ORDER.index(arm)]}']
        else:
            env = suite.native_environment(reference, env)
            env.update(LD_DEBUG='libs', UR_ENABLE_LAYERS='UR_LAYER_PARAMETER_VALIDATION',
                       UR_LOG_VALIDATION=f'level:warning;flush:warning;output:file,{root / "validation.log"}')
            env.pop('UR_LOG_TRACING', None)
            if component:
                env.update(UR_ENABLE_LAYERS='UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION',
                           UR_LOG_TRACING='level:info;flush:info;output:stderr')
            else:
                env.update({FLAG: str(int(arm == PACKED)), 'STRATA_TRACE': '1'})
            if arm == 'graph-smoke':
                args = ['--decode-query-copy-smoke']
            else:
                args = [] if component else ['--serve', *cfg['args']]
        cases.append(dict(arm=arm, root=str(root), command=[binary['path'], *args], binary=binary,
                          environment_sha256=bank.signature(env), limits=bank.device.SMALL if component else device.LIMITS))
        environments[arm] = env
    fields = dict(source_commit=revision, source_inputs=dict(files=len(pins), sha256=bank.signature(pins)),
                  native_source_commit=native['native_source_commit'], build_sha256=identity,
                  boot=reference['boot'], driver=reference['driver'], runtime_manifest=reference['runtime_manifest'],
                  plan=PLAN, cases=cases, wire_sha256=prompt['wire_sha256'])
    return fields, environments, request, reference


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    entries = bank.previous.read(bank.RESULT)
    entries[KEY] = row
    bank.stage.write(bank.RESULT, entries)


def run(row, environments, request, reference, arm):
    case = next(c for c in row['cases'] if c['arm'] == arm)
    graph = arm in GRAPH_ORDER
    if arm in (REFERENCE, PACKED):
        require(row['graph_decision']['eligible'], 'the component clock gate did not admit a short model request')

    def inspect(stdout, text, outcome):
        if graph:
            outcome['copy_graph_cost'] = graph_cost(stdout, GRAPH_ARMS[GRAPH_ORDER.index(arm)])
            return
        if arm == 'graph-smoke':
            outcome['graph_calls'] = graph_smoke(stdout, text)
            return
        if arm == 'component':
            require('attention heads=' in stdout and 'urEnqueueKernelLaunch' in text,
                    'the same-build attention fixture did not report device execution')
            return
        primary.continuation.standard.profiles.check_profile_startup(text, 'original')
        outcome['captures'] = capture_routes(text, arm)
        require(all(bank.sha(path) == digest for path, digest in reference['dflash2_assets'].items()), 'drafter input changed')
        basis.comparison.shared.models.model_pins(reference['configuration'], reference['model_assets'], full=False)
        if arm == PACKED:
            stock = row['outcomes'][REFERENCE]
            require(outcome['request'] == stock['request'] and
                    [(c['phase'], c['width'], c['segments']) for c in outcome['captures']] ==
                    [(c['phase'], c['width'], c['segments']) for c in stock['captures']],
                    'the same request, output IDs, drafts and phase captures are required')

    outcome = suite.run_case(case, environments[arm], request if arm in (REFERENCE, PACKED) else None,
                             reference, inspect, validate_device=not graph)
    row['outcomes'][arm] = outcome
    complete = outcome['passed'] and arm == ORDER[-1]
    if outcome['passed'] and arm == GRAPH_ORDER[-1]:
        row['graph_decision'] = graph_decision(row['outcomes'])
    rejected = 'graph_decision' in row and not row['graph_decision']['eligible']
    row.update(stage='closed' if complete else 'running' if outcome['passed'] and not rejected else 'failed',
               passed=complete, complete=complete, ownership_closed=outcome['ownership_closed'])
    save(row)
    require(outcome['passed'], outcome.get('error', 'query packing admission failed'))


def main(action):
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'use the pinned Python and one query packing admission stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'one fresh admission cohort')
            revision = validation.git('rev-parse', 'HEAD').decode().strip()
            row, _, _, _ = inputs(revision)
            for case in row['cases']:
                for name in ('tmp', 'cache'):
                    (Path(case['root']) / name).mkdir(mode=0o700, parents=True)
            save(dict(row, stage='prepared', outcomes={}, complete=False, passed=False, ownership_closed=True, active=False))
        else:
            row = bank.previous.read(ROOT / 'record.json')
            pinned, environments, request, reference = inputs(row['source_commit'])
            require(row == validation.committed(bank.RESULT, (KEY,)) and all(row[k] == v for k, v in pinned.items())
                    and row['ownership_closed'] and not row['active'] and row['stage'] in ('prepared', 'running')
                    and tuple(row['outcomes']) == ORDER[:ORDER.index(action)], 'commit the exact next admission stage')
            run(row, environments, request, reference, action)


if __name__ == '__main__':
    main(*sys.argv[1:])
