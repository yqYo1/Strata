"""Bracket a bounded device trace on the retained 96K DFlash2 route."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time

sys.dont_write_bytecode = True
import dflash2_decode_device_observer as observer
import dflash2_device_window as reader
from check_dflash2_model import wire
from engine_once import identity, native_environment, profile_command
from native_request_protocol import RequestProtocol
from serve.frontend import ChatTemplate
from strata_tokenizer import Tokenizer

bank, basis, primary, require = observer.bank, observer.basis, observer.primary, observer.require
profile, validation = observer.profile, observer.basis.validation
fixture = observer.fixture
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_filtered_96k_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('clean-before', 'filtered', 'clean-after')
FILTERS = ('recurrence', 'qsa_block_scores', 'QsaAttnPools')
INPUT, OUTPUT = 96204, 128
SHORT_KEY, SHORT_COMMIT = 'dflash2_decode_filtered_pilot_v2', '54264fd41744a30be088c8a1ffd2593aa5688959'
CALIBRATION_COMMIT = '6ba10f168'
MAX_RATIO = 1.10
LIMITS = dict(wall=1000, cpu=4200, rss_cap=104 << 30, text_cap=16 << 20,
              file_cap=512 << 20, total_cap=576 << 20)
PLAN = dict(order=list(ORDER), input=INPUT, output=OUTPUT, thinking=True, filters=list(FILTERS),
            reference=CALIBRATION_COMMIT, short_probe=SHORT_COMMIT,
            scope='Recover the original thinking-enabled 96K code prompt byte-for-byte. Send a 128-output '
                  'GEN request to three fresh native serving processes on the retained JIT image. '
                  'Only the middle process loads the collector from exec. No standard warmups.',
            gates='Require identical output, drafter and expert work, actual long prefill, the width-four '
                  'decode verifier and quiet validation. Compare the middle native and RAW decode clocks '
                  'with both controls. Both must be within the declared factor.',
            overhead_bound=MAX_RATIO,
            limits='Selected service after first native output through DONE, including any later first-use '
                   'verifier work. Results apply to this bounded first request and cannot establish '
                   'sustained throughput, physical bus traffic or exclusive width-four cost.',
            stop='Preserve the first ownership, validation, route, trace, cap or input failure. No retry.')


def prompt(base, tokenizer):
    archive = bank.previous.historic(CALIBRATION_COMMIT, observer.KEY)
    control, = archive['processes']
    require(control['passed'] and control['ownership_closed'] and control['native_exit_code'] == 0
            and not control['fresh_faults'] and archive['binary'] == base['binary'],
            'recover the first closed 96K clean control on this image')
    samples = control['evidence']['samples']
    cal = {s['run']: s['prompt_tokens'] for s in samples if s['phase'] == 'calibration'}
    command = archive['plans'][0]['command']
    nonce = command[command.index('--workload-id') + 1]
    maximum = int(command[command.index('--long-generation-max-tokens') + 1])
    work = observer.WORKLOAD
    client = primary.speed.generation.suite.official.d.client
    lg = client.long_generation
    target = lg.COUNTED_INPUTS[primary.continuation.INPUT_CASE][1]
    require(set(cal) == {200, 800} and cal[800] > cal[200] > 0 and lg.THINKING,
            'original prompt calibration or thinking setting changed')
    slope = (cal[800] - cal[200]) / 600
    words = max(50, int((target - max(0, cal[200] - 200 * slope)) / slope))
    filler = client.long_prompt(words).split('\n', 1)[1].rsplit('\n\n', 1)[0]
    messages = lg.word_list_messages(work, f'long-generation-split-v1 {work} run 0 {nonce}', filler)
    overrides = dict(chat_template_kwargs=dict(enable_thinking=True), reasoning_budget_tokens=0)
    overrides.update(lg.sampling_request(lg.sampling_plan('greedy', None), 0))
    body = client.chat_body(messages, maximum, True, request_overrides=overrides)
    digest = sha256(json.dumps(body).encode()).hexdigest()
    require(base['request_identities'][work] == [digest, INPUT]
            and samples[-1]['request_sha256'] == digest and samples[-1]['read_tokens'] == INPUT,
            'reconstructed thinking request must equal original 96K body')
    text = ChatTemplate(tokenizer / 'chat_template.jinja').render(
        messages, reasoning_effort=body['reasoning_effort'], **body['chat_template_kwargs'])
    vocab = bank.previous.read(tokenizer / 'vocab.json')
    tokens = [None] * len(vocab)
    for token, index in vocab.items():
        tokens[index] = token
    cfg = bank.previous.read(tokenizer / 'tokenizer.json')
    merges = (tokenizer / 'merges.txt').read_text().split('\n')
    tok = Tokenizer(tokens, merges, bank.previous.read(tokenizer / 'token_type.json'),
                    cfg['pre'], cfg['special_ids'])
    ids = tok.encode(text, parse_special=True)
    require(len(ids) == INPUT and text.endswith('<think>\n') and tok.decode(ids) == text,
            'thinking prompt bytes or actual input extent changed')
    payload = wire(ids, OUTPUT)
    require(len(payload) < 1 << 20, 'native wire exceeds guarded writer budget')
    return payload, dict(request_sha256=digest, rendered_sha256=sha256(text.encode()).hexdigest(),
                         wire_sha256=sha256(payload).hexdigest(), wire_bytes=len(payload))


def inputs(revision):
    base = observer.baseline()
    short = bank.previous.historic(SHORT_COMMIT, SHORT_KEY)
    require(short == validation.committed(bank.RESULT, (SHORT_KEY,)) and short['stage'] == 'closed'
            and short['passed'] and short['ownership_closed']
            and all(short[k] == base[k] for k in ('boot', 'driver', 'binary', 'runtime_manifest'))
            and tuple(short['plan']['filters']) == FILTERS
            and set(short['outcomes']['filtered']['trace']['selected_families']) == set(FILTERS),
            'require the previous exact filtered short-model proof')
    proof = validation.committed(bank.RESULT, (fixture.FILTERED_KEY,))
    actual = bank.previous.read(fixture.FILTERED_ROOT / 'record.json')
    trace = proof['outcome']['trace']
    require(observer.active.compact(actual) == proof and proof['stage'] == 'closed' and proof['passed']
            and proof['ownership_closed'] and not proof['active'] and proof['outcome']['fresh_faults'] == []
            and trace['collection_active_from_exec'] and trace['included_kernel'] == fixture.reader.PRODUCE
            and (trace['kernels'], trace['copies'], trace['host_calls']) == (4, 5, 0)
            and proof['assets'] == base['device_observer_control']['assets']
            and all(proof[k] == base[k] for k in ('boot', 'driver', 'native_validation_probe')),
            'qualify device-only kernel filtering on the exact runtime first')
    ctx = observer.experiment()
    pins = observer.reference.previous.context.pin_reader(ctx.pins, (
        THIS, 'bench/sycl/dflash2_device_window.py', 'tools/sycl/decode_window_trace.py',
        'tools/sycl/request_profile_reader.py', 'tools/strata_bench.py', 'tools/long_generation_bench.py',
        'serve/frontend.py', *primary.speed.generation.model.SOURCES))(revision)
    cfg = primary.speed.generation.configuration(base, dict(root=str(ROOT), index=0))
    args = cfg['args']
    require(args[args.index('--expert-profile') + 1] == base['expert_ranking'], 'unexpected expert ranking')
    payload, prompt_proof = prompt(base, Path(cfg['tokenizer']))
    cases, environments = [], {}
    for index, arm in enumerate(ORDER):
        root = ROOT / arm
        env = ctx.environment(base, dict(root=str(root), arm=arm, index=index))
        require(not any(k.startswith('UNITRACE_') for k in env) and env.get('ZES_ENABLE_SYSMAN') == '0',
                'unexpected pre-existing profiler or Sysman setting')
        env.update(STRATA_TRACE='1', LD_DEBUG='libs', UR_ENABLE_LAYERS='UR_LAYER_PARAMETER_VALIDATION',
                   UR_LOG_VALIDATION=f'level:warning;flush:warning;output:file,{root / "validation.log"}')
        env.pop('UR_LOG_TRACING', None)
        command = [base['binary']['path'], '--serve', *args]
        if arm == 'filtered':
            profiling = dict(mode='whole_request', **proof['assets'], environment={
                'UNITRACE_SystemTime': '1', 'UNITRACE_FollowChildProcess': '1',
                'UNITRACE_TraceOutputDir': str(root / 'trace'), 'UNITRACE_IncludeKernels': ','.join(FILTERS)})
            env = profile.profile_target_environment(base, env, profiling)
            command = profile_command(profiling, command)
        else:
            env = native_environment(base, env)
        cases.append(dict(arm=arm, root=str(root), command=command, environment_sha256=bank.signature(env)))
        environments[arm] = env
    fields = ('binary', 'native_source_commit', 'native_build_sha256', 'boot', 'driver',
              'runtime_manifest', 'native_validation_probe', 'expert_ranking', 'expert_ranking_sha256')
    return dict({name: base[name] for name in fields}, source_commit=revision, cases=cases, plan=PLAN,
                source_inputs=dict(files=len(pins), sha256=bank.signature(pins)), prompt=prompt_proof,
                limits=LIMITS, fixture_sha256=bank.signature(proof), short_sha256=bank.signature(short),
                collector=proof['assets']['collector']), environments, base, payload


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    evidence = bank.previous.read(bank.RESULT)
    evidence[KEY] = row
    bank.stage.write(bank.RESULT, evidence)


def request(io, entry, row, arm, outcome, payload):
    info = {}
    while (line := io.line(360)).startswith('INFO '):
        info.update(field.split('=', 1) for field in line.split()[1:])
    model = primary.speed.generation.model
    require(line == 'READY 262144 stop' and all(info.get(k) == v for k, v in model.INFO.items()),
            'unexpected native context, cache or drafter')
    proc = Path('/proc', str(entry['pid']))
    require((proc / 'exe').resolve() == Path(row['binary']['path']).resolve(), 'unexpected native executable')
    env = dict(v.split('=', 1) for v in (proc / 'environ').read_text().split('\0') if v)
    require(env.get('STRATA_TRACE') == '1', 'native route logging is not enabled')
    if arm == 'filtered':
        required = {'UNITRACE_ChromeDeviceLogging': '1', 'UNITRACE_SystemTime': '1',
                    'UNITRACE_IncludeKernels': ','.join(FILTERS), 'ZES_ENABLE_SYSMAN': '0'}
        require(all(env.get(k) == v for k, v in required.items())
                and all(env.get(k, '0') == '0' for k in (
                    'UNITRACE_HostTiming', 'UNITRACE_ChromeCallLogging', 'UNITRACE_ChromeKernelLogging')),
                'native filtered collector environment differs')
    loaded = profile.d.runtime.executable_mappings((proc / 'maps').read_text())
    collector = str(Path(row['collector']['path']).resolve())
    require((collector in loaded) == (arm == 'filtered'), 'unexpected actual collector mapping')
    outcome['native_identity'] = identity(entry['pid'])
    require(sha256(payload).hexdigest() == row['prompt']['wire_sha256'], 'native wire changed since admission')
    io.send(payload)
    parser = RequestProtocol(INPUT, OUTPUT)
    first = None
    while parser.done is None:
        parser.feed(io.line(120))
        if first is None and parser.tokens:
            first = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    done = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    outcome['window'] = dict(begin=first, end=done)
    outcome['request'] = dict(output_sha256=bank.signature(parser.tokens), generated=len(parser.tokens),
                              accepted=int(parser.done[6]), offered=int(parser.done[7]))
    outcome['native_ms'] = dict(prefill=float(parser.done[3]), decode=float(parser.done[4]))
    io.send(b'QUIT\n')
    io.exit(90)


def inventory(root, clocks, outcome):
    files = list((root / 'trace').glob('*.json'))
    require(len(files) == 1 and files[0].name == f"strata.{outcome['native_identity']['pid']}.json"
            and files[0].stat().st_size <= LIMITS['file_cap'], 'one bounded native-process trace required')
    trace = files[0]
    outcome['trace'] = dict(bytes=trace.stat().st_size, sha256=bank.sha(trace))
    events = reader.load_json(trace)['traceEvents']
    window = outcome['window']
    summary = reader.reduce_window(events, capture_begin=clocks[0], capture_end=clocks[1], **window)
    families = {name: dict(calls=0, clipped_service_ns=0) for name in FILTERS}
    for event in events:
        if event.get('cat') != 'gpu_op' or reader.kind(event['name']) != 'kernel':
            continue
        matches = [name for name in FILTERS if name in event['name']]
        require(len(matches) == 1, 'unexpected or ambiguous filtered kernel label')
        start = reader.nanoseconds(event['ts'])
        stop = start + reader.nanoseconds(event['dur'])
        clipped = min(stop, window['end']) - max(start, window['begin'])
        if clipped > 0:
            family = families[matches[0]]
            family['calls'] += 1
            family['clipped_service_ns'] += clipped
    outcome['trace'].update(summary=summary, selected_families=families)
    require(all(family['calls'] > 0 for family in families.values())
            and summary['window_GPU_events'].get('copy', 0) > 0,
            'the real decode trace must contain every selected kernel family and copies')


def decision(outcomes):
    before, filtered, after = (outcomes[arm] for arm in ORDER)
    require(all(a['passed'] and a['ownership_closed'] and not a['fresh_faults'] for a in outcomes.values())
            and len({a['native_identity']['pid'] for a in outcomes.values()}) == len(ORDER),
            'three independent, normally closed arms required')
    clocks = {'native_decode': [a['native_ms']['decode'] for a in (before, filtered, after)],
              'raw_decode': [a['window']['end'] - a['window']['begin'] for a in (before, filtered, after)]}
    ratios = {name: [clock[1] / clock[0], clock[1] / clock[2]] for name, clock in clocks.items()}
    matched = all(before[k] == filtered[k] == after[k] for k in ('request', 'expert_work'))
    eligible = matched and all(1 / MAX_RATIO <= ratio <= MAX_RATIO for pair in ratios.values() for ratio in pair)
    return dict(work_matched=matched, observed_over_clean=ratios, attribution_eligible=eligible, adopted=False)


def run(row, envs, base, arm, payload):
    case = row['cases'][ORDER.index(arm)]
    root = Path(case['root'])
    require(not (root / 'execution.json').exists(), 'one owned execution per prepared case')
    model = primary.speed.generation.model
    cursor = profile.cursor()
    outcome = dict(arm=arm, host_probe_accepted=False)
    owner = model.owner_module.Owner(root / 'owned', lambda: bank.stage.write(
        root / 'execution.json', dict(outcome=outcome, active=bool(owner.active), commands=owner.commands)))
    before = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    try:
        entry, _, err = owner.run(arm, case['command'], envs[arm], bank.P,
                                  interaction=lambda io, item: request(io, item, row, arm, outcome, payload),
                                  **row['limits'])
        after = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        outcome['native_exit_code'] = entry['exit_code']
        require(model.owner_module.closed(entry) and entry['exit_code'] == 0, 'native process did not close normally')
        log = err.read_text()
        outcome['validation'] = validation.preload_evidence(log, entry['pid'])
        warning_log = root / 'validation.log'
        expected = f'strata prefill policy: requested=throughput route=layer-major tokens={INPUT - 1} chunk=8192'
        require(outcome['validation']['loader'] == base['native_validation_probe']['loader']['path']
                and (not warning_log.exists() or warning_log.stat().st_size == 0)
                and not re.search(r'(?m)^strata mtp: .*loaded|UR_RESULT_ERROR_|ZE_RESULT_ERROR_|teardown uncertain', log)
                and log.count('strata DFlash2: eager, ') == 1
                and log.splitlines().count(expected) == 1
                and re.search(r'(?m)^strata verify: phase=decode tokens=4\b', log),
                'unexpected native validation, prefill or width-four decode route')
        observer.reference.jit_profile(log, row['expert_ranking'])
        header, = re.findall(primary.footer.HEADER, log, re.M)
        copies, = re.findall(primary.footer.COPY, log, re.M)
        work = tuple(map(int, copies))
        require(tuple(map(int, header[:4])) == (INPUT, 0, INPUT, OUTPUT) and len(work) == 8
                and work[:6] == (0,) * 6 and 0 < work[6] <= work[7]
                and outcome['request']['offered'] > 0 and outcome['native_ms']['decode'] > 0
                and outcome['window']['end'] > outcome['window']['begin'], 'unexpected actual native work')
        outcome['expert_work'] = list(work)
        if arm == 'filtered':
            inventory(root, (before, after), outcome)
        outcome['host_probe_accepted'] = True
    except BaseException as error:
        outcome['error'] = repr(error)
    finally:
        validation.finish(outcome, owner, cursor, row['boot'])
        outcome['passed'] &= outcome.get('driver_after') == row['driver']
        row['outcomes'][arm] = outcome
        complete = arm == ORDER[-1] and outcome['passed']
        row.update(stage='closed' if complete else 'running' if outcome['passed'] else 'failed',
                   complete=complete, passed=complete, active=bool(owner.active),
                   ownership_closed=outcome['ownership_closed'])
        if complete:
            row['decision'] = decision(row['outcomes'])
        save(row)
    require(outcome['passed'], outcome.get('error', 'filtered diagnostic failed'))
    print(arm + ' closed.', flush=True)


def main(action):
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'use the pinned Python and one planned pilot stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'fresh diagnostic cohort required')
            revision = validation.git('rev-parse', 'HEAD').decode().strip()
            row, _, _, _ = inputs(revision)
            for case in row['cases']:
                for name in ('tmp', 'cache', 'trace'):
                    (Path(case['root']) / name).mkdir(mode=0o700, parents=True)
            save(dict(row, stage='prepared', outcomes={}, active=False, complete=False,
                      passed=False, ownership_closed=True))
            return
        row = bank.previous.read(ROOT / 'record.json')
        pinned, envs, base, payload = inputs(row['source_commit'])
        require(row == validation.committed(bank.RESULT, (KEY,)) and all(row[k] == v for k, v in pinned.items())
                and row['stage'] in ('prepared', 'running') and row['ownership_closed'] and not row['active']
                and tuple(row['outcomes']) == ORDER[:ORDER.index(action)], 'commit the exact next pilot stage')
        run(row, envs, base, action, payload)


if __name__ == '__main__':
    main(*sys.argv[1:])
