"""Admit the width-four KV planner, then compare it on the archived 96K code workload."""

import fcntl
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_kv_admission as kv
import dflash2_decode_kv_compact_build as build
import dflash2_decode_qsa_grid_admission as suite
import dflash2_decode_qsa_query_pack_speed as paired
import dflash2_prefill_dual_aot_continuation as reference
from check_dflash2_model import request_ids
from engine_once import native_environment

bank, primary, basis, require = reference.bank, reference.primary, reference.basis, reference.require
validation = basis.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
FLAG = 'STRATA_SYCL_DECODE_KV_COMPACT'
SHORT = 'dflash2_decode_kv_compact_admission_v1'
SHORT_ROOT = bank.B / SHORT.replace('_', '-')
ADMISSION = ('host', 'scalar', 'compact')
SPEED = 'dflash2_decode_kv_compact_speed_v1'
SPEED_ROOT = bank.B / SPEED.replace('_', '-')
ORDER = ('scalar', 'compact', 'compact', 'scalar')
WORKLOAD = paired.WORKLOAD
CAPTURE = re.compile(r'^strata verify KV_COMPACT: phase=(prompt|decode) tokens=(\d+) enabled=([01]) calls=(\d+)$', re.M)
WINDOWS = re.compile(r'^strata serve: KV_COMPACT_WINDOWS width4=(\d+)$', re.M)
SHORT_PLAN = dict(order=list(ADMISSION), input=82, output=32, thinking=True,
    scope='Same-build host policy and two native processes on the retained JIT configuration.',
    gates='Exact output IDs and draft counts. Check actual scalar prompt, scalar smaller decode and '
          'width-four decode captures with completed replay coverage. Require quiet validation and normal exit.')
SPEED_PLAN = dict(paired.PLAN, order=list(ORDER),
    scope='Counterbalance the width-four KV choices in four fresh native processes with the same executable, '
          'JIT prefill, expert placement and four official benchmark warmups. Use the archived 96K code input. '
          'Check finalized captures and width-four replay counts for each request.',
    decision='Require matched decode work, both decode wins and paired median prefill-time and TTFT ratios at '
             'most one. This first sustained screen gates a combined prose, agent, physical-context and RESTORE check.')


def native():
    base = reference.closed_jit_baseline()
    row = bank.previous.read(build.ROOT / 'record.json')
    build.check(row)
    require(build.legacy.retained.closed(row, 'built') and row['base_binary'] == base['binary']
            and row['base_build_sha256'] == base['native_build_sha256'], 'require the coherent model candidate')
    identity = bank.signature(build.builder.compact(row))
    return dict(base, binary=row['binaries']['strata'], native_source_commit=row['native_source_commit'],
                native_build_sha256=identity), row


def capture_routes(text, enabled):
    qsa = suite.score_routes(text, grid=False)
    plain = [kv.KV_PLAN.fullmatch(line[len(kv.PREFIX):]) for line in text.splitlines() if line.startswith(kv.PREFIX)]
    compact = CAPTURE.findall(text)
    require(len(qsa) == len(plain) == len(compact) == text.count('strata verify KV_COMPACT:'),
            'one scalar/cooperative and one compact marker per finalized capture')
    routes = []
    for row, scalar, (phase, width, armed, calls) in zip(qsa, plain, compact, strict=True):
        layers = row['reference_calls']
        width, armed, calls = int(width), int(armed), int(calls)
        selected = layers if enabled and phase == 'decode' and width == 4 else 0
        require(scalar is not None and scalar[1] == phase == row['phase'] and int(scalar[2]) == width == row['width']
                and tuple(map(int, scalar.groups()[2:])) == (0, layers - selected, 0)
                and armed == int(enabled) and calls == selected, 'compact route escaped measured phase or geometry')
        routes.append(dict(phase=phase, width=width, scalar_calls=layers-selected, compact_calls=calls))
    require({('prompt', 1), ('decode', 1), ('decode', 4)} <= {(r['phase'], r['width']) for r in routes},
            'require short-input prompt, decode fallback and width-four captures')
    return routes


def arm_environment(context, base, plan):
    env = context.environment(base, plan)
    require(not ({FLAG, kv.FLAG, 'STRATA_TRACE'} & env.keys()) and env.get('STRATA_SYCL_KV_COPY_GROUPS') == '0'
            and env.get('STRATA_SYCL_VERIFY_NATIVE_CAPTURE') == '0', 'unexpected runtime selector or observer')
    return dict(env, **{FLAG: str(int(plan['arm'] == 'compact'))})


def pin_controls(context, revision):
    pin = reference.previous.context.pin_reader(context.pins, (THIS, build.THIS, paired.THIS, kv.THIS, suite.THIS,
        'tools/sycl/engine_once.py', 'tools/sycl/check_dflash2_model.py', 'tools/sycl/native_request_protocol.py'))
    return pin(revision)


def short_inputs(revision):
    base, row = native()
    ctx = reference.jit_experiment()
    pins = pin_controls(ctx, revision)
    cfg = primary.speed.generation.configuration(base, dict(root=str(SHORT_ROOT), index=0))
    original = bank.previous.historic('54264fd41', 'dflash2_decode_filtered_pilot_v2')
    prompt = request_ids(Path(cfg['tokenizer']))
    require(prompt['thinking'] and len(prompt['ids']) == 82 and prompt['generated'] == 32
            and prompt['wire_sha256'] == original['wire_sha256'], 'recover the original short thinking request')
    cases, envs = [], {}
    for index, arm in enumerate(ADMISSION):
        root = SHORT_ROOT / arm
        binary = row['binaries'][build.POLICY] if arm == 'host' else base['binary']
        plan = dict(root=str(root), arm=arm, index=index)
        env = arm_environment(ctx, base, plan)
        command = [binary['path']]
        if arm != 'host':
            env = native_environment(base, env)
            env.update(STRATA_TRACE='1', LD_DEBUG='libs', UR_ENABLE_LAYERS='UR_LAYER_PARAMETER_VALIDATION',
                       UR_LOG_VALIDATION=f'level:warning;flush:warning;output:file,{root / "validation.log"}')
            env.pop('UR_LOG_TRACING', None)
            command += ['--serve', *cfg['args']]
        envs[arm] = env
        cases.append(dict(arm=arm, root=str(root), binary=binary, command=command,
                          environment_sha256=bank.signature(env), limits=primary.speed.generation.model.LIMITS))
    return dict(source_commit=revision, source_inputs=dict(files=len(pins), sha256=bank.signature(pins)), plan=SHORT_PLAN,
                **{k: base[k] for k in ('binary', 'native_source_commit', 'native_build_sha256', 'boot', 'driver',
                                      'runtime_manifest', 'expert_ranking', 'expert_ranking_sha256')},
                wire_sha256=prompt['wire_sha256'], cases=cases), envs, base, (prompt['ids'], prompt['generated'])


def save_short(row):
    bank.stage.write(SHORT_ROOT / 'record.json', row)
    public = bank.previous.read(bank.RESULT)
    public[SHORT] = row
    bank.stage.write(bank.RESULT, public)


def short_main(action):
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *ADMISSION),
            'use the pinned Python and one short admission stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not SHORT_ROOT.exists() and SHORT not in validation.committed(bank.RESULT), 'fresh admission only')
            revision = validation.git('rev-parse', 'HEAD').decode().strip()
            row, _, _, _ = short_inputs(revision)
            for case in row['cases']:
                for directory in ('tmp', 'cache'):
                    (Path(case['root']) / directory).mkdir(mode=0o700, parents=True)
            save_short(dict(row, stage='prepared', outcomes={}, complete=False, passed=False,
                            active=False, ownership_closed=True))
            return
        row = bank.previous.read(SHORT_ROOT / 'record.json')
        pinned, envs, base, request = short_inputs(row['source_commit'])
        index = ADMISSION.index(action)
        require(row == validation.committed(bank.RESULT, (SHORT,)) and all(row[k] == v for k, v in pinned.items())
                and row['stage'] in ('prepared', 'running') and row['ownership_closed'] and not row['active']
                and tuple(row['outcomes']) == ADMISSION[:index], 'commit the exact next admission stage')

        def inspect(stdout, text, outcome):
            if action == 'host':
                require(stdout.strip().startswith('verify-window-policy: passed ') and not text.strip(),
                        'same-build host policy test failed')
                return
            reference.jit_profile(text, base['expert_ranking'])
            outcome['routes'] = capture_routes(text, action == 'compact')
            count, = map(int, WINDOWS.findall(text))
            require(count > 0, 'require completed width-four replay work')
            outcome['width4_windows'] = count
            require(action == 'scalar' or all(outcome[k] == row['outcomes']['scalar'][k]
                    for k in ('request', 'width4_windows')), 'short model outputs or replay counts changed')

        host = action == 'host'
        outcome = suite.run_case(row['cases'][index], envs[action], None if host else request, base,
                                 inspect, validate_device=not host)
        row['outcomes'][action] = outcome
        closed = action == ADMISSION[-1] and outcome['passed']
        row.update(stage='closed' if closed else 'running' if outcome['passed'] else 'failed',
                   complete=closed, passed=closed, ownership_closed=outcome['ownership_closed'])
        save_short(row)
        require(outcome['passed'], outcome.get('error', 'compact KV model admission failed'))


def baseline():
    base, _ = native()
    short = validation.committed(bank.RESULT, (SHORT,))
    require(short == bank.previous.read(SHORT_ROOT / 'record.json') and build.legacy.retained.closed(short, 'closed')
            and all(short[k] == base[k] for k in ('binary', 'native_build_sha256', 'boot', 'driver', 'expert_ranking'))
            and tuple(short['outcomes']) == ADMISSION
            and all(p['passed'] and p['ownership_closed'] and p['native_exit_code'] == 0 and not p['fresh_faults']
                    for p in short['outcomes'].values()), 'finish the exact short admission cohort')
    return dict(base, compact_admission_sha256=bank.signature(short),
                request_identities={WORKLOAD: base['request_identities'][WORKLOAD]})


def routes(text, samples, arm):
    frozen = bank.previous.read(SPEED_ROOT / 'record.json')
    checked = reference.jit_routes(text, samples, (WORKLOAD,), frozen['expert_ranking'])
    captures = capture_routes(text, arm == 'compact')
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    require(text.count('strata serve: KV_COMPACT_WINDOWS') == len(headers) == len(samples),
            'one width-four replay count per request')
    for i, (header, sample) in enumerate(zip(headers, samples, strict=True)):
        end = headers[i+1].start() if i+1 < len(headers) else len(text)
        count, = map(int, WINDOWS.findall(text[header.end():end]))
        if sample.get('workload') == WORKLOAD:
            require(count > 0, 'the sustained request did not execute width-four decode')
            selected, = (a for a in captures if a['phase'] == 'decode' and a['width'] == 4)
            checked[WORKLOAD].update(width4_windows=count, compact_calls_per_window=selected['compact_calls'])
    return checked


def decision(processes):
    pairs = paired.counterbalanced_pairs(processes, ORDER)
    result = paired.compare_workload(pairs, WORKLOAD)
    counts_kept = all(a['routes'][WORKLOAD]['width4_windows'] == b['routes'][WORKLOAD]['width4_windows']
                      for a, b in pairs)
    return dict(result, width4_work_preserved=counts_kept,
                eligible_for_qualification=counts_kept and result['eligible_for_qualification'])


def experiment(*, comparison_axis=FLAG):
    ctx = reference.jit_experiment()
    admission_context = reference.jit_experiment()
    inherited_current = ctx.current
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = SPEED_ROOT, SPEED, THIS, ORDER
    ctx.baseline, ctx.protocol, ctx.routes = baseline, SPEED_PLAN, routes
    ctx.command = lambda plan: [*primary.continuation.command(plan), '--long-generation-workload', WORKLOAD]
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = paired.read_subset, decision
    ctx.environment = lambda row, plan: arm_environment(admission_context, row, plan)
    ctx.pins = lambda revision: pin_controls(admission_context, revision)

    def current(row):
        normalized = [{k: v.replace(p['root'], '<case>') for k, v in ctx.environment(row, p).items()
                       if k != comparison_axis}
                      for p in row['plans']]
        require(all(env == normalized[0] for env in normalized), 'another native setting differs between arms')
        return inherited_current(row)

    ctx.current = current
    return ctx


if __name__ == '__main__':
    if sys.argv[1:2] == ['--short']:
        short_main(*sys.argv[2:])
    else:
        primary.clock.main(experiment())
