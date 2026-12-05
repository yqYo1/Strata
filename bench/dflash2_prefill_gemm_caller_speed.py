"""Measure the GEMM caller partition on the compact Q8 serving route."""

import fcntl
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import bench_engine
import dflash2_prefill_gemm_span_build as build
import dflash2_prefill_gemm_span_compare as span
import dflash2_prefill_q8_jit_startup_speed as startup


bank, timing, basis, require = build.bank, startup.timing, startup.basis, build.require
KEY = 'dflash2_prefill_gemm_caller_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
CHECK_KEY = 'dflash2_prefill_gemm_caller_checks_v1'
CHECK_ROOT = bank.B / CHECK_KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('0', '1', '1', '0')
RUNS = 2
PROFILE = 'STRATA_PREFILL_CPU_WAIT_PROFILE'
PREFIX = 'strata prefill gemm submit: '
PATHS = ('one_mkl', 'joint_matrix', 'xe_fp16_compact', 'xe_fp16_wide',
         'xe_bf16_compact', 'xe_bf16_wide', 'xe_fused_gu', 'xe_fused_down')
BETA0 = PATHS[2:6]
COUNTS = ('count', 'throws')
CLOCKS = ('cpu_s', 'wall_s', 'outside_wait_cpu_s', 'outside_wait_wall_s')
FACTOR = 1.15
PLAN = dict(order=list(ORDER), read=timing.READ, context=262144, requests_per_process=RUNS,
            observer=PROFILE, span_mode='individual', observer_factor=FACTOR,
            scope='Two counterbalanced quiet/observed pairs on one compact Q8 image. Use the four standard '
                  'warmups and first two original exact-count bodies with thinking and the original output cap.',
            gates='Require the same build, checked compact Q8 routes, fixed request bodies and native closure. '
                  'The observed GEMM paths must conserve the enclosing clock, counts and wait partition.',
            decision='Independently at each request index, interpret the partition if both pairs match '
                     'prefill and DFlash2 work and prefill and client TTFT are within the observer factor. '
                     'Retain work differences so a later request cannot invalidate a matched first request. '
                     'Report the beta-zero contribution '
                     'as a host-scope bound. This does not measure GPU service or qualify a speed change.')


def partition(text):
    lines = [line[len(PREFIX):] for line in text.splitlines() if line.startswith(PREFIX)]
    require(len(lines) == 1, 'expected one GEMM caller partition')
    entries = [pair.split('=', 1) for pair in lines[0].split()]
    fields = dict(entries)
    status = {'version': '1', 'available': '1', 'complete': '1'}
    names = {f'{path}_{key}' for path in PATHS for key in (*COUNTS, *CLOCKS)}
    require(len(fields) == len(entries) and fields.keys() == names | status.keys()
            and all(fields[key] == value for key, value in status.items()),
            'missing, duplicate or invalid GEMM caller fields')
    original = bench_engine.extract_cpu_observers(text, expected_version=4)
    paths = {}
    for path in PATHS:
        paths[path] = {key: int(fields[f'{path}_{key}']) for key in COUNTS}
        paths[path].update({key: float(fields[f'{path}_{key}']) for key in CLOCKS})
    host = original['host']
    require(all(p['count'] >= 0 and p['throws'] == 0
                and all(math.isfinite(p[key]) and p[key] >= 0 for key in CLOCKS)
                and p['outside_wait_cpu_s'] <= p['cpu_s'] and p['outside_wait_wall_s'] <= p['wall_s']
                and (p['count'] or not any(p[key] for key in CLOCKS)) for p in paths.values())
            and all(sum(p[key] for p in paths.values()) == int(host['gemm_submit_' + key]) for key in COUNTS)
            and all(abs(math.fsum(p[key] for p in paths.values()) - float(host['gemm_submit_' + key])) <= 1e-7
                    for key in CLOCKS), 'GEMM caller partition differs from the enclosing observer')
    beta = {key: math.fsum(paths[path][key] for path in BETA0) for key in CLOCKS}
    beta['count'] = sum(paths[path]['count'] for path in BETA0)
    require(beta['count'] > 0 and beta['cpu_s'] > 0 and beta['wall_s'] > 0,
            'the observed request did not exercise timed Xe2 beta-zero submission')
    return dict(paths=paths, beta_zero=beta, total_count=int(host['gemm_submit_count']),
                total_wall_s=float(host['gemm_submit_wall_s']), whole_prefill_scope_s=float(original['wait']['wall_s']))


def native_reference():
    native = bank.previous.read(build.ROOT / 'record.json')
    build.experiment().check(native, historical=True)
    ref = bank.previous.read(timing.ROOT / 'record.json')
    archived = bank.previous.historic(startup.REFERENCE, timing.KEY)
    require(startup.build.closed(ref, 'closed') and basis.compact(ref) == archived
            and ref['decision']['prefill_screen_passed'] and ref['binary'] == native['retained_references']['prefill']
            and ref['driver'] == native['driver'], 'require the retained compact Q8 model reference')
    return native, ref


def check_context():
    ctx = startup.loader('compact_q8_gemm_caller_fixture', timing.checks.__file__)
    ctx.KEY, ctx.ROOT, ctx.THIS = CHECK_KEY, CHECK_ROOT, THIS
    ctx.build, ctx.basis = build.experiment(), native_reference
    original_plan = ctx.plan

    def plan(native, reference, revision):
        fields = original_plan(native, reference, revision)
        fields.pop('previous_setup_failure')
        return fields

    ctx.plan = plan
    return ctx


def baseline():
    native, ref = native_reference()
    same_build = basis.validation.committed(bank.RESULT, (CHECK_KEY,))
    require(same_build['complete'] and same_build['passed'] and same_build['ownership_closed']
            and same_build['plan'] == check_context().plan(native, ref, same_build['plan']['controller_commit'])
            and tuple(p['stage'] for p in same_build['results']) == timing.checks.ORDER
            and all(p['passed'] and p['ownership_closed'] and not p.get('fresh_faults') for p in same_build['results']),
            'complete the caller image host, smoke and boundary fixtures')
    original = next(p for p in ref['processes'] if p['arm'] == 'compact')
    keys = ('boot', 'driver', 'runtime_manifest', 'native_validation_probe', 'model_assets', 'dflash2_assets',
            'environment_template', 'python_selected', 'ordinary_control', 'configuration', 'template',
            'python_contract', 'validated_dflash2_args')
    return dict({key: ref[key] for key in keys}, binary=native['binaries']['strata'],
                native_source_commit=native['native_source_commit'],
                native_build_sha256=bank.signature(build.builder.compact(native)),
                fixture_sha256=bank.signature(same_build),
                compact_work=[startup.prefill_work(route) for route in original['routes'][:RUNS]],
                warmup_reference=original['warmup_history'])


def environment(row, plan):
    env = timing.environment(row, dict(plan, arm='compact'))
    flags = {PROFILE: plan['arm'], span.FLAG: '0', startup.SELECTOR: 'none'}
    require(plan['arm'] in ORDER and flags.keys().isdisjoint(env), 'unexpected GEMM observer or startup selector')
    return env | flags


def command(plan):
    argv = timing.command(plan)
    argv[argv.index('--runs') + 1] = str(RUNS)
    return argv


def request_route(text, plan):
    route = timing.request_route(text, dict(plan, arm='compact'))
    require(text.count(PREFIX) == int(plan['arm']), 'wrong GEMM observer state in the timed request')
    route['gemm_caller'] = partition(text) if plan['arm'] == '1' else None
    return route


def matched_work(route):
    return startup.prefill_work({key: value for key, value in route.items() if key != 'gemm_caller'})


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER)
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and not p['fresh_faults']
                    and p['native_exit_code'] == 0 for p in processes), 'require four independent completed owners')
    pairs = []
    for quiet, observed in ((processes[0], processes[1]), (processes[3], processes[2])):
        requests = []
        for i, (old, new) in enumerate(zip(quiet['samples'], observed['samples'], strict=True)):
            ratios = {key: new[key] / old[key] for key in ('prompt_ms', 'ttft_s')}
            work_equal = matched_work(quiet['routes'][i]) == matched_work(observed['routes'][i])
            requests.append(dict(observed_over_quiet=ratios, matched_work=work_equal,
                                 overhead_eligible=all(1 / FACTOR <= value <= FACTOR for value in ratios.values())))
        pairs.append(requests)
    eligible = [all(pair[i]['matched_work'] and pair[i]['overhead_eligible'] for pair in pairs) for i in range(RUNS)]
    return dict(pairs=pairs, first_attribution_eligible=eligible[0], subsequent_attribution_eligible=eligible[1],
                clean_speed_qualified=False)


def experiment(*, preparing):
    ctx = startup.loader('compact_q8_gemm_caller_model', timing.__file__)
    ctx.ROOT, ctx.KEY, ctx.THIS = ROOT, KEY, THIS
    ctx.ORDER, ctx.PLAN, ctx.SELECTOR, ctx.RUNS = ORDER, PLAN, PROFILE, RUNS
    ctx.baseline, ctx.environment, ctx.command = baseline, environment, command
    ctx.request_route, ctx.decision = request_route, decision

    def wire(assets):
        hashes = timing.wire_hashes(assets)
        original = bank.previous.historic(startup.REFERENCE, timing.KEY)
        require(hashes == original['request_hashes'][str(timing.READ)], 'the exact compact Q8 wire changed')
        return hashes[:RUNS]

    def observe(policy, row, _plan):
        after = policy.after_execution

        def complete(outcome, data, plan):
            after(outcome, data, plan)
            for route, sample in zip(outcome['routes'], outcome['samples'], strict=True):
                caller = route['gemm_caller']
                require((caller is not None) == (plan['arm'] == '1')
                        and (caller is None or 0 < caller['whole_prefill_scope_s'] <= sample['prompt_ms'] / 1000 + .001),
                        'the caller observer escaped the measured native prefill interval')
            require(outcome['warmup_history'] == row['warmup_reference'], 'the caller trial changed warmup work')
            outcome['matches_historical_work'] = [matched_work(route) == reference for route, reference in
                                                  zip(outcome['routes'], row['compact_work'], strict=True)]
            outcome['clean_speed'] = False

        policy.after_execution = complete
        return policy

    ctx.wire_hashes = wire
    trial = ctx.experiment(preparing=preparing, decorate_policy=observe)
    trial.pins = timing.legacy.sweep.adapters.pin_reader(trial.pins, (
        build.THIS, span.THIS, startup.THIS, timing.THIS, Path(bench_engine.__file__).resolve().relative_to(bank.P).as_posix()))
    return trial


if __name__ == '__main__':
    action, = sys.argv[1:]
    if action.startswith('check-'):
        stage = action.removeprefix('check-')
        require(sys.executable == bank.basis.reference.model.PYTHON and stage in ('prepare', *timing.checks.ORDER),
                'use the pinned interpreter and one caller image fixture stage')
        with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            build.builder.guards.no_model_owners([])
            check_context().execute(stage)
    else:
        timing.clock.main(experiment(preparing=action == 'prepare'))
