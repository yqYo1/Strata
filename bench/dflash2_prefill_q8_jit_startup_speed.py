"""Compare direct-Q8 JIT schedules on the same compact serving image."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
from statistics import geometric_mean, median
import sys
from threading import Event
import time

sys.dont_write_bytecode = True
import dflash2_prefill_jit_startup_speed as previous_startup
import dflash2_prefill_q8_jit_startup_build as build
import dflash2_prefill_q8_value_speed as timing


bank, basis, require = timing.bank, timing.basis, timing.require
startup = previous_startup.startup
loader = basis.core.source.device.load_module
checks = timing.checks
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_q8_jit_startup_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
CHECK_KEY = 'dflash2_prefill_q8_jit_startup_checks_v1'
CHECK_ROOT = bank.B / CHECK_KEY.replace('_', '-')
REFERENCE = 'a3f2ce23dc2b7ced2adb7547efcc040e20263351'
SELECTOR = previous_startup.SELECTOR
ORDER = previous_startup.ORDER
PLAN = dict(timing.PLAN, order=list(ORDER), selector=SELECTOR,
    extent={'compact': timing.PLAN['extent']['compact']},
    scope='Compare no preparation, serial preparation and overlap with buffered GGUF reading in three cyclic blocks. '
          'Use one compact-Q8 image, four regular warmups, the three original long bodies and empty private NEO caches.',
    acceptance='Require the selected direct Q8 bundle and actual scheduling, identical resident prefill work and short '
               'DFlash2 handoff across arms. Report readiness brackets, first long PP and client TTFT, launch to first '
               'long output, and medians of subsequent requests. Keep serial versus none and overlap versus serial '
               'separate. Overlap must beat no preparation on launch to first long output and first TTFT in at least '
               'two blocks and by geometric mean. Subsequent prefill and TTFT must each preserve geometric mean. '
               'This screen does not replace sustained decode, task, agent or context qualification.')


def native_and_reference():
    image = bank.previous.read(build.ROOT / 'record.json')
    build.experiment().check(image, historical=True)
    seed = bank.previous.read(timing.ROOT / 'record.json')
    archived = bank.previous.historic(REFERENCE, timing.KEY)
    require(build.closed(seed, 'closed') and basis.compact(seed) == archived
            and seed['decision']['prefill_screen_passed']
            and seed['binary'] == image['retained_references']['prefill']
            and image['driver'] == seed['driver'], 'require the original closed compact Q8 reference')
    return image, seed


def check_context():
    ctx = loader('compact_q8_startup_fixture_checks', checks.__file__)
    ctx.KEY, ctx.ROOT, ctx.THIS = CHECK_KEY, CHECK_ROOT, THIS
    ctx.build, ctx.basis = build.experiment(), native_and_reference
    original_plan = ctx.plan

    def plan(image, reference, revision):
        pinned = original_plan(image, reference, revision)
        pinned.pop('previous_setup_failure')
        return pinned

    ctx.plan = plan
    return ctx


def prefill_work(route):
    def stable(entry):
        return {key: value for key, value in entry.items() if key not in ('free', 'max_alloc')}

    return dict(route, admission=stable(route['admission']), passes=[
        dict(part, owner=stable(part['owner'])) for part in route['passes']])


def baseline():
    image, seed = native_and_reference()
    result = basis.validation.committed(bank.RESULT, (CHECK_KEY,))
    require(result['complete'] and result['passed'] and result['ownership_closed']
            and result['plan'] == check_context().plan(image, seed, result['plan']['controller_commit'])
            and tuple(item['stage'] for item in result['results']) == checks.ORDER
            and all(item['passed'] and item['ownership_closed'] and not item.get('fresh_faults')
                    for item in result['results']), 'complete the same-build compact Q8 guards first')
    samples = [p for p in seed['processes'] if p['arm'] == 'compact']
    reference_work = [prefill_work(r) for r in samples[0]['routes']]
    require(len(samples) == 3 and len(reference_work) == timing.RUNS
            and all(p['warmup_history'] == samples[0]['warmup_history']
                    and [prefill_work(r) for r in p['routes']] == reference_work for p in samples),
            'the original compact Q8 work changed between processes')
    fields = ('boot', 'driver', 'runtime_manifest', 'native_validation_probe', 'model_assets',
              'dflash2_assets', 'environment_template', 'python_selected', 'ordinary_control',
              'configuration', 'template', 'python_contract', 'validated_dflash2_args')
    return dict({key: seed[key] for key in fields}, binary=image['binaries']['strata'],
                native_source_commit=image['native_source_commit'],
                native_build_sha256=bank.signature(build.retained.builder.compact(image)),
                fixture_sha256=bank.signature(result), clean_reference_sha256=bank.signature(basis.compact(seed)),
                compact_work=reference_work, warmup_reference=samples[0]['warmup_history'])


def environment(row, plan):
    env = timing.environment(row, dict(plan, arm='compact'))
    require(plan['arm'] in ORDER and SELECTOR not in env and env['SYCL_CACHE_PERSISTENT'] == '0'
            and not any(key.startswith('NEO_CACHE_') for key in env), 'unexpected startup or driver cache setting')
    return dict(env, NEO_CACHE_DIR=str(Path(plan['root']) / 'neo'), NEO_CACHE_PERSISTENT='1', NEO_CACHE_STATS='0',
                STRATA_UNBUFFERED_LOAD='0', **{SELECTOR: plan['arm']})


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(
        p['passed'] and p['complete'] and p['clean_speed'] and p['ownership_closed']
        and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes)
        and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER),
        'require nine independently closed startup processes')

    def metrics(process):
        first, *later = process['samples']
        return dict(launch_to_first=process['launch_to_first_output_s'], first_prefill=first['prompt_ms'],
                    first_ttft=first['ttft_s'], later_prefill=median(s['prompt_ms'] for s in later),
                    later_ttft=median(s['ttft_s'] for s in later), load=process['arena_startup']['load_s'])

    comparisons = {}
    for candidate, control in (('serial', 'none'), ('overlap', 'serial'), ('overlap', 'none')):
        pairs = []
        for start in range(0, len(processes), 3):
            block = {p['arm']: metrics(p) for p in processes[start:start + 3]}
            pairs.append({key: block[candidate][key] / value for key, value in block[control].items()})
        ratios = {key: geometric_mean(pair[key] for pair in pairs) for key in pairs[0]}
        gain = all(ratios[k] < 1 and sum(pair[k] < 1 for pair in pairs) >= 2
                   for k in ('launch_to_first', 'first_ttft'))
        warm = all(ratios[k] <= 1 for k in ('later_prefill', 'later_ttft'))
        comparisons[f'{candidate}_over_{control}'] = dict(pairs=pairs, geometric_means=ratios,
                                                          first_gain=gain, subsequent_preserved=warm,
                                                          eligible=gain and warm)
    return dict(comparisons=comparisons, eligible=comparisons['overlap_over_none']['eligible'], adopted=False,
                first_requests_at_1000={mode: sum(p['samples'][0]['prompt_ms'] <= timing.READ
                    for p in processes if p['arm'] == mode) for mode in previous_startup.MODES})


def startup_observer(policy, row, plan, pool, stopped):
    root = Path(plan['root'])
    ready = offset = None
    original_gate, original_after = policy.observe_gate, policy.after_execution

    def lifetime(outcome, edge, _clock):
        nonlocal ready, offset
        if edge == 'begin':
            (root / 'neo').mkdir(mode=0o700)
            offset = startup.boottime_offset()
            outcome['benchmark_launch_monotonic_ns'] = time.monotonic_ns()
            ready = pool.submit(startup.cache.read_ready, plan, stopped)

    def gate(outcome, request, edge, clock):
        original_gate(outcome, request, edge, clock)
        if (request, edge) == (0, 'begin'):
            previous_startup.reference.observe_gate(outcome, request, edge, clock)
            outcome['readiness'] = ready.result(timeout=1)
            require(outcome['readiness']['native'] == outcome['native_identity']
                    and outcome['warmup_history'] == row['warmup_reference'], 'startup owner or warmup work changed')
            log = (root / 'engine.stderr').read_text()
            require(log.count('strata prefill: QSA JIT value source=direct-q8\n') == 1,
                    'the startup hook did not select direct Q8')
            outcome['arena_startup'] = previous_startup.loader_intervals(log, plan['arm'])

    def after(outcome, data, case):
        original_after(outcome, data, case)
        require([prefill_work(route) for route in outcome['routes']] == row['compact_work'],
                'compact resident prefill or short DFlash2 work changed')
        result_path, = (root / 'bench').glob('*/results.json')
        result = bank.previous.read(result_path)
        first = result['results']['prefill_only']['requests'][0]['client_interval']
        launch = outcome['benchmark_launch_monotonic_ns']
        events = timing.owned.warmup.journal(root)
        short, = (e['sample'] for e in events if e['kind'] == 'result' and e['phase'] == 'warm-up/chat')
        readiness = startup.clocks(outcome['readiness'], (offset, startup.boottime_offset()), launch,
                                   result['startup_health_monotonic_ns'], short['client_interval'])
        arena = outcome['arena_startup']
        t0, t1 = first['request_begin_monotonic_ns'], first['first_output_monotonic_ns']
        ready_upper = launch + round(readiness['launch_to_ready_s'][1] * 1e9)
        warmup_end = short['client_interval']['request_end_monotonic_ns']
        require(launch < arena['read_ns'][0] < arena['joined_ns'] <= ready_upper
                and warmup_end <= t0 < t1
                and abs((t1 - t0) / 1e9 - outcome['samples'][0]['ttft_s']) <= .002,
                'loader, startup readiness and client clocks do not agree')
        outcome.update(startup=readiness, launch_to_first_output_s=(t1 - launch) / 1e9)

    policy.observe_lifetime, policy.observe_gate, policy.after_execution = lifetime, gate, after
    return policy


def experiment(*, preparing):
    ctx = loader('compact_q8_startup_model_speed', timing.__file__)
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER, ctx.PLAN, ctx.SELECTOR = ROOT, KEY, THIS, ORDER, PLAN, SELECTOR
    ctx.baseline, ctx.environment, ctx.decision = baseline, environment, decision
    ctx.request_route = lambda text, plan: timing.request_route(text, dict(plan, arm='compact'))

    def wires(assets):
        hashes = timing.wire_hashes(assets)
        archived = bank.previous.historic(REFERENCE, timing.KEY)
        require(hashes == archived['request_hashes'][str(timing.READ)], 'the original compact timing bodies changed')
        return hashes

    ctx.wire_hashes = wires
    pool = stopped = None
    def observe(policy, row, plan):
        return startup_observer(policy, row, plan, pool, stopped)

    campaign = ctx.experiment(preparing=preparing, decorate_policy=observe)
    run = campaign.run

    def observe_run(index):
        nonlocal pool, stopped
        stopped = Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                run(index)
            finally:
                stopped.set()

    campaign.run = observe_run
    campaign.pins = timing.legacy.sweep.adapters.pin_reader(campaign.pins, (
        timing.THIS, build.THIS, previous_startup.THIS, startup.THIS,
        Path(startup.cache.__file__).resolve().relative_to(bank.P).as_posix(), previous_startup.reference.THIS))
    return campaign


if __name__ == '__main__':
    action, = sys.argv[1:]
    if action.startswith('check-'):
        step = action.removeprefix('check-')
        require(sys.executable == bank.basis.reference.model.PYTHON and step in ('prepare', *checks.ORDER),
                'use the pinned interpreter and one same-build check stage')
        with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            build.retained.builder.guards.no_model_owners([])
            check_context().execute(step)
    else:
        timing.clock.main(experiment(preparing=action == 'prepare'))
