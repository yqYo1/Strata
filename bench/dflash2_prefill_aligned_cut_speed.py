"""Compare the fixed and earlier compact Q8 cut on one candidate binary."""

import fcntl
from pathlib import Path
from statistics import median
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_aligned_cut_build as build
import dflash2_prefill_aligned_cut_route as route
import dflash2_prefill_q8_handoff_memory as handoff
import dflash2_prefill_q8_value_check as checks


bank, require = build.bank, build.require
timing, clock = route.timing, route.timing.clock
loader = bank.basis.core.source.device.load_module
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ROUTE = Path(route.__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_aligned_cut_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
BOUNDARY_KEY = 'dflash2_prefill_aligned_cut_boundary_v1'
BOUNDARY_ROOT = bank.B / BOUNDARY_KEY.replace('_', '-')
CHECK_KEY = 'dflash2_prefill_aligned_cut_checks_v1'
CHECK_ROOT = bank.B / CHECK_KEY.replace('_', '-')
SELECTOR = 'STRATA_SYCL_PREFILL_TWO_PASS_CUT'
FIXED, EARLIER = map(str, route.CAPACITY_CUTS)
ORDER = (FIXED, EARLIER, EARLIER, FIXED, FIXED, EARLIER)
BOUNDARY_EARLIER = str(route.BOUNDARY_CUTS[1])
BOUNDARY_ORDER = (FIXED, BOUNDARY_EARLIER, BOUNDARY_EARLIER, FIXED, FIXED, BOUNDARY_EARLIER)
PLAN = dict(order=list(ORDER), read=route.CAPACITY_READ, context=route.CONTEXT,
    requests_per_process=timing.RUNS, selector=SELECTOR,
    scope='Use one candidate binary, compact Q8 scratch, four standard warmups and the original '
          'three exact fresh prefill-only bodies. Change only the first-pass cut.',
    gates='Verify the exact cut, both full resident passes, all QSA extents, checked expert bank and '
          'DFlash2 handoff. Keep other serving settings, actual input and output cap fixed.',
    decision='Keep first-request and subsequent medians separate. Advance the earlier cut for '
             'a warm speed improvement in all three paired comparisons and no median warm TTFT loss. '
             'Record short-output work, state and sustained decode as separate questions.')
BOUNDARY_PLAN = dict(PLAN, order=list(BOUNDARY_ORDER), read=route.BOUNDARY_READ,
    scope='Use one candidate binary, compact Q8 scratch, four standard warmups and three newly '
          'counted 196609-token prefill-only bodies. Change only the first-pass cut.',
    gates='Require the fixed cut to decline the pair and actually spill BF16 rows. Require the '
          'earlier cut to complete both 98304-row resident passes with checked QSA extents and no spill. '
          'Check the exact body and DFlash2 work in both layouts.')


def basis():
    committed = handoff.clean_reference()
    seed = bank.previous.read(handoff.clean.ROOT / 'record.json')
    require(handoff.basis.compact(seed) == committed, 'the sealed fixed-cut cohort inputs changed')
    native = bank.previous.read(build.ROOT / 'record.json')
    require(checks.build.foundation.retained.closed(native, 'built'), 'complete the aligned-cut build first')
    build.experiment().check(native, historical=True)
    return native, seed


def check_context():
    ctx = loader('aligned_cut_fixture_checks', checks.__file__)
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.build, ctx.basis = CHECK_KEY, CHECK_ROOT, THIS, build.experiment(), basis
    original = ctx.plan

    def plan(native, reference, revision):
        value = original(native, reference, revision)
        value.pop('previous_setup_failure')
        return value

    ctx.plan = plan
    return ctx


def baseline():
    native, seed = basis()
    result = build.reference.validation.committed(bank.RESULT, (CHECK_KEY,))
    ctx = check_context()
    require(result['passed'] and result['complete'] and result['ownership_closed']
            and result['plan'] == ctx.plan(native, seed, result['plan']['controller_commit'])
            and tuple(item['stage'] for item in result['results']) == ctx.ORDER
            and all(item['passed'] and item['ownership_closed'] and not item.get('fresh_faults')
                    for item in result['results']), 'complete the aligned-cut host and Arc fixture checks first')
    keys = ('boot', 'driver', 'runtime_manifest', 'native_validation_probe', 'model_assets', 'dflash2_assets',
            'environment_template', 'python_selected', 'ordinary_control', 'configuration', 'template',
            'python_contract', 'validated_dflash2_args')
    return dict({key: seed[key] for key in keys}, binary=native['binaries']['strata'],
                native_source_commit=native['native_source_commit'],
                native_build_sha256=bank.signature(build.builder.compact(native)),
                checks_sha256=bank.signature(result), clean_reference_sha256=bank.signature(handoff.basis.compact(seed)))


def decision(processes, order):
    require(tuple(p['arm'] for p in processes) == order and all(
        p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
        and not p['fresh_faults'] for p in processes)
        and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(order),
        'require six independently closed cut comparison processes')

    def clocks(process):
        first, *warm = process['samples']
        return dict(first_prefill_ms=first['prompt_ms'], first_ttft_s=first['ttft_s'],
                    warm_prefill_ms=median(s['prompt_ms'] for s in warm),
                    warm_ttft_s=median(s['ttft_s'] for s in warm))

    pairs = []
    for first, second in zip(processes[::2], processes[1::2], strict=True):
        fixed, earlier = (first, second) if first['arm'] == FIXED else (second, first)
        a, b = clocks(fixed), clocks(earlier)
        ratios = {key: b[key] / value for key, value in a.items()}
        matched = all(x['native_request'] == y['native_request'] and x['decode_cpu'] == y['decode_cpu']
                      for x, y in zip(fixed['routes'], earlier['routes'], strict=True))
        pairs.append(dict(fixed=a, earlier=b, earlier_over_fixed=ratios, short_decode_work_matches=matched))
    passed = all(pair['earlier_over_fixed']['warm_prefill_ms'] < 1 for pair in pairs)
    ttft = median(pair['earlier_over_fixed']['warm_ttft_s'] for pair in pairs)
    return dict(pairs=pairs, prefill_screen_passed=passed and ttft <= 1, sustained_decode_qualified=False,
                physical_context_qualified=False, adopted=False)


def experiment(*, preparing, boundary=False):
    module = loader('aligned_cut_prefill_speed', timing.__file__)
    if boundary:
        module.KEY, module.ROOT, module.ORDER, module.PLAN = BOUNDARY_KEY, BOUNDARY_ROOT, BOUNDARY_ORDER, BOUNDARY_PLAN
        module.READ, module.WORKLOAD = route.BOUNDARY_READ, BOUNDARY_KEY
        check_route = route.boundary_route
    else:
        module.KEY, module.ROOT, module.ORDER, module.PLAN = KEY, ROOT, ORDER, PLAN
        check_route = route.capacity_route
    module.THIS, module.SELECTOR = THIS, SELECTOR
    module.baseline = baseline
    module.decision = lambda processes: decision(processes, module.ORDER)
    count_wires = module.wire_hashes

    def environment(row, plan):
        env = timing.environment(row, dict(plan, arm='compact'))
        require(SELECTOR not in env and plan['arm'] in module.ORDER, 'a cut is already set on the fixed reference')
        return dict(env, **{SELECTOR: plan['arm']})

    def wires(assets):
        hashes = count_wires(assets)
        if not boundary:
            original = build.reference.validation.committed(bank.RESULT, (timing.KEY,))
            require(hashes == original['request_hashes'][str(route.CAPACITY_READ)], 'the original timed bodies changed')
        return hashes

    module.environment, module.wire_hashes = environment, wires
    module.request_route = lambda frame, plan: check_route(frame, int(plan['arm']))
    ctx = module.experiment(preparing=preparing)
    sources = (ROUTE, build.THIS, checks.THIS, timing.THIS, handoff.THIS)
    ctx.pins = timing.legacy.sweep.adapters.pin_reader(ctx.pins, sources)
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    if action.startswith('check-'):
        step = action.removeprefix('check-')
        require(sys.executable == bank.basis.reference.model.PYTHON and step in ('prepare', *checks.ORDER),
                'use the pinned interpreter and one same-build check stage')
        with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            build.builder.guards.no_model_owners([])
            check_context().execute(step)
    else:
        boundary = action.startswith('boundary-')
        stage = action.removeprefix('boundary-')
        sys.argv[1] = stage
        clock.main(experiment(preparing=stage == 'prepare', boundary=boundary))
