"""Compare sustained DFlash2 decode after the two 196609-token prefill layouts."""

import fcntl
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_prefill_aligned_cut_context as physical
import dflash2_prefill_aligned_cut_speed as aligned
import dflash2_prefill_q8_value_continuation as base


bank, basis, clock, require = base.bank, base.basis, base.clock, base.require
route, timing = aligned.route, aligned.timing
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_aligned_cut_continuation_v1'
ROOT = bank.B / KEY.replace('_', '-')
INPUT_CASE = base.bench.long_generation.ALIGNED_CUT_INPUT_CASE
WORKLOAD_ID = 'aligned-cut-v1'
ORDER = aligned.BOUNDARY_ORDER
PLAN = dict(base.PLAN, order=list(ORDER), read=route.BOUNDARY_READ, selector=aligned.SELECTOR,
    scope='Compare three opposite-order pairs on the qualified aligned-cut image with compact Q8 scratch. '
          'Only the cut differs. Compare the first code and subsequent prose continuation across matching positions.',
    gates='Require frozen request bodies, a visible answer, at least 1024 outputs including thinking, and '
          'one native request per API sample. Require the fixed-cut spill or two resident earlier-cut passes, '
          'all QSA extents, DFlash2 activation with 2046 prompt rows, and the unchanged decode placement.')


def baseline():
    native, row, build_sha = physical.runtime()
    result = basis.validation.committed(bank.RESULT, (physical.KEY,))
    outcomes = result['outcomes']
    require(timing.legacy.closed(result) and tuple(outcomes) == physical.ORDER
            and result['build_sha256'] == build_sha and result['native_source_commit'] == row['native_source_commit']
            and result['binary'] == row['binary'] == native['binaries']['strata']
            and result['boundary_result_sha256'] == row['boundary_result_sha256']
            and all(case['passed'] and case['complete'] and case['ownership_closed']
                    and case['native_exit_code'] == 0 and not case['fresh_faults'] for case in outcomes.values())
            and outcomes['auto-full']['requests']['fill']['state']['L'] == str(route.CONTEXT)
            and outcomes['parked']['snapshot']['result'] == 'PASS'
            and outcomes['stop']['cancelled']['retry_from_zero'],
            'require the closed physical fill, RESTORE and STOP results on this image')
    return dict(row, aligned_context_sha256=bank.signature(result))


def environment(row, plan):
    env = timing.environment(row, dict(plan, arm='compact'))
    require(aligned.SELECTOR not in env and plan['arm'] in ORDER, 'expected a single planned prefill cut')
    return dict(env, **{aligned.SELECTOR: plan['arm']})


def request_route(frame, plan):
    rows = route.BOUNDARY_READ - 1
    cut = int(plan['arm'])
    require(cut in route.BOUNDARY_CUTS, 'expected one of the two measured cuts')
    placement = (route.resident_pair(frame, start=0, rows=rows, first_rows=cut)
                 if cut == route.BOUNDARY_CUTS[1] else route.spilled_request(frame, rows, cut))
    copies = list(map(int, timing.legacy.capacity.one(frame, clock.footer.COPY, 'decode expert footer')))
    tap, = timing.records(frame, 'strata DFlash2: eager, ')
    require(frame.count('strata prefill heads: target detached ') == 1
            and copies[:6] == [0] * 6 and 0 < copies[6] <= copies[7]
            and tap['prompt_tail_rows'] == '2046' and tap['cold_prefix'] == '0'
            and int(tap['vram_bytes']) > 0, 'DFlash2 handoff or decode placement differs')
    return dict(placement, decode_cpu=copies[6:], drafter_bytes=int(tap['vram_bytes']))


def routes(text, samples, arm):
    return base.routes(text, samples, arm, read=route.BOUNDARY_READ, route_reader=request_route)


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER, 'expected the committed cut order')
    # Both experiments use the same counterbalanced pairing and acceptance rules.
    aliases = dict(zip(ORDER[:2], base.ORDER[:2], strict=True))
    result = base.decision([dict(p, arm=aliases[p['arm']]) for p in processes])
    classes = result['observed_draft_classes']
    result['observed_draft_classes'] = {arm: classes[alias] for arm, alias in aliases.items()}
    result['sustained_70_all_earlier'] = result.pop('sustained_70_all_compact')
    return result


def experiment(wires):
    ctx = clock.experiment()
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.WORKLOAD_ID, ctx.protocol, ctx.routes = WORKLOAD_ID, PLAN, routes
    ctx.baseline = lambda: dict(baseline(), request_hashes=wires)
    ctx.configuration, ctx.environment = timing.legacy.configuration, environment
    profiles = base.continuation.standard.profiles
    ctx.pins = timing.legacy.sweep.adapters.pin_reader(aligned.experiment(preparing=False, boundary=True).pins, (
        THIS, base.THIS, physical.THIS, clock.THIS, base.continuation.THIS,
        base.continuation.standard.THIS, profiles.THIS, *profiles.profile.SOURCES))
    evidence = base.configure_exact_requests(ctx, wires, input_case=INPUT_CASE, workload_id=WORKLOAD_ID,
                                             selector=aligned.SELECTOR)
    ctx.evidence_reader = SimpleNamespace(read_complete_suite=evidence, decide=decision)
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON
            and action in ('prepare', 'host', *map(str, range(len(ORDER)))), 'use the pinned interpreter and stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists(), 'fresh sustained comparison only')
            wires = base.count_wires(baseline()['model_assets'], input_case=INPUT_CASE, workload_id=WORKLOAD_ID)
            clock.prepare(experiment(wires))
        else:
            result = basis.validation.committed(bank.RESULT, (KEY,))
            ctx = experiment(result['request_hashes'])
            if action == 'host':
                basis.comparison.host(ctx)
            else:
                ctx.run(int(action))
