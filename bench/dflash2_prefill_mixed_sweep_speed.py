"""Compare the existing mode16 and mode10 sweep policies below the two-mode16 floor."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_aligned_cut_context as context
import dflash2_prefill_aligned_cut_route as route
import dflash2_prefill_aligned_cut_speed as aligned
from prefill_workspace_admission import one


bank, require, timing, clock = aligned.bank, aligned.require, aligned.timing, aligned.clock
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_mixed_sweep_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
READ, CUT = 172034, 98304
TAIL = READ - 1 - CUT
SWEEP = 'STRATA_SYCL_PREFILL_SPLIT_HOST_RESIDUAL'
FIXED, MIXED = '2', '1'
ORDER = (FIXED, MIXED, MIXED, FIXED, FIXED, MIXED)
PLAN = dict(aligned.BOUNDARY_PLAN, order=list(ORDER), read=READ, selector=SWEEP,
    scope='Use one aligned-cut binary with standard warmups and three fresh counted input bodies. '
          'Compare the fixed-cut policy with the existing host-spill sweep policy.',
    gates='Require one spilled mode10 pass in the control. Require two resident passes at '
          '(0,98304) mode16 and (98304,73729) mode10 in the sweep arm. Check QSA and DFlash2 work.',
    decision='Keep first-use and subsequent clocks separate. Require faster subsequent prefill '
             'in each pair and no median subsequent client TTFT increase before advancing.')


def baseline():
    row = aligned.baseline()
    result = aligned.build.reference.validation.committed(bank.RESULT, (context.KEY,))
    outcomes = result['outcomes']
    require(timing.legacy.closed(result) and tuple(outcomes) == context.ORDER
            and all(case['passed'] and case['complete'] and case['ownership_closed']
                    and case['native_exit_code'] == 0 and not case['fresh_faults']
                    for case in outcomes.values())
            and result['binary'] == row['binary']
            and result['native_source_commit'] == row['native_source_commit']
            and result['build_sha256'] == row['native_build_sha256']
            and outcomes['auto-full']['requests']['fill']['state']['L'] == str(route.CONTEXT)
            and outcomes['parked']['snapshot']['result'] == 'PASS'
            and outcomes['stop']['cancelled']['retry_from_zero'],
            'require closed aligned-cut context and lifecycle checks on this native image')
    return dict(row, aligned_context_sha256=bank.signature(result))


def resident_mode10(frame):
    split = one(frame, 'strata MoE split admission: ')
    owner = one(frame, 'strata prefill Q8 V owner: ')
    residual = one(frame, 'strata prefill: layer-major candidate, ')
    mode = one(frame, 'strata MoE window configuration: ')
    bank_owner = one(frame, 'strata MoE expert bank: ')
    require(split['active'] == split['decode_changed'] == '0' and int(split['rows']) == TAIL
            and owner['storage'] == 'compact' and owner['overlay'] == '0'
            and [int(owner[k]) for k in ('start', 'rows', 'prefix_bytes')]
                == [CUT, TAIL, route.prefix_bytes(READ - 1)]
            and 0 < int(owner['prefix_bytes']) <= min(int(owner['free']), int(owner['max_alloc']))
            and mode['requested_mode'] == '16' and mode['effective_mode'] == '10'
            and int(mode['maximum_rows']) == TAIL
            and residual['residual_dtype'] == 'bf16' and residual['residual_host'] == '0'
            and [int(residual[k]) for k in ('tokens', 'chunk', 'residual_gpu_rows', 'residual_gpu')]
                == [TAIL, route.CHUNK, TAIL, TAIL * 20480]
            and bank_owner['staged'] == '1'
            and bank_owner['requested_slots'] == bank_owner['effective_slots'] == '32',
            'the absolute mode10 tail is not fully resident with the staged bank')
    return dict(start=CUT, rows=TAIL, mode=10, prefix_bytes=int(owner['prefix_bytes']),
                available_bytes=int(owner['free']))


def mixed_pair(frame, *, start, rows, first_rows):
    require((start, rows, first_rows) == (0, READ - 1, CUT)
            and 'strata prefill two-pass:' not in frame, 'unexpected resident sweep selection')
    _, first, second = re.split(r'(?m)(?=^strata MoE split admission:)', frame)
    head = dict(route.physical.resident_pass(first, 0, CUT, direct=True), mode=16)
    tail = resident_mode10(second)
    for text, part in ((first, head), (second, tail)):
        work = one(text, 'strata MoE accumulator window: ')
        uploads = one(text, 'strata MoE expert bank complete: ')
        require(work['windows'] == '48' and work['GPU_resident_windows_only'] == '1'
                and int(work['maximum_rows']) == part['rows']
                and uploads['total_slots'] == '32' and uploads['final_drain'] == 'checked'
                and int(uploads['uploads']) == int(work['dequants']) > 0
                and int(uploads['requested_H2D_bytes']) > 0,
                'the resident pass did not retire its complete expert work')
        part.update(kv=timing.legacy.clean_kv(text, part['start'], part['rows']),
                    expert_uploads=int(uploads['uploads']),
                    expert_requested_H2D_bytes=int(uploads['requested_H2D_bytes']))
    route.check_dispatch(frame, [(0, CUT), (CUT, TAIL)])
    return dict(cut=CUT, passes=[head, tail], checked_qsa_rows=12 * rows)


def experiment(*, preparing):
    module = aligned.loader('mixed_sweep_prefill_speed', timing.__file__)
    reader = aligned.loader('mixed_sweep_prefill_route', route.__file__)
    reader.resident_pair = mixed_pair
    module.KEY, module.ROOT, module.ORDER, module.PLAN = KEY, ROOT, ORDER, PLAN
    module.THIS, module.READ, module.WORKLOAD, module.SELECTOR = THIS, READ, KEY, SWEEP
    module.baseline = baseline

    def environment(row, plan):
        env = timing.environment(row, dict(plan, arm='compact'))
        require(env[SWEEP] == FIXED and aligned.SELECTOR not in env and plan['arm'] in ORDER,
                'require the fixed-cut environment and one explicit sweep policy')
        return dict(env, **{SWEEP: plan['arm']})

    def request_route(frame, plan):
        mixed = plan['arm'] == MIXED
        return reader.timed_route(frame, read=READ, first_rows=CUT if mixed else route.MAX_PASS_ROWS,
                                  resident=mixed)

    def decision(processes):
        require(tuple(p['arm'] for p in processes) == ORDER, 'expected the six paired sweep processes')
        arms = {FIXED: aligned.FIXED, MIXED: aligned.BOUNDARY_EARLIER}
        return aligned.decision([dict(p, arm=arms[p['arm']]) for p in processes], aligned.BOUNDARY_ORDER)

    module.environment, module.request_route, module.decision = environment, request_route, decision
    ctx = module.experiment(preparing=preparing)
    sources = (context.THIS, aligned.THIS, aligned.ROUTE, aligned.build.THIS, aligned.checks.THIS,
               aligned.handoff.THIS, timing.THIS, route.physical.THIS)
    ctx.pins = timing.legacy.sweep.adapters.pin_reader(ctx.pins, sources)
    return ctx


if __name__ == '__main__':
    clock.main(experiment(preparing=sys.argv[1:] == ['prepare']))
