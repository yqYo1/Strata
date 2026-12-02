"""Measure the direct attention-bank reader with the writer and KV policy fixed."""

from pathlib import Path
from statistics import median
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_mode16_input_context as context
import dflash2_prefill_tap_kv_speed as kv
import dflash2_prefill_sweep_speed as sweep


bank, basis, require = kv.bank, kv.basis, kv.require
control, physical = kv.control, context.physical
KEY = 'dflash2_prefill_mode16_aligned_input_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('copy', 'borrow', 'borrow', 'copy')
SELECTOR = context.reader.INPUT
SPANS = (physical.CUT, sweep.READ - 1 - physical.CUT)
PLAN = dict(control.PLAN, order=list(ORDER),
    scope='Compare scratch copies and bank borrowing at the same two-pass extent. Hold the existing '
          'direct writer, aligned KV retention, BF16, 32-slot expert bank and decode fixed.',
    gates='Require same-build exact-alias correctness through full fill, parked suffix/RESTORE and STOP. '
          'Validate both pass extents, the direct writer, per-window attention input counters and non-input work.',
    statistic='Require a lower subsequent-request prefill median in both opposite-order pairs. Record first-use '
              'speed and client TTFT separately. Separate observed copy requests and end-to-end improvement.')


def baseline(legacy):
    proof = kv.baseline(legacy)
    state = basis.validation.committed(bank.RESULT, (context.KEY,))
    original = context.aligned_control(proof['binary'], proof['native_build_sha256'])
    require(physical.overlay.reference.closed(state, 'closed') and state['binary'] == proof['binary']
            and state['build_sha256'] == proof['native_build_sha256'] and state['attention_input_reference'] == context.REFERENCE
            and state['aligned_control_reference'] == context.FAILED_KV_TIMING
            and tuple(state['outcomes']) == tuple(context.CASES) and all(
                v['passed'] and v['ownership_closed'] and not v['fresh_faults'] and v['native_exit_code'] == 0
                and v['kv_policy'] == 'aligned' and v['attention_input_borrowed'] is borrow
                and tuple(w['rows'] for w in v['attention_input']) == context.SPANS[route]
                and all(w['borrowed'] == (w['eligible'] if borrow else 0)
                        and (w['copy_bytes'] == 0) == borrow for w in v['attention_input'])
                for (route, borrow), v in zip(context.CASES.values(), state['outcomes'].values(), strict=True)),
            'complete copy and exact-alias checks with aligned KV first')
    return dict(proof, resident_input_context_sha256=bank.signature(state), aligned_control_sha256=bank.signature(original))


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(p['passed'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER), 'need four independent completed processes')

    def work(process):
        result = []
        for route in process['routes']:
            other = {k: v for k, v in route.items() if k not in ('attention_input', 'passes')}
            passes = [{k: v for k, v in window.items() if k != 'available_bytes'} for window in route['passes']]
            result.append(dict(other, passes=passes))
        return result

    times = [median(s['prompt_ms'] for s in p['samples'][1:]) for p in processes]
    ttfts = [median(s['ttft_s'] for s in p['samples'][1:]) for p in processes]
    pairs = [dict(prefill=times[b] / times[a], ttft=ttfts[b] / ttfts[a],
                  matched_other_work=work(processes[a]) == work(processes[b]))
             for a, b in ((0, 1), (3, 2))]
    rates = [1000 * sweep.READ / ms for ms in times]
    return dict(pairs=pairs, process_warm_pp_tps=rates,
                prefill_screen_passed=all(r['matched_other_work'] and r['prefill'] < 1 for r in pairs),
                borrow_both_processes_1000=all(rates[i] >= 1000 for i in (1, 2)), adopted=False)


def experiment():
    module = basis.core.source.device.load_module('mode16_attention_input_timing', control.__file__)
    direct_environment, direct_route = module.environment, module.route
    module.ROOT, module.KEY, module.THIS, module.ORDER = ROOT, KEY, THIS, ORDER
    module.PLAN, module.VARIED, module.baseline, module.decision = PLAN, (SELECTOR,), baseline, decision

    def environment(legacy, row, plan):
        env = direct_environment(legacy, row, dict(plan, arm='two-direct'))
        require(env[kv.SELECTOR] == '1', 'the baseline KV setting changed')
        return dict(env, **{SELECTOR: str(int(plan['arm'] == 'borrow'))})

    def route(legacy, text, plan):
        result = direct_route(legacy, text, dict(plan, arm='two-direct'))
        return dict(result, attention_input=context.input_windows(text, SPANS,
            borrow=plan['arm'] == 'borrow', trace_layers=False))

    module.environment, module.route = environment, route
    ctx = module.experiment()
    ctx.pins = sweep.sweep.adapters.pin_reader(ctx.pins, (control.THIS, kv.THIS, context.THIS))
    return ctx


if __name__ == '__main__':
    control.clock.main(experiment())
