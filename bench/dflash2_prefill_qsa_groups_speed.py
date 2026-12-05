"""Compare explicit and grouped QSA IDs on the measured two-pass JIT route."""

from pathlib import Path
from statistics import median
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_owned_kv_stage_speed as reference
import dflash2_prefill_qsa_groups_context as context


bank, basis, require = reference.bank, reference.basis, reference.require
legacy, builder = reference.sweep, bank.builder
KEY = 'dflash2_prefill_qsa_groups_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
SELECTOR = context.SELECTOR
VARIED = (SELECTOR,)
ORDER = ('explicit', 'grouped', 'grouped', 'explicit', 'explicit', 'grouped')
PLAN = dict(reference.PLAN, order=list(ORDER),
    scope='Use the same JIT executable, direct BF16 writer, borrowed Attention input, aligned KV, '
          'and resident two-pass placement. Only the ID format changes before exec.',
    gates='Require the exact-build small and boundary fixtures and all four model context cases. '
          'Compare the historical four standard warmups and exact request hashes before continuing. '
          'Verify the chosen ID format in all QSA layers of both completed passes.',
    statistic='Require matched work and a lower subsequent prefill median in all three opposite-order '
              'pairs, with median paired subsequent client TTFT no higher. Report first-use separately. '
              'Check 1000 tok/s on all three grouped warmed process medians independently of advancement.',
    limits='This is a prefill speed screen. The 24-token output checks handoff work. '
           'Agent and thinking-enabled sustained generation on both workload classes govern selection.')


def baseline(_legacy):
    committed = basis.validation.committed(bank.RESULT)
    measured = bank.previous.read(reference.ROOT / 'record.json')
    original = committed[reference.KEY]
    context_gate = committed[context.KEY]
    ctx = context.experiment()
    native, donor, identity = ctx.runtime()
    require(reference.control.overlay.reference.closed(original, 'closed') and basis.compact(measured) == original
            and original['decision']['prefill_screen_passed']
            and original['request_hashes'] == {str(legacy.READ): list(legacy.WIRES)}
            and native['base_binary'] == original['binary']
            and native['base_build_sha256'] == original['native_build_sha256']
            and native['paired_baseline_sha256'] == bank.signature(original),
            'recover the exact paired two-pass reference')
    case = bank.previous.read(context.ROOT / 'record.json')
    require(ctx.compact(case) == context_gate and context.physical.overlay.reference.closed(context_gate, 'closed')
            and context_gate['build_sha256'] == identity and context_gate['binary'] == native['binaries']['strata']
            and context_gate['diagnostic'] == native['binaries']['strata_full_context_diagnostic']
            and context_gate['native_source_commit'] == native['native_source_commit']
            and all(context_gate[k] == donor[k] for k in ('grouped_fixture_sha256', 'grouped_context_control_sha256'))
            and tuple(context_gate['outcomes']) == context.reference.ORDER
            and all(outcome['passed'] and outcome['ownership_closed'] and outcome['native_exit_code'] == 0
                    and not outcome['fresh_faults'] for outcome in context_gate['outcomes'].values())
            and not context_gate['outcomes']['ordinary']['grouped_work']
            and all(context_gate['outcomes'][arm]['grouped_work'] for arm in ('fresh', 'parked', 'stop'))
            and context_gate['outcomes']['fresh']['requests']['fill']['state']['L'] == str(context.physical.CAPACITY)
            and context_gate['outcomes']['parked']['requests']['restore-full']['snapshot']['result'] == 'PASS'
            and context_gate['outcomes']['stop']['cancelled']['retry_from_zero'],
            'pass the grouped model context and independent short control on the exact engine first')
    shared = ('boot', 'driver', 'runtime_manifest', 'native_validation_probe', 'model_assets', 'dflash2_assets',
              'environment_template', 'python_selected', 'ordinary_control')
    require(all(measured[k] == donor[k] for k in shared), 'reference model or runtime differs from context')
    keep = (*shared, 'configuration', 'template', 'python_contract', 'validated_dflash2_args', 'request_hashes')
    return dict({k: measured[k] for k in keep}, binary=native['binaries']['strata'],
                native_build_sha256=identity, native_source_commit=native['native_source_commit'],
                original_speed_sha256=bank.signature(original), grouped_context_sha256=bank.signature(context_gate),
                grouped_fixture_sha256=donor['grouped_fixture_sha256'], frozen_warmup=original['decision']['warmup_history'])


def environment(reader, row, plan):
    env = reference.environment(reader, row, dict(plan, arm='borrow'))
    require(SELECTOR not in env and env['STRATA_SYCL_PREFILL_QSA_MATH'] == 'bf16-prefix-ordered-exp'
            and env['STRATA_SYCL_PREFILL_SAME_QUEUE'] == '1' and env['STRATA_SYCL_SELECT_RADIX4'] == '1'
            and env['STRATA_SYCL_PREFILL_TOPK_EARLY'] == '0'
            and not set(env) & {'STRATA_SYCL_PREFILL_QSA_AOT', 'STRATA_SYCL_PREFILL_QSA_JIT_STARTUP',
                                'STRATA_SEL_OVERLAP', 'STRATA_IDX_FP16_CHECK', 'STRATA_QSA_DUMP'},
            'hold the measured ordered-exp JIT route and diagnostic settings')
    return dict(env, **{SELECTOR: str(int(plan['arm'] == 'grouped'))})


def request_route(reader, text, plan):
    route = reference.request_route(reader, text, dict(plan, arm='borrow'))
    selected = context.selection_work(text, reference.original.SPANS, grouped=plan['arm'] == 'grouped')
    return dict(route, selection=selected)


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER)
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] and len(p['samples']) == legacy.RUNS for p in processes)
            and len({p['binary']['sha256'] for p in processes}) == 1,
            'require six complete independent processes of the same binary')

    def clocks(process):
        first, *subsequent = process['samples']
        return dict(first_prompt_ms=first['prompt_ms'], first_ttft_s=first['ttft_s'],
                    subsequent_prompt_ms=median(s['prompt_ms'] for s in subsequent),
                    subsequent_ttft_s=median(s['ttft_s'] for s in subsequent))

    def work(process):
        return [dict({k: v for k, v in route.items() if k not in ('selection', 'passes')}, passes=[
            {k: v for k, v in window.items() if k != 'available_bytes'} for window in route['passes']])
            for route in process['routes']]

    times = [clocks(p) for p in processes]
    pairs = []
    for first in range(0, len(processes), 2):
        a, b = first, first + 1
        stock, trial = (a, b) if ORDER[a] == 'explicit' else (b, a)
        pairs.append(dict(matched_work=work(processes[stock]) == work(processes[trial]),
                          **{k: times[trial][k] / times[stock][k] for k in times[stock]}))
    rates = [1000 * legacy.READ / t['subsequent_prompt_ms'] for t in times]
    warm_gain = all(p['matched_work'] and p['subsequent_prompt_ms'] < 1 for p in pairs)
    ttft_preserved = median(p['subsequent_ttft_s'] for p in pairs) <= 1
    return dict(pairs=pairs, process_clocks=times, process_warm_pp_tps=rates,
                prefill_screen_passed=warm_gain and ttft_preserved, warm_ttft_preserved=ttft_preserved,
                grouped_all_process_medians_1000=all(t >= 1000 for t, arm in zip(rates, ORDER) if arm == 'grouped'),
                adopted=False)


def experiment():
    ctx = reference.experiment(sys.modules[__name__])
    ctx.pins = legacy.sweep.adapters.pin_reader(ctx.pins, (context.THIS, context.device.THIS, context.device.build.THIS))

    def before_timing(outcome, row, plan):
        reference.before_timing(outcome, row, plan)
        require(outcome['warmup_history'] == row['frozen_warmup'], 'historical warmup work differs')

    ctx.before_timing = before_timing
    return ctx


if __name__ == '__main__':
    reference.control.clock.main(experiment())
