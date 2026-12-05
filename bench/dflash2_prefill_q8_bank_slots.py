"""Compare demand-bank capacity on the retained compact two-pass image."""

from pathlib import Path
from statistics import geometric_mean
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_q8_value_speed as timing
import dflash2_prefill_qsa_overlay as overlay
from prefill_workspace_admission import STRIDE, records


bank, basis, require = timing.bank, timing.basis, timing.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_q8_bank_slots_v1'
ROOT = bank.B / KEY.replace('_', '-')
SELECTOR = 'STRATA_SYCL_PREFILL_EXPERT_BANK_SLOTS'
ORDER = ('32', '1', '1', '32')
RUNS = 2
PLAN = dict(timing.PLAN, order=list(ORDER), requests_per_process=RUNS,
    extent={arm: timing.PLAN['extent']['compact'] for arm in ORDER},
    scope='Two opposite-order pairs using the original compact Q8 binary, fixed 131072-row cut and four '
          'standard warmups. Time the first two original counted inputs. Only the demand bank slot count varies.',
    acceptance='Require both resident passes and the exact smaller device allocation, with the existing QSA, '
               'checked-drain and DFlash2 gates. Pair the actual expert uploads, KV work and decode counts. '
               'Compare first and subsequent PP and TTFT separately. Keep unmatched work descriptive.',
    stop='Stop on a wrong route, input, build, owner, validation or Xe fault. A slot comparison with 24 outputs '
         'is a capacity and timing screen. Full context, RESTORE, STOP and sustained decode remain separate.')


def reference():
    speed = basis.validation.committed(bank.RESULT, (timing.KEY,))
    require(timing.legacy.closed(speed) and speed['decision']['prefill_screen_passed']
            and speed['plan'] == timing.PLAN, 'require the original closed compact Q8 timing comparison')
    return speed


def baseline():
    row, original = timing.baseline(historical=True), reference()
    require(all(row[k] == original[k] for k in ('binary', 'native_source_commit', 'native_build_sha256',
                                                'configuration', 'driver', 'boot', 'runtime_manifest')),
            'use the exact same compact serving image and runtime')
    return dict(row, compact_timing_sha256=bank.signature(original))


def environment(row, plan):
    env = timing.environment(row, dict(plan, arm='compact'))
    require(env.get(SELECTOR) == '32' and env.get('STRATA_SYCL_PREFILL_ROLLING_UPLOAD', '0') == '0'
            and env.get('STRATA_SYCL_PREFILL_SPLIT_EXPERT_UPLOAD', 'demand') == 'demand'
            and plan['arm'] in ORDER, 'require the original in-order 32-slot demand policy')
    return dict(env, **{SELECTOR: plan['arm']})


def route(text, plan):
    result = timing.request_route(text, dict(plan, arm='compact'))
    slots = int(plan['arm'])
    banks = records(text, 'strata MoE expert bank: ')
    work = records(text, 'strata MoE accumulator window: ')
    admissions = records(text, 'strata MoE accumulator admission: ')
    for part, receipt, counter, budget in zip(result['passes'], banks, work, admissions, strict=True):
        uploads, = part.pop('uploads')
        rows = int(part['owner']['rows'])
        expected = overlay.mode16_workspace(rows)['fixed_bytes'] + (slots - 32) * STRIDE
        require(receipt['requested_slots'] == receipt['effective_slots'] == uploads['total_slots'] == str(slots)
                and receipt['staged'] == '1' and int(receipt['device_bytes']) == slots * STRIDE
                and int(receipt['host_slab_bytes']) == 512 * STRIDE
                and budget['requested_mode'] == '16' and int(budget['rows']) == rows
                and int(budget['fixed_including_headroom_bytes']) == expected <= int(budget['free_gpu_bytes'])
                and uploads['final_drain'] == 'checked' and uploads['permanent_hits'] == '0'
                and uploads['permanent_slots'] == str(slots - 1)
                and counter['windows'] == '48' and counter['GPU_resident_windows_only'] == '1'
                and int(uploads['uploads']) == int(counter['dequants']) > 0
                and int(uploads['requested_H2D_bytes']) > 0,
                'slot capacity, upload work or fixed two-pass admission changed')
        part.update(bank_bytes=slots * STRIDE, admitted_bytes=expected, expert_work=dict(
            uploads=int(uploads['uploads']), requested_H2D_bytes=int(uploads['requested_H2D_bytes']),
            jobs=int(counter['jobs']), source_H2D_bytes=int(counter['source_H2D_bytes'])))
    return result


def request_work(routed):
    return dict(native_request=routed['native_request'], decode_cpu=routed['decode_cpu'],
                drafter_bytes=routed['drafter_bytes'], passes=[
                    (part['residual_gpu_rows'], part['kv'], part['expert_work']) for part in routed['passes']])


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(
            p['complete'] and p['passed'] and p['ownership_closed'] and p['clean_speed']
            and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER), 'require four independent closed serving processes')
    pairs = []
    for left, right in zip(processes[::2], processes[1::2], strict=True):
        stock, single = (left, right) if left['arm'] == '32' else (right, left)
        matched = list(map(request_work, stock['routes'])) == list(map(request_work, single['routes']))
        samples = [dict(prompt_ratio=b['prompt_ms'] / a['prompt_ms'], ttft_ratio=b['ttft_s'] / a['ttft_s'])
                   for a, b in zip(stock['samples'], single['samples'], strict=True)]
        pairs.append(dict(matched_work=matched, first=samples[0], subsequent=samples[1]))
    matched = all(pair['matched_work'] for pair in pairs)
    ratios = [pair['subsequent']['prompt_ratio'] for pair in pairs]
    return dict(pairs=pairs, reduced_bank_bytes=31 * STRIDE, matched_work=matched,
                subsequent_prompt_time_geomean=geometric_mean(ratios) if matched else None,
                no_subsequent_prefill_loss=matched and all(ratio <= 1 for ratio in ratios), adopted=False)


def experiment(*, preparing):
    loader = basis.core.source.device.load_module
    module = loader('compact_q8_bank_slot_speed', timing.__file__)
    module.ROOT, module.KEY, module.THIS, module.ORDER, module.PLAN = ROOT, KEY, THIS, ORDER, PLAN
    module.SELECTOR, module.RUNS = SELECTOR, RUNS
    module.environment, module.request_route, module.decision, module.baseline = environment, route, decision, baseline

    def wires(assets):
        hashes = timing.wire_hashes(assets)
        require(hashes == reference()['request_hashes'][str(timing.READ)], 'the original counted bodies changed')
        return hashes[:RUNS]

    def command(plan):
        argv = timing.command(plan)
        argv[argv.index('--runs') + 1] = str(RUNS)
        return argv

    module.wire_hashes, module.command = wires, command
    ctx = module.experiment(preparing=preparing)
    ctx.pins = timing.legacy.sweep.adapters.pin_reader(ctx.pins, (timing.THIS, overlay.THIS))
    return ctx


if __name__ == '__main__':
    timing.clock.main(experiment(preparing=sys.argv[1:] == ['prepare']))
