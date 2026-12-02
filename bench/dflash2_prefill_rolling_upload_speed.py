"""Time the rolling expert upload against demand upload on one SYCL build."""

from pathlib import Path
import re
from statistics import geometric_mean
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_owned_kv_stage_speed as reference
import dflash2_prefill_rolling_upload_context as context


bank, basis, require, sweep = reference.bank, reference.basis, reference.require, reference.sweep
KEY = 'dflash2_prefill_rolling_upload_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('demand', 'rolling', 'rolling', 'demand', 'demand', 'rolling')
SELECTOR = context.SELECTOR
VARIED = (SELECTOR,)
RUNS = 2
TIMING_KEY = 'dflash2_prefill_two_pass_aot_speed_v1'
TIMING_COMMIT = '6e4d713a05fa3c352a76378cff7820abcb372481'
PLAN = dict(reference.PLAN, order=list(ORDER), requests_per_process=RUNS,
    scope='Three counterbalanced process pairs on the same fully rebuilt SYCL engine. After four ordinary '
          'warmups, use two identical 253,919-token bodies across arms. Only the rolling upload selector varies.',
    gates='Require the same-build ordinary, physical fill, RESTORE and STOP checks. Verify demand counts, '
          'rolling receipts per pass, borrowed attention, KV work, expert work and the DFlash2 handoff.',
    statistic='Require a warmed prefill time gain in all three pairs to advance to sustained decode and '
              'agent checks. Record all first-use and warm PP and client TTFT ratios. Record 1000 tok/s '
              'separately at each request position. This comparison does not establish hardware saturation.',
    stop='Stop on the first source, input, dispatch, work, placement, validation, fault or ownership failure.')


def baseline(legacy):
    row = reference.baseline(legacy)
    ctx = context.experiment()
    native, _, identity = ctx.runtime()
    state = basis.validation.committed(bank.RESULT, (context.KEY,))
    require(ctx.compact(bank.previous.read(ctx.ROOT / 'record.json')) == state
            and context.reference.physical.overlay.reference.closed(state, 'closed')
            and state['build_sha256'] == identity and state['binary'] == native['binaries']['strata']
            and state['native_source_commit'] == native['native_source_commit']
            and tuple(state['outcomes']) == context.reference.ORDER
            and all(case['passed'] and case['ownership_closed'] and not case['fresh_faults']
                    for case in state['outcomes'].values()), 'complete all same-build server context gates first')
    timing = basis.validation.committed(bank.RESULT, (TIMING_KEY,))
    require(timing == bank.previous.historic(TIMING_COMMIT, TIMING_KEY) and legacy.closed(timing)
            and timing['request_hashes'] == {str(legacy.READ): list(legacy.WIRES[:RUNS])}
            and len(timing['frozen_prefill_work']) == RUNS
            and all(timing[k] == row[k] for k in ('boot', 'driver', 'runtime_manifest', 'native_validation_probe',
                                                  'binary', 'native_build_sha256', 'native_source_commit')),
            'retain the exact repaired-JIT work and timing comparison')
    return dict(row, binary=state['binary'], native_source_commit=native['native_source_commit'],
                native_build_sha256=identity, rolling_context_sha256=bank.signature(state),
                work_reference_sha256=bank.signature(timing), request_hashes=timing['request_hashes'],
                frozen_warmup=timing['frozen_warmup'], frozen_prefill_work=timing['frozen_prefill_work'])


def environment(legacy, row, plan):
    env = reference.environment(legacy, row, dict(plan, arm='borrow'))
    require(SELECTOR not in env and plan['arm'] in ORDER, 'unexpected rolling selector or arm')
    return dict(env, **{SELECTOR: str(int(plan['arm'] == 'rolling'))})


def request_route(legacy, text, plan):
    work = reference.request_route(legacy, text, dict(plan, arm='borrow'))
    _, *frames = re.split(r'(?m)(?=^strata MoE split admission:)', text)
    copies = []
    for frame, part in zip(frames, work['passes'], strict=True):
        receipts = [context.MARKER.fullmatch(line) for line in frame.splitlines() if line.startswith(context.PREFIX)]
        require(len(receipts) == int(plan['arm'] == 'rolling') and all(receipts),
                'the dispatched upload arm differs from the selected arm')
        count = int(receipts[0][1]) if receipts else 0
        require(count <= part['expert_uploads'], 'rolling copies exceed the total upload count')
        copies.append(count)
    return dict(work, rolling_copy_counts=copies)


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER)
            and all(p['complete'] and p['passed'] and p['clean_speed'] and p['ownership_closed']
                    and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes),
            'require six independent, closed clean processes')
    pairs = []
    for first, second in zip(processes[::2], processes[1::2], strict=True):
        stock, rolling = (first, second) if first['arm'] == 'demand' else (second, first)
        pair = {}
        for label, left, right in zip(('first', 'warm'), stock['samples'], rolling['samples'], strict=True):
            pair[label] = dict(prompt_ratio=right['prompt_ms'] / left['prompt_ms'],
                               prompt_saved_s=(left['prompt_ms'] - right['prompt_ms']) / 1000,
                               ttft_ratio=right['ttft_s'] / left['ttft_s'])
        pairs.append(pair)
    warm = [p['warm']['prompt_ratio'] for p in pairs]
    target = {arm: [[s['actual_read_tokens'] * 1000 / s['prompt_ms'] >= 1000 for s in p['samples']]
                    for p in processes if p['arm'] == arm] for arm in dict.fromkeys(ORDER)}
    return dict(pairs=pairs, warm_prompt_time_geomean=geometric_mean(warm),
                prefill_screen_passed=all(ratio < 1 for ratio in warm), rates_at_least_1000=target, adopted=False)


def experiment():
    ctx = reference.experiment(sys.modules[__name__])
    original_command = ctx.command

    def command(plan):
        argv = original_command(plan)
        argv[argv.index('--runs') + 1] = str(RUNS)
        return argv

    def before_timing(outcome, row, plan):
        reference.before_timing(outcome, row, plan)
        log = (Path(plan['root']) / 'engine.stderr').read_text()
        require(outcome['warmup_history'] == row['frozen_warmup'] and context.PREFIX not in log,
                'the four short warmups left the ordinary route')

    def after_execution(outcome, row, plan):
        require(outcome['clean_speed'] and outcome['request_bodies_checked_before_submit'] == RUNS
                and outcome['request_routes_checked_before_continue'] == RUNS, 'all timed requests must be checked')
        for route, sample, expected in zip(outcome['routes'], outcome['samples'], row['frozen_prefill_work'], strict=True):
            work = {k: v for k, v in route.items() if k != 'rolling_copy_counts'}
            work['passes'] = [{k: v for k, v in part.items() if k != 'available_bytes'} for part in route['passes']]
            require(work == expected and route['native_request'][3:] ==
                    [sample['generated_tokens'], sample['drafts_accepted'], sample['drafts_offered']],
                    'timed prefill or decode handoff work differs')
        outcome['arm'] = plan['arm']

    ctx.command, ctx.before_timing, ctx.after_execution = command, before_timing, after_execution
    ctx.pins = sweep.sweep.adapters.pin_reader(ctx.pins, (context.THIS, context.build.THIS))
    return ctx


if __name__ == '__main__':
    reference.control.clock.main(experiment())
