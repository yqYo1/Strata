"""Compare copied and borrowed Attention input after the four regular warmups."""

import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_mode16_input_speed as original
import dflash2_prefill_owned_kv_stage_admission as admission
import dflash2_prefill_owned_kv_stage_context as physical


bank, basis, require = original.bank, original.basis, original.require
control, sweep = original.control, original.sweep
warmup = admission.warmup
KEY = 'dflash2_prefill_owned_kv_stage_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PLAN = dict(original.PLAN, warmup='standard',
            scope='Independent copy/borrow and borrow/copy pairs on the repaired B570 image. '
                  'Use the four ordinary warmups, then the same three 253,919-token timed bodies. '
                  'Vary only the Attention input materialization policy.',
            gates='Require ordinary warmup admission and same-build full context, RESTORE and STOP '
                  'before timing. Check exact warmup bodies and work before the first timed request, '
                  'then each timed body, actual two-pass geometry and non-input work.')


def baseline(legacy):
    proof = admission.baseline()
    state = basis.validation.committed(bank.RESULT, (physical.KEY,))
    normal = basis.validation.committed(bank.RESULT, (admission.KEY,))
    prior = basis.validation.committed(bank.RESULT, (original.KEY,))
    closed = original.physical.overlay.reference.closed
    require(closed(state, 'closed') and state['binary'] == proof['binary']
            and state['build_sha256'] == proof['native_build_sha256']
            and tuple(state['outcomes']) == physical.ORDER
            and all(v['passed'] and not v['fresh_faults'] for v in state['outcomes'].values())
            and state['outcomes']['stop']['cancelled']['retry_from_zero']
            and state['outcomes']['parked']['requests']['restore-full']['snapshot']['result'] == 'PASS',
            'close the four repaired context cases first')
    require(closed(normal, 'closed') and normal['binary'] == proof['binary']
            and normal['native_build_sha256'] == proof['native_build_sha256']
            and normal['decision']['model_admission_observed'],
            'require actual near-capacity admission after the regular warmups')
    require(closed(prior, 'closed') and prior['decision']['prefill_screen_passed']
            and prior['request_hashes'] == {str(legacy.READ): list(legacy.WIRES)},
            'keep the original exact prefill bodies and copy comparison')
    return dict(proof, request_hashes=prior['request_hashes'],
                context_result_sha256=bank.signature(state),
                standard_admission_sha256=bank.signature(normal),
                earlier_input_timing_sha256=bank.signature(prior))


def environment(legacy, row, plan):
    env = control.environment(legacy, row, dict(plan, arm='two-direct'))
    require(env[original.kv.SELECTOR] == '1' and plan['arm'] in original.ORDER,
            'keep the aligned KV policy and exact input arms')
    return dict(env, **{original.SELECTOR: str(int(plan['arm'] == 'borrow'))})


def request_route(legacy, text, plan):
    result = control.route(legacy, text, dict(plan, arm='two-direct'))
    return dict(result, attention_input=original.context.input_windows(
        text, original.SPANS, borrow=plan['arm'] == 'borrow', trace_layers=False))


def before_timing(outcome, row, plan):
    root = Path(plan['root'])
    events = [e for e in warmup.journal(root) if e['kind'] in ('start', 'result')]
    pending = events.pop()
    require(pending['kind'] == 'start' and pending['phase'] == 'prefill-only'
            and pending['run'] == 0, 'first exact request must wait at its dispatch gate')
    history = warmup.shared.gen.warmup_reconciliation(events, (), chat_only=False)
    native = (root / 'engine.stderr').read_text()
    footers = re.findall(control.clock.footer.HEADER, native, re.M)
    keys = ('prompt_tokens', 'reused_tokens', 'read_tokens', 'generated_tokens',
            'drafts_accepted', 'drafts_offered')
    counts = []
    for event, footer in zip(events[1::2], footers, strict=True):
        sample = event['sample']
        expected = tuple(sample[k] for k in keys)
        require(expected == tuple(map(int, footer)) and expected[0] == expected[2]
                and expected[1] == 0 and expected[3] == events[len(counts) * 2]['max_tokens'],
                'warmup native and client work differ')
        counts.append(list(expected))
    history['native_counts'] = counts
    if row['processes']:
        require(history == row['processes'][0]['warmup_history'], 'the regular warmup changes between arms')
    outcome['warmup_history'] = history


def decision(processes):
    require(all(p['warmup_history'] == processes[0]['warmup_history'] for p in processes),
            'arm closure requires matching warmup histories')
    result = original.decision(processes)
    for pair, (a, b) in zip(result['pairs'], ((0, 1), (3, 2)), strict=True):
        reference, candidate = processes[a]['samples'][0], processes[b]['samples'][0]
        pair.update(first_prefill=candidate['prompt_ms'] / reference['prompt_ms'],
                    first_ttft=candidate['ttft_s'] / reference['ttft_s'])
    return dict(result, warmup_history=processes[0]['warmup_history'])


def experiment(variant=None):
    variant = variant or sys.modules[__name__]
    module = basis.core.source.device.load_module('repaired_mode16_attention_timing', control.__file__)
    module.ROOT, module.KEY, module.THIS = variant.ROOT, variant.KEY, variant.THIS
    module.ORDER = getattr(variant, 'ORDER', original.ORDER)
    module.PLAN, module.VARIED = variant.PLAN, getattr(variant, 'VARIED', (original.SELECTOR,))
    module.baseline, module.decision = variant.baseline, variant.decision
    module.environment, module.route = variant.environment, variant.request_route
    ctx = module.experiment()
    ctx.command = lambda plan: [*sweep.command(plan), '--standard-warmup']
    ctx.before_timing = before_timing
    ctx.pins = sweep.sweep.adapters.pin_reader(ctx.pins, (
        control.THIS, original.THIS, original.context.THIS, original.kv.THIS, warmup.THIS,
        admission.THIS, physical.THIS, admission.repaired.THIS, admission.repaired.build.THIS, THIS))
    return ctx


if __name__ == '__main__':
    control.clock.main(experiment())
