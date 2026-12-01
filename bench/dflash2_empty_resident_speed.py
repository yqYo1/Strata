"""Measure whether empty resident graph bypasses shorten sustained DFlash2 decode."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_empty_resident_admission as admission
import dflash2_resident_gate_grid_continuation as grid


bank, require, primary = admission.bank, admission.require, grid.primary
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_empty_resident_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('clean-0', 'clean-1', 'audit-1', 'audit-0', 'clean-1', 'clean-0', 'audit-0', 'audit-1')
SETTINGS = {name: (name[-1], name.startswith('audit-')) for name in ORDER}
GRAPH_LAYERS = 15
OBSERVER_LIMIT = 1.05
PLAN = dict(grid.PLAN, order=list(ORDER), observer_time_ratio_limit=OBSERVER_LIMIT,
    scope='Two counterbalanced clean pairs and two audited pairs on the same verified executable. '
          'Use the same 96,204-input regular-code request and thinking-on generation in every process.',
    clocks='Record actual capture time, reported free VRAM, prefill, client TTFT and decode separately. '
           'Check audit-on/off decode time within the stated factor for each selector in each block.',
    selection='Require matched work, positive bypass outside warmup in each audited candidate, and a '
              'strictly faster decode in both clean pairs. Retain all samples and observer outcomes. '
              'Weak draft, agent, context, RESTORE and adoption are separate gates.',
    stop='Stop on changed inputs, incorrect native dispatch or output eligibility, '
         'runtime, ownership or new Xe fault. Preserve the original outcome.')


def baseline():
    reference = primary.retained.baseline()
    native, identity = admission.native_build()
    binary = native['binaries']['strata']
    short = admission.validation.committed(bank.RESULT, (admission.KEY,))
    require(primary.retained.closed(short, 'closed') and short['binary'] == binary
            and short['native_build_sha256'] == identity and short['native_source_commit'] == admission.build.SOURCE
            and short['boot'] == reference['boot'] and short['driver'] == reference['driver']
            and tuple(short['outcomes']) == admission.ORDER
            and all(row['passed'] and row['native_exit_code'] == 0 and row['ownership_closed']
                    and not row['fresh_faults'] for row in short['outcomes'].values())
            and short['outcomes']['1']['route']['bypassed'] > 0,
            'complete the same-build short admission and dispatch checks first')
    reference['fallback_physical_context_sha256'] = reference.pop('physical_context_sha256')
    return dict(reference, binary=binary, native_source_commit=admission.build.SOURCE,
                native_build_sha256=identity, short_admission_sha256=bank.signature(short))


def routes(log, samples, arm):
    selector, audited = SETTINGS[arm]
    measured = primary.routes(log, samples, 'dflash2', workloads=(grid.WORKLOAD,))
    dispatch = admission.capture_routes(log, selector, audited=audited)
    if audited:
        # A completed warmup window emits at least one token, with at most one
        # terminal window that can stop without output. T4 can bypass at most
        # once per eligible layer in each window. Charge all warmups that limit.
        warm_windows = sum(s['generated_tokens'] + 1 for s in samples if s.get('workload') != grid.WORKLOAD)
        lower = max(0, dispatch['bypassed'] - GRAPH_LAYERS * warm_windows)
        require(selector == '0' or lower > 0, 'audit did not prove bypass during the sustained request')
        dispatch['sustained_bypasses_lower_bound'] = lower
    return dict(measured, dispatch=dispatch)


def decision(processes):
    require(tuple(row['arm'] for row in processes) == ORDER
            and len({(row['native_identity']['pid'], row['native_identity']['start_ticks'])
                     for row in processes}) == len(ORDER)
            and all(row['passed'] and row['complete'] and row['ownership_closed']
                    and row['native_exit_code'] == 0 and not row['fresh_faults'] for row in processes),
            'require eight independent completed processes')
    samples = [next(s for s in row['evidence']['samples'] if s.get('workload') == grid.WORKLOAD)
               for row in processes]
    work = [row['routes'][grid.WORKLOAD] for row in processes]
    match = all(all(s[k] == samples[0][k] for k in grid.WORK)
                and all(w[k] == work[0][k] for k in (*grid.PREFILL_WORK, 'expert_work'))
                for s, w in zip(samples, work, strict=True))
    ratios = []
    for offset in (0, 4):
        block = dict(zip(ORDER[offset:offset + 4], samples[offset:offset + 4], strict=True))
        ratios.append(dict(
            clean_decode_time=block['clean-1']['decode_ms'] / block['clean-0']['decode_ms'],
            clean_prefill_time=block['clean-1']['prompt_ms'] / block['clean-0']['prompt_ms'],
            clean_ttft=block['clean-1']['ttft_s'] / block['clean-0']['ttft_s'],
            audit_time={s: block['audit-' + s]['decode_ms'] / block['clean-' + s]['decode_ms']
                        for s in ('0', '1')}))
    observer_ok = all(1 / OBSERVER_LIMIT <= ratio <= OBSERVER_LIMIT
                      for block in ratios for ratio in block['audit_time'].values())
    return dict(matched_work=match, paired_ratios=ratios, observer_within_limit=observer_ok,
                repeated_decode_gain=match and observer_ok and all(p['clean_decode_time'] < 1 for p in ratios),
                adopted=False)


def experiment():
    ctx = primary.experiment()
    previous_current, previous_environment, previous_pins = ctx.current, ctx.environment, ctx.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.protocol, ctx.routes = baseline, PLAN, routes
    ctx.command = lambda plan: [*grid.continuation.command(plan), '--long-generation-workload', grid.WORKLOAD]
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = grid.read_subset, decision

    def environment(row, plan):
        env = previous_environment(row, plan)
        require(admission.FLAG not in env and admission.AUDIT not in env, 'unexpected inherited selector or audit')
        selector, audited = SETTINGS[plan['arm']]
        return dict(env, **{admission.FLAG: selector, admission.AUDIT: str(int(audited))})

    def pins(revision):
        values = previous_pins(revision)
        for name in (THIS, admission.THIS, admission.build.HERE, grid.THIS, grid.admission.THIS,
                     grid.admission.build.HERE, grid.admission.build.component.HERE):
            path = bank.P / name
            require(path.read_bytes() == admission.validation.git('show', revision + ':' + name),
                    'commit exact comparison input: ' + name)
            values[name] = bank.sha(path)
        return values

    def current(row):
        normalized = [{k: v.replace(p['root'], '<process>') for k, v in environment(row, p).items()
                       if k not in (admission.FLAG, admission.AUDIT)} for p in row['plans']]
        require(len(normalized) == len(ORDER) and all(env == normalized[0] for env in normalized),
                'another launch setting changes between arms')
        return previous_current(row)

    ctx.environment, ctx.pins, ctx.current = environment, pins, current
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
