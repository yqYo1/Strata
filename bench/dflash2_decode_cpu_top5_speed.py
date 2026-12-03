"""Screen sustained decode after the DFlash2 CPU top-five task check."""

from functools import partial
from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_cpu_top5_admission as admission
import dflash2_decode_cpu_top5_quality as quality
import dflash2_prefill_dual_aot_continuation as retained


bank, basis, primary, require = retained.bank, retained.basis, retained.primary, retained.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_cpu_top5_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
QUALITY_KEY = 'dflash2_cpu-top5-reconciliation_model_v1'
STOCK, TOP5 = admission.ORDER
ORDER = (STOCK, TOP5, TOP5, STOCK, STOCK, TOP5)
REPEAT_KEY = 'dflash2_decode_cpu_top5_speed_v2'
REPEAT_ROOT = bank.B / REPEAT_KEY.replace('_', '-')
REPEAT_QUALITY_KEY = 'dflash2_cpu-tail-mass-reconciliation_model_v1'
REPEAT_ORDER = (*ORDER, TOP5, STOCK)
PLAN = dict(primary.PLAN, order=list(ORDER),
    scope='Use three counterbalanced pairs on the same admitted binary. Keep the two original thinking-enabled '
          '96K request bodies, four standard warmups, JIT prefill, drift controls and resident placement fixed. '
          'Change only the CPU tail selector at native exec.',
    evidence='Check the actual long prefill work and CPU tail markers. Keep output and draft counts, CPU jobs '
             'and rows per output, paired prompt duration, TTFT and sustained decode. Different generation '
             'work is assessed as workload throughput. Record observed draft classes and 70 tok/s separately.',
    decision='With prefill work matched, require at least two faster pairs and geometric mean TG ratio > 1 '
             'for each workload. Require both median prefill-time and TTFT ratios <= 1 per workload to '
             'advance. Agent sessions, weak-draft classification and physical-context checks qualify separately.')
REPEAT_PLAN = dict(PLAN, order=list(REPEAT_ORDER),
    scope='Four counterbalanced pairs on the coherent weighted-tail executable after its closed three-arm task screen. '
          'Use stock and fixed five. Preserve the original 96K bodies, standard warmups, JIT prefill, placement '
          'and independent process clocks. Keep the original failed cohort and its decision in Git.',
    decision='Require matched prefill dispatch and exact input on both workloads. Require at least three TG wins '
             'and TG geometric mean ratio > 1 per workload. Keep both median PP-time and TTFT ratios <= 1. '
             'Record outcomes and spread for all pairs. Agent sessions, weak-draft classification and '
             'physical-context checks qualify separately.')


def baseline(repeat=False):
    base = quality.baseline(weighted=repeat)
    key = REPEAT_QUALITY_KEY if repeat else QUALITY_KEY
    proof_field = 'cpu_tail_mass_admission_sha256' if repeat else 'cpu_top5_admission_sha256'
    verdict = basis.validation.committed(bank.RESULT, (key,))
    require(verdict['stage'] == 'closed' and verdict['complete'] and verdict['passed']
            and verdict['ownership_closed'] and not verdict['active']
            and verdict['decision'] == quality.decision(verdict['processes'], weighted=repeat)
            and verdict['decision']['advance_to_repeated_speed']
            and all(verdict[k] == base[k] for k in ('binary', 'native_source_commit', 'native_build_sha256',
                                                     proof_field)),
            'pass the exact candidate and stock held-out task comparison')
    return dict(base, cpu_top5_quality_sha256=bank.signature(verdict))


def matched(a, b):
    keys = ('phase', 'request_sha256', 'prompt_tokens', 'read_tokens', 'reused_tokens')
    require(len(a) == len(b) and all(x[k] == y[k] for x, y in zip(a, b, strict=True) for k in keys),
            'compared warm-up or measured prompt work differs')


def routes(text, samples, arm, *, root=ROOT):
    expected = bank.previous.read(root / 'record.json')['expert_ranking']
    results = retained.jit_routes(text, samples, primary.WORKLOADS, expected)
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    reported = admission.OMITTED.findall(text)
    if arm == STOCK:
        require(not reported, 'stock emitted CPU tail markers')
    else:
        require(len(reported) == len(samples), 'one omission marker per native request is required')
    for i, sample in enumerate(samples):
        if 'workload' not in sample:
            continue
        start = headers[i - 1].end() if i else 0
        frame = text[start:headers[i].start()]
        entries = admission.OMITTED.findall(frame)
        require(not entries if arm == STOCK else len(entries) == 1 and int(entries[0]) > 0,
                'actual CPU top-five selection differs on the sustained workload')
        results[sample['workload']]['omitted_entries'] = int(entries[0]) if entries else 0
    return results


def decision(processes, *, order=ORDER):
    require(tuple(p['arm'] for p in processes) == order and all(p['passed'] and p['complete']
            and p['ownership_closed'] and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(order),
            'require all planned independent terminal processes')
    pairs = {name: [] for name in primary.WORKLOADS}
    for a, b in zip(processes[::2], processes[1::2], strict=True):
        stock, top5 = (a, b) if a['arm'] == STOCK else (b, a)
        matched(stock['evidence']['samples'], top5['evidence']['samples'])
        for name in pairs:
            x, y = (next(s for s in p['evidence']['samples'] if s.get('workload') == name) for p in (stock, top5))
            old, new = (p['routes'][name] for p in (stock, top5))
            require(all(old[k] == new[k] for k in retained.previous.PREFILL_WORK), 'paired prefill dispatch differs')
            rates = [p['evidence']['decode_rates'][name] for p in (stock, top5)]
            pairs[name].append(dict(tg=rates, tg_ratio=rates[1] / rates[0],
                prompt_time_ratio=y['prompt_ms'] / x['prompt_ms'], ttft_ratio=y['ttft_s'] / x['ttft_s'],
                outputs=[x['generated_tokens'], y['generated_tokens']],
                drafts=[[s['drafts_accepted'], s['drafts_offered']] for s in (x, y)],
                cpu_jobs_per_output=[r['expert_work']['cpu_unique_misses'] / s['generated_tokens']
                                     for r, s in ((old, x), (new, y))],
                cpu_entries_per_output=[r['expert_work']['cpu_entries'] / s['generated_tokens']
                                        for r, s in ((old, x), (new, y))]))
    screens = {}
    for name, work in pairs.items():
        rates = [p['tg_ratio'] for p in work]
        screens[name] = dict(tg_geomean=statistics.geometric_mean(rates), wins=sum(rate > 1 for rate in rates),
            median_prompt_time_ratio=statistics.median(p['prompt_time_ratio'] for p in work),
            median_ttft_ratio=statistics.median(p['ttft_ratio'] for p in work),
            candidate_sustained_70=all(p['tg'][1] >= 70 for p in work))
    classify = primary.continuation.suite.official.d.client.long_generation.classify_pair
    draft_classes = {arm: classify({name: dict(requests=[s for p in processes if p['arm'] == arm
                    for s in p['evidence']['samples'] if s.get('workload') == name]) for name in pairs}, len(order) // 2)
                     for arm in admission.ORDER}
    min_wins = len(order) // 4 + 1
    advance = all(s['tg_geomean'] > 1 and s['wins'] >= min_wins and s['median_prompt_time_ratio'] <= 1
                  and s['median_ttft_ratio'] <= 1 for s in screens.values())
    return dict(pairs=pairs, workload_screens=screens, draft_classes=draft_classes,
                eligible_for_qualification=advance, adopted=False)


def experiment(repeat=False):
    ctx = retained.jit_experiment()
    base_env, base_config, base_pins, base_current = ctx.environment, ctx.configuration, ctx.pins, ctx.current
    root, key, order, protocol = ((REPEAT_ROOT, REPEAT_KEY, REPEAT_ORDER, REPEAT_PLAN) if repeat
                                  else (ROOT, KEY, ORDER, PLAN))
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER, ctx.protocol = root, key, THIS, order, protocol
    ctx.baseline, ctx.match_samples, ctx.routes = partial(baseline, repeat=repeat), matched, partial(routes, root=root)

    def environment(row, plan):
        env = base_env(row, plan)
        require(admission.FLAG not in env and 'STRATA_TRACE' not in env, 'unexpected selector or observer')
        return dict(env, **{admission.FLAG: '1'}) if plan['arm'] == TOP5 else env

    def current(row):
        launch = [{k: v.replace(p['root'], '<case>') for k, v in environment(row, p).items()
                   if k != admission.FLAG} for p in row['plans']]
        require(all(item == launch[0] for item in launch), 'another native setting differs between arms')
        return base_current(row)

    def read_complete(process_root, workload_id):
        evidence = primary.continuation.read_complete_suite(process_root, workload_id)
        reference = bank.previous.read(root / 'record.json')['request_identities']
        require(retained.request_identities(evidence['samples']) == reference, 'the original 96K body changed')
        return evidence

    ctx.configuration = lambda row, plan: base_config(row, dict(plan, arm='dflash2'))
    ctx.environment, ctx.current = environment, current
    controllers = (THIS, quality.THIS, admission.THIS, admission.trial.THIS, admission.build.THIS, quality.model.THIS)
    if repeat:
        controllers += (admission.mass_trial.THIS,)
    ctx.pins = retained.previous.context.pin_reader(base_pins, controllers)
    ctx.evidence_reader.read_complete_suite = read_complete
    ctx.evidence_reader.decide = partial(decision, order=order)
    return ctx


if __name__ == '__main__':
    repeat = sys.argv[1:2] == ['--repeat']
    if repeat:
        del sys.argv[1]
    primary.clock.main(experiment(repeat=repeat))
