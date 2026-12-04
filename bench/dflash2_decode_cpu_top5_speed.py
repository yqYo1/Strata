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


def decision(processes, *, order=ORDER, workloads=primary.WORKLOADS, match_samples=matched):
    require(tuple(p['arm'] for p in processes) == order and all(p['passed'] and p['complete']
            and p['ownership_closed'] and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(order),
            'require all planned independent terminal processes')
    pairs = {name: [] for name in workloads}
    for a, b in zip(processes[::2], processes[1::2], strict=True):
        stock, top5 = (a, b) if a['arm'] == STOCK else (b, a)
        match_samples(stock['evidence']['samples'], top5['evidence']['samples'])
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
    draft_samples = {arm: {name: [s for p in processes if p['arm'] == arm
                    for s in p['evidence']['samples'] if s.get('workload') == name] for name in pairs}
                     for arm in admission.ORDER}
    if tuple(workloads) == tuple(primary.WORKLOADS):
        draft_classes = {arm: classify({name: dict(requests=samples) for name, samples in groups.items()}, len(order) // 2)
                         for arm, groups in draft_samples.items()}
        draft_evidence = dict(draft_classes=draft_classes)
    else:
        draft_evidence = dict(draft_counts={arm: {name: [[s['drafts_accepted'], s['drafts_offered']] for s in samples]
                                for name, samples in groups.items()} for arm, groups in draft_samples.items()})
    min_wins = len(order) // 4 + 1
    advance = all(s['tg_geomean'] > 1 and s['wins'] >= min_wins and s['median_prompt_time_ratio'] <= 1
                  and s['median_ttft_ratio'] <= 1 for s in screens.values())
    return dict(pairs=pairs, workload_screens=screens, **draft_evidence,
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


def delayed_experiment(workload):
    import dflash2_decode_cpu_top5_delayed as delayed

    require(workload in primary.WORKLOADS, 'select a supported 96K workload')
    key = 'dflash2_decode_cpu_top5_delayed_speed_' + workload.replace('-', '_') + '_v1'
    root = bank.B / key.replace('_', '-')
    ctx = retained.jit_experiment()
    base_env, base_config, base_command, base_pins = ctx.environment, ctx.configuration, ctx.command, ctx.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = root, key, THIS, REPEAT_ORDER
    ctx.protocol = dict(REPEAT_PLAN, workload=workload,
        scope='Four counterbalanced pairs on the same delayed-selector build. Run one fresh 96K workload per process. '
              'Use identical standard warmups and vary only whether top-five starts after 32 emitted tokens.',
        limits='First-long rates, prefill/TTFT preservation and native output work are measured. '
               'Answer quality, cross-workload draft classification, agent sessions and full context qualify separately.')

    def baseline():
        row = retained.closed_jit_baseline()
        native = bank.previous.read(delayed.trial.DELAYED_ROOT / 'record.json')
        delayed.trial.delayed_check(native)
        proof = basis.validation.committed(bank.RESULT, (delayed.KEY,))
        identity = bank.signature(delayed.trial.recovery.builder.compact(native))
        require(delayed.trial.recovery.legacy.retained.closed(native, 'built')
                and delayed.trial.recovery.legacy.retained.closed(proof, 'closed') and proof['host']['passed']
                and proof['plan']['native_build_sha256'] == identity
                and proof['plan']['binary'] == native['binaries']['strata']
                and all(o['passed'] and o['ownership_closed'] and not o['fresh_faults'] for o in proof['outcomes'].values())
                and proof['outcomes']['delayed-long']['route']['first_cut'] >= delayed.FIRST_STOCK_OUTPUTS
                and native['driver'] == row['driver'], 'require the exact closed delayed dispatch admission')
        previous = bank.previous.historic(delayed.trial.SPEED, delayed.trial.SPEED_KEY)
        expected = [{workload: retained.request_identities(process['evidence']['samples'])[workload]}
                    for process in previous['processes']]
        require(all(ids == expected[0] for ids in expected), 'the archived 96K workload must agree')
        return dict(row, binary=native['binaries']['strata'], native_build_sha256=identity,
                    native_source_commit=native['native_source_commit'], delayed_admission_sha256=bank.signature(proof),
                    request_identities=expected[0])

    def match(a, b):
        matched(a, b)
        require(len(a) == len(b) == 5 and all(all(x[k] == y[k] for k in (
            'generated_tokens', 'drafts_offered', 'drafts_accepted', 'output_sha256', 'reasoning_sha256'))
            for x, y in zip(a[:-1], b[:-1], strict=True)), 'warmup output or draft work differs')

    def environment(row, plan):
        env = base_env(row, plan)
        require(admission.FLAG not in env and 'STRATA_TRACE' not in env, 'unexpected inherited selector or observer')
        return dict(env, **{admission.FLAG: 'after-32'}) if plan['arm'] == TOP5 else env

    def route(text, samples, arm):
        row = bank.previous.read(root / 'record.json')
        parsed = retained.jit_routes(text, samples, (workload,), row['expert_ranking'])
        require(not admission.OMITTED.search(text), 'unexpected immediate top-five dispatch')
        markers = list(delayed.DELAY_MARKER.finditer(text))
        if arm == STOCK:
            require(not markers, 'stock emitted a delayed marker')
        else:
            headers = list(re.finditer(primary.footer.HEADER, text, re.M))
            require(len(markers) == 1 and headers[-2].end() <= markers[0].start() < headers[-1].start(),
                    'delayed dispatch must occur in the sustained request alone')
            start, omitted = map(int, markers[0].groups())
            require(delayed.FIRST_STOCK_OUTPUTS <= start < delayed.FIRST_STOCK_OUTPUTS + 4 and omitted > 0,
                    'the delayed cutoff or CPU work is absent')
            parsed[workload].update(start_after_outputs=start, omitted_entries=omitted)
        return parsed

    def read_complete(process_root, workload_id):
        evidence = primary.continuation.read_complete_suite(process_root, workload_id, workloads=(workload,))
        expected = bank.previous.read(root / 'record.json')['request_identities']
        require(retained.request_identities(evidence['samples']) == expected, 'the timed request bodies changed')
        return evidence

    ctx.baseline, ctx.match_samples, ctx.routes = baseline, match, route
    ctx.configuration = lambda row, plan: base_config(row, dict(plan, arm='dflash2'))
    ctx.environment = environment
    ctx.command = lambda plan: [*base_command(plan), '--long-generation-workload', workload]
    ctx.pins = retained.previous.context.pin_reader(base_pins, (THIS, delayed.THIS, delayed.trial.THIS))
    ctx.evidence_reader.read_complete_suite = read_complete
    ctx.evidence_reader.decide = partial(decision, order=REPEAT_ORDER, workloads=(workload,), match_samples=match)
    return ctx


if __name__ == '__main__':
    if sys.argv[1:2] == ['--after-warmup']:
        require(len(sys.argv) >= 4, 'select one documented workload and one comparison stage')
        workload = sys.argv[2]
        del sys.argv[1:3]
        primary.clock.main(delayed_experiment(workload))
    else:
        repeat = sys.argv[1:2] == ['--repeat']
        if repeat:
            del sys.argv[1]
        primary.clock.main(experiment(repeat=repeat))
