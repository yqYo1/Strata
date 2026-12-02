"""Time the decode-only KV resolver on the repaired prefill JIT image."""

from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_kv_admission as kv
import dflash2_decode_width_clocks as widths

bank, primary, require, validation = kv.bank, kv.primary, kv.require, kv.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_kv_repaired_speed_v2'
ADMISSION = 'dflash2_decode_kv_repaired_admission_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('scalar', 'cooperative', 'cooperative', 'scalar', 'scalar', 'cooperative')
PLAN = dict(primary.PLAN, order=list(ORDER),
    scope='Three counterbalanced pairs on the repaired JIT width image. Use the closed 96K code and prose '
          'requests, four ordinary warmups and stock per-layer placement. Change only the decode KV selector.',
    coverage='Reconcile the four warmups and both actual long-prefill routes with the request footers. '
             'Check scalar prompt captures in the warmup prelude and decode widths one, two and four '
             'within each long request. Keep per-step tracing and clocks off.',
    acceptance='Require identical code generation work in every pair. Retain prose output and draft variation, '
               'and require answer-eligible sustained output for both workloads. Each needs at least two TG wins '
               'and a geometric mean rate gain, with median paired prompt time and TTFT ratios at most one. '
               'Record the observed draft classes and every sample. Advancement permits additional qualification.',
    limits='Compare the first and second long requests separately in their fixed order. Capture summaries confirm '
           'graph construction. This run does not measure per-width execution time or physical bus traffic. '
           'Physical-context, RESTORE and agent checks remain separate.')


def baseline():
    base = widths.baseline()
    proof = validation.committed(bank.RESULT, (ADMISSION,))
    require(proof['stage'] == 'closed' and proof['passed'] and proof['complete']
            and proof['ownership_closed'] and not proof['active']
            and proof['binary'] == base['binary'] and proof['build_sha256'] == base['native_build_sha256']
            and all(proof[k] == base[k] for k in ('native_source_commit', 'boot', 'driver', 'runtime_manifest'))
            and tuple(proof['outcomes']) == kv.ORDER
            and all(o['passed'] and o['ownership_closed'] and o['native_exit_code'] == 0
                    and not o['fresh_faults'] for o in proof['outcomes'].values()),
            'require both admitted KV paths on the exact current executable and runtime')
    scalar, cooperative = proof['outcomes'].values()
    require(scalar['request'] == cooperative['request'], 'the admitted short generation work differs')
    return dict(base, cooperative_kv_admission_sha256=bank.signature(proof))


def environment(row, plan):
    env = primary.curve.environment(row, plan)
    require(kv.FLAG not in env and env.get('STRATA_SYCL_KV_COPY_GROUPS') == '0'
            and not any(k in env for k in (*widths.clocks.adaptive.OBSERVERS, 'STRATA_TRACE', 'STRATA_DRAFT_TIMING')),
            'keep the pinned KV copy geometry and clean timing environment')
    return dict(env, **{kv.FLAG: str(int(plan['arm'] == 'cooperative'))})


def routes(text, samples, arm):
    report = widths.routes(text, samples, 'clean-before')
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    require(len(headers) == len(samples) == 4 + len(primary.WORKLOADS)
            and all('workload' not in s for s in samples[:4]), 'require the four original warmups')

    def captures(frame):
        # One QSA layer per four layers on the fixed 48-layer verifier.
        finalized = [dict(phase=phase, width=int(width), reference_calls=12)
                     for phase, width in kv.FINALIZED_CAPTURE.findall(frame)]
        return kv.kv_routes(frame, cooperative=arm == 'cooperative', captures=finalized)

    warmup = captures(text[:headers[3].end()])
    require(any(row['phase'] == 'prompt' for row in warmup), 'require scalar prompt capture in the warmups')
    timed = {}
    for i in range(4, len(samples)):
        finalized = captures(text[headers[i - 1].end():headers[i].start()])
        require(all(row['phase'] == 'decode' for row in finalized)
                and {1, 2, 4} <= {row['width'] for row in finalized},
                'the long request must capture the scalar fallback and both decode KV widths')
        timed[samples[i]['workload']] = finalized
    require(tuple(timed) == primary.WORKLOADS and kv.PREFIX not in text[headers[-1].end():],
            'unexpected resolver capture scope')
    return dict(report, kv_captures=dict(warmup=warmup, **timed))


def decision(processes):
    result = kv.ranked.decision(processes, ORDER)
    code, _ = primary.WORKLOADS
    match = []
    for left, right in zip(processes[::2], processes[1::2], strict=True):
        a, b = (next(s for s in p['evidence']['samples'] if s.get('workload') == code) for p in (left, right))
        match.append(all(a[key] == b[key] for key in widths.clocks.WORK)
                     and left['routes'][code]['expert_work'] == right['routes'][code]['expert_work'])
    ratios = {name: dict(
        tg_geometric_mean=statistics.geometric_mean(p['tg_ratio'] for p in pairs),
        prompt_median=statistics.median(p['prompt_time_ratio'] for p in pairs),
        ttft_median=statistics.median(p['ttft_ratio'] for p in pairs)) for name, pairs in result['pairs'].items()}
    ttft_kept = all(v['ttft_median'] <= 1 for v in ratios.values())
    classify = primary.continuation.suite.official.d.client.long_generation.classify_pair
    classes = {}
    for arm in kv.ORDER:
        cases = {name: dict(requests=[s for p in processes if p['arm'] == arm
                                     for s in p['evidence']['samples'] if s.get('workload') == name])
                 for name in primary.WORKLOADS}
        classes[arm] = classify(cases, len(ORDER) // 2)
    return dict(result, ratios=ratios, matched_code_pairs=match, ttft_preserved=ttft_kept, draft_classes=classes,
                eligible_for_qualification=result['eligible_for_qualification'] and ttft_kept and all(match))


def experiment():
    ctx = primary.experiment()
    verify = ctx.current
    inherited_pins = widths.experiment().pins
    prior_reader = ctx.evidence_reader.read_complete_suite
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.environment, ctx.routes, ctx.protocol = baseline, environment, routes, PLAN
    ctx.evidence_reader.decide = decision

    def pins(revision):
        sources = inherited_pins(revision)
        for name in (THIS, kv.THIS):
            path = bank.P / name
            require(path.read_bytes() == validation.git('show', revision + ':' + name),
                    'commit the exact KV comparison input: ' + name)
            sources[name] = bank.sha(path)
        return sources

    def current(row):
        checked = verify(row)
        environments = []
        for plan in row['plans']:
            env = environment(row, plan)
            env.pop(kv.FLAG)
            environments.append({k: v.replace(plan['root'], '<process>') for k, v in env.items()})
        require(all(other == environments[0] for other in environments), 'only the decode KV selector may change')
        return checked

    def read_complete_suite(root, workload_id):
        return widths.check_reference_workloads(prior_reader(root, workload_id), ROOT)

    ctx.pins, ctx.current = pins, current
    ctx.evidence_reader.read_complete_suite = read_complete_suite
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
