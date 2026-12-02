"""Compare sustained DFlash2 generation after selecting the GDN commit at startup."""

from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_gdn_model_clocks as clocks


bank, prior, primary, require = clocks.bank, clocks.prior, clocks.primary, clocks.require
admission, build, validation = clocks.admission, clocks.build, clocks.validation
KEY = 'dflash2_decode_gdn_model_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
WORKLOADS = primary.WORKLOADS
ORDER = ('reference', 'state-only', 'state-only', 'reference', 'reference', 'state-only')
PLAN = dict(order=list(ORDER), input_case=primary.continuation.INPUT_CASE, workloads=list(WORKLOADS),
            scope='Three counterbalanced pairs of independently started processes. Hold the JIT prefill '
                  'image, placements, synchronous commit, four warmups and both frozen 96K thinking bodies fixed. '
                  'Switch only the production GDN commit graph for decode.',
            evidence='Require both original fresh input bodies, visible answers and at least 1024 output '
                     'tokens per workload and arm. Keep individual PP, TTFT, TG and observed draft rates. '
                     'Comparable work includes output and reasoning fingerprints, draft counts and expert work.',
            decision='Require matched work on both workloads, at least two TG wins in each workload, and '
                     'a TG geometric mean ratio above one. Require median candidate/reference prefill and '
                     'client TTFT time ratios at most one. Keep each workload and each metric separately.',
            stop='Stop on source, runtime, route, ownership, output eligibility or driver fault. '
                 'Keep measured differences without speed exclusion. Agent and physical context '
                 'qualification and any remaining weak-draft coverage are separate.')


def routes(text, samples, arm):
    require(not any(marker in text for marker in ('strata decode sample: ', clocks.envelope.PREFIX,
                clocks.envelope.GDN_PREFIX)), 'observer output in a clean speed process')
    profile = bank.previous.read(ROOT / 'record.json')['expert_profile']['path']
    return clocks.model_routes(text, samples, WORKLOADS, state_only=arm == 'state-only', expert_profile=profile)


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER)
            and all(p['passed'] and p['complete'] and p['ownership_closed']
                    and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes),
            'require the six independent closed code and prose processes')
    pairs = {name: [] for name in WORKLOADS}
    for first, second in zip(processes[::2], processes[1::2], strict=True):
        old, new = (first, second) if first['arm'] == 'reference' else (second, first)
        for name in WORKLOADS:
            left, right = [next(s for s in p['evidence']['samples'] if s.get('workload') == name)
                           for p in (old, new)]
            old_route, new_route = (p['routes'][name] for p in (old, new))
            same_prefill = all(left[k] == right[k] for k in ('request_sha256', 'read_tokens', 'reused_tokens'))
            same_prefill &= all(old_route[k] == new_route[k] for k in prior.previous.PREFILL_WORK)
            same_decode = all(left[k] == right[k] for k in clocks.WORK)
            same_decode &= old_route['expert_work'] == new_route['expert_work']
            pairs[name].append(dict(
                matched_prefill=same_prefill, matched_decode=same_decode,
                prompt_time_ratio=right['prompt_ms'] / left['prompt_ms'],
                ttft_ratio=right['ttft_s'] / left['ttft_s'],
                tg_ratio=new['evidence']['decode_rates'][name] / old['evidence']['decode_rates'][name]))

    results = {}
    for name, samples in pairs.items():
        tg = [p['tg_ratio'] for p in samples]
        geomean, wins = statistics.geometric_mean(tg), sum(value > 1 for value in tg)
        same_pf = all(p['matched_prefill'] for p in samples)
        same_tg = all(p['matched_decode'] for p in samples)
        pp, ttft = (statistics.median(p[key] for p in samples) for key in ('prompt_time_ratio', 'ttft_ratio'))
        results[name] = dict(pairs=samples, decode_rate_geomean=geomean, decode_wins=wins,
                             matched_work=same_pf and same_tg, prompt_time_median_ratio=pp,
                             client_ttft_median_ratio=ttft, prefill_preserved=same_pf and pp <= 1,
                             ttft_preserved=same_pf and ttft <= 1,
                             repeatable_decode_gain=same_pf and same_tg and wins >= 2 and geomean > 1)

    classes = {}
    classify = primary.continuation.suite.official.d.client.long_generation.classify_pair
    for arm in ('reference', 'state-only'):
        workload_samples = {name: dict(requests=[s for p in processes if p['arm'] == arm
                                                for s in p['evidence']['samples'] if s.get('workload') == name])
                            for name in WORKLOADS}
        classes[arm] = classify(workload_samples, 3)
    return dict(workloads=results, observed_draft_classes=classes,
                eligible_for_qualification=all(v['repeatable_decode_gain'] and v['prefill_preserved']
                                               and v['ttft_preserved'] for v in results.values()),
                sustained_70_all_candidate=all(p['evidence']['decode_rates'][w] >= 70
                                               for p in processes if p['arm'] == 'state-only' for w in WORKLOADS),
                adopted=False)


def experiment():
    ctx = primary.experiment()
    base_pins, base_env, base_current = ctx.pins, ctx.environment, ctx.current
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.protocol, ctx.routes = lambda: clocks.baseline(WORKLOADS), PLAN, routes

    def environment(row, plan):
        env = base_env(row, plan)
        require(plan['arm'] in ORDER
                and not any(k in env for k in (*clocks.SELECTORS, prior.timing.PAIRED_ENV_SELECTOR)),
                'require a clean native launch without inherited commit or image observers')
        clocks.require_capture_policy(env)
        env.update({prior.timing.PAIRED_ENV_SELECTOR: '0',
                    admission.SELECTOR: str(int(plan['arm'] == 'state-only'))})
        return env

    def current(row):
        envs = [{k: v.replace(p['root'], '<process>') for k, v in environment(row, p).items()
                 if k != admission.SELECTOR} for p in row['plans']]
        require(len(envs) == len(ORDER) and all(env == envs[0] for env in envs), 'another launch setting differs')
        return base_current(row)

    def pins(revision):
        values = base_pins(revision)
        for name in (THIS, clocks.THIS, admission.THIS, build.THIS, prior.THIS, 'bench/sycl/decode_segment_envelopes.py',
                     'bench/sycl/decode_segment_clocks.py'):
            path = bank.P / name
            require(path.read_bytes() == validation.git('show', revision + ':' + name),
                    'commit the exact clean comparison input: ' + name)
            values[name] = bank.sha(path)
        return values

    def read_complete(root, workload_id):
        evidence = primary.continuation.read_complete_suite(root, workload_id)
        frozen = bank.previous.read(ROOT / 'record.json')['request_identities']
        require(prior.request_identities(evidence['samples']) == frozen, 'the timed requests differ from their controls')
        return evidence

    ctx.environment, ctx.current, ctx.pins = environment, current, pins
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_complete, decision
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
