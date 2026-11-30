"""Compare the two live-validated DFlash2 profiles at fixed KV residency."""

from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_ranked_capacity_context as physical
import dflash2_decode_ranked_capacity_restore as restore
import dflash2_decode_small_kv_experts as experts

kv, prior, primary = experts.kv, experts.prior, experts.primary
bank, require, validation = restore.bank, restore.require, restore.validation
split = primary.continuation
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_decode_ranked_capacity_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('stock', 'ranked', 'ranked', 'stock', 'stock', 'ranked')
ARMS = ('stock', 'ranked')
HISTORICAL = '9261c4b44'
PROOFS = ((restore, '9eb31f093'), (physical, '96dd6545d'))
PREFILL_MATCH = (*experts.PREFILL_ROUTE, 'bank_h2d_requested_bytes')
REQUEST_FIELDS = ('phase', 'request_sha256', 'prompt_tokens', 'read_tokens', 'reused_tokens')
PLAN = dict(primary.PLAN, order=list(ORDER),
            scope='Six independent clean processes at physical context 262144 and resident KV 12288. '
                  'Use the same global loader and change only the qualified profile and its byte cap.',
            evidence='Compare the frozen 96K code and prose requests with thinking, greedy sampling and a '
                     'visible answer. Require actual mode16, Direct I/O, KV and expert placement. '
                     'Compare PP, TTFT, TG, draft yield and CPU jobs per lookup and per emitted token.',
            decision='In each workload require at least two TG wins and a paired geometric mean above one, '
                     'median paired prompt and TTFT ratios at most one, and fewer CPU jobs per lookup in '
                     'the median pair. Keep the generated counts and draft classes as observed.',
            limits='A passed screen advances only to a comparison with the production KV and expert layout. '
                   'Agent sessions, task quality and a confirmed weak-draft workload remain separate.')


def request_signatures(samples):
    return [{k: sample[k] for k in REQUEST_FIELDS} for sample in samples]


def baseline():
    row = experts.baseline()
    live, full = proofs = [bank.previous.read(module.ROOT / 'record.json') for module, _ in PROOFS]
    for current, (module, revision) in zip(proofs, PROOFS, strict=True):
        require(primary.retained.closed(current, 'closed')
                and restore.basis.compact(current) == validation.committed(bank.RESULT, (module.KEY,))
                == bank.previous.historic(revision, module.KEY)
                and all(current[k] == row[k] for k in
                        ('native_source_commit', 'native_build_sha256', 'runtime_manifest', 'boot', 'driver')),
                'require the original same-build global-loader RESTORE and physical-context proofs')
    require(live['binary'] == row['binary'] and full['outcomes']['full-copy']['final_slot_consumed']
            and full['restore_sha256'] == bank.signature(restore.basis.compact(live)),
            'physical proof must consume the final slot on the live-qualified profile')
    layouts = {}
    for arm in ARMS:
        layout = live['layout'][arm]
        path = restore.ROOT / f'{arm}.bin'
        digest = live['profile_files'][arm]
        outcome = live['outcomes'][arm]
        require(bank.sha(path) == digest and outcome['passed'] and outcome['resident_kv_cells'] == 12288
                and outcome['actual_expert_slots'] == layout['expected_slots'], 'live-qualified profile differs')
        layouts[arm] = dict(layout, path=str(path), sha256=digest)
    require(layouts['ranked']['path'] == full['profile']['path']
            and layouts['ranked']['sha256'] == full['profile']['sha256'], 'ranked physical profile differs')
    historical = bank.previous.historic(HISTORICAL, primary.KEY)
    expected = request_signatures(historical['processes'][0]['evidence']['samples'])
    require(primary.retained.closed(historical, 'closed') and all(
        request_signatures(process['evidence']['samples']) == expected for process in historical['processes'])
        and all(expected[-2][k] == v for k, v in row['expected_request'].items()),
        'paired preflight must use the original split-continuation requests')
    return dict(row, layouts=layouts, expected_requests=expected,
                qualification_sha256=[bank.signature(restore.basis.compact(p)) for p in proofs])


def profile_startup(log, layout):
    slots, path = layout['expected_slots'], layout['path']
    expected = (f'strata generate: profile {path}: 24576 ranked pairs, built for 24576 slots',
                f'strata generate: pre-filled {slots} of {slots} slots from the profile; slot 0 verified',
                'PROFILE, ranked by routing frequency, no eviction.')
    require(all(log.count(line) == 1 for line in expected) and 'R4.2g PER-LAYER:' not in log
            and kv.RESIDENT.findall(log) == ['12288'], 'actual global expert or scalar KV residency differs')


def routes(log, samples, arm):
    row = bank.previous.read(ROOT / 'record.json')
    layout = row['layouts'][arm]
    require(request_signatures(samples) == row['expected_requests'], 'the actual fixed request sequence differs')
    checked = primary.routes(log, samples, 'dflash2', profile_check=lambda text: profile_startup(text, layout))
    grouped, timing = prior.grouped, prior.timing
    require(not any(marker in log for marker in (timing.PREPARE_MARKER, timing.READ_MARKER,
                grouped.phase.START, grouped.phase.TICKET, grouped.PRODUCER, grouped.CONSUMER,
                grouped.geometry.timing.MARKER, *grouped.geometry.OBSERVED_PREFIXES))
            and not re.search(r'^strata serve: KV streaming: .*OVERFLOW', log, re.M), 'unexpected observer or KV overflow')
    one = experts.read_counter
    ready = int(one(log, r'^strata serve: (\d+) MiB of VRAM free with everything loaded$', 'startup VRAM'))
    headers = list(re.finditer(primary.footer.HEADER, log, re.M))
    seen_windows = []
    for i, (header, sample) in enumerate(zip(headers, samples, strict=True)):
        name = sample.get('workload')
        if name is None:
            continue
        before, after = headers[i - 1].end(), headers[i + 1].start() if i + 1 < len(headers) else len(log)
        chunk = primary.speed.CHUNK
        depth = (sample['read_tokens'] - 2) // chunk + 1
        marker = f'{grouped.MARKER}tokens_per_chunk={chunk} window_chunks={depth}'
        require(log[before:header.start()].splitlines().count(marker) == 1, 'expected one Direct I/O window per prompt')
        seen_windows.append(marker)
        tail = log[header.end():after]
        hits, lookups = map(int, one(tail, experts.EXPERT.pattern, name + ' expert counters'))
        hit_pct, kv_lookups, mib = one(tail, kv.admission.KV_STATS.pattern, name + ' KV counters')
        result = checked[name]
        require(0 < hits < lookups and lookups - hits == result['expert_work']['cpu_entries']
                and int(kv_lookups) > 0 and 0 <= float(hit_pct) <= 100 and ready > 0
                and result['gpu_headroom_bytes'] > 0, 'expert counts or memory admission do not reconcile')
        result.update(ple_record_window_chunks=depth, resident_expert_slots=layout['expected_slots'],
                      expert_lookups=lookups, expert_hits=hits, ready_vram_mib=ready,
                      kv_pool=dict(lookups=int(kv_lookups), hit_percent=float(hit_pct), requested_mib=float(mib)))
    require(seen_windows == [line for line in log.splitlines() if line.startswith(grouped.MARKER)],
            'unaccounted Direct I/O prompt work')
    return checked


def read_suite(root, workload_id):
    result = split.read_complete_suite(root, workload_id)
    path, = (root / 'bench').glob('*/results.json')
    long_generation = split.suite.official.d.client.long_generation
    require(bank.previous.read(path)['results']['long_generation']['sampling'] == long_generation.sampling_plan('greedy'),
            'the fixed paired workloads require greedy sampling')
    return result


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER),
            'require six independent completed processes in the committed order')
    outcomes = {}
    classes = {}
    for name in primary.WORKLOADS:
        pairs = []
        for left, right in zip(processes[::2], processes[1::2], strict=True):
            stock, ranked = (left, right) if left['arm'] == 'stock' else (right, left)
            a, b = [next(s for s in p['evidence']['samples'] if s.get('workload') == name) for p in (stock, ranked)]
            ar, br = [p['routes'][name] for p in (stock, ranked)]
            jobs = [r['expert_work']['cpu_unique_misses'] for r in (ar, br)]
            work = [n / r['expert_lookups'] for n, r in zip(jobs, (ar, br), strict=True)]
            tg = [p['evidence']['decode_rates'][name] for p in (stock, ranked)]
            pairs.append(dict(matched_prefill=request_signatures([a]) == request_signatures([b])
                              and all(ar[k] == br[k] for k in PREFILL_MATCH),
                              pp=[s['read_tokens'] * 1000 / s['prompt_ms'] for s in (a, b)],
                              ttft=[a['ttft_s'], b['ttft_s']], ttft_ratio=b['ttft_s'] / a['ttft_s'],
                              prompt_time_ratio=b['prompt_ms'] / a['prompt_ms'], tg=tg, tg_ratio=tg[1] / tg[0],
                              jobs_per_lookup=work, jobs_ratio=work[1] / work[0],
                              jobs_per_output=[n / s['generated_tokens'] for n, s in zip(jobs, (a, b), strict=True)],
                              drafts=[(s['drafts_accepted'], s['drafts_offered']) for s in (a, b)]))
        geo = statistics.geometric_mean(pair['tg_ratio'] for pair in pairs)
        wins = sum(pair['tg_ratio'] > 1 for pair in pairs)
        preserved = all(p['matched_prefill'] for p in pairs) and all(
            statistics.median(p[k] for p in pairs) <= 1 for k in ('prompt_time_ratio', 'ttft_ratio'))
        jobs_lower = statistics.median(p['jobs_ratio'] for p in pairs) < 1
        outcomes[name] = dict(pairs=pairs, tg_wins=wins, tg_geomean_ratio=geo,
                              prefill_preserved=preserved, jobs_lower=jobs_lower,
                              advance=preserved and jobs_lower and wins >= 2 and geo > 1)
    for arm in ARMS:
        cases = {name: dict(requests=[s for p in processes if p['arm'] == arm
                                      for s in p['evidence']['samples'] if s.get('workload') == name])
                 for name in primary.WORKLOADS}
        classes[arm] = split.suite.official.d.client.long_generation.classify_pair(cases, 3)
    return dict(workloads=outcomes, observed_draft_classes=classes,
                advance=all(o['advance'] for o in outcomes.values()), adopted=False)


def experiment():
    ctx, donor = primary.experiment(), kv.experiment()
    original_pins = ctx.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.routes, ctx.protocol = baseline, routes, PLAN
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_suite, decision

    def configuration(row, plan):
        base = donor.configuration(row, plan)
        args = list(base['args'])
        cap, profile = args.index('--expert-cache') + 1, args.index('--expert-profile') + 1
        require(args[cap] == '1256' and args.count('--expert-cache-per-layer') == 1
                and args[args.index('--pcie-frac') + 1] == args[args.index('--adapt-swaps') + 1] == '0',
                'require the frozen small-KV comparison configuration')
        layout = row['layouts'][plan['arm']]
        args[cap], args[profile] = str(layout['expert_cache_argument']), layout['path']
        args.remove('--expert-cache-per-layer')
        return dict(base, args=args)

    def environment(row, plan):
        env = donor.environment(row, dict(plan, arm='smaller'))
        require(env.get('STRATA_SYCL_CACHE_LOAN_AUDIT', '0') == '0', 'clean loan path required')
        return env

    def pins(revision):
        values = original_pins(revision) | donor.pins(revision)
        for name in (THIS, experts.THIS, restore.THIS, physical.THIS):
            require((bank.P / name).read_bytes() == validation.git('show', revision + ':' + name),
                    'commit the exact ranked capacity input: ' + name)
            values[name] = bank.sha(bank.P / name)
        return values

    ctx.configuration, ctx.environment, ctx.pins = configuration, environment, pins
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
