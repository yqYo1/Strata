"""Measure one extra resident expert per layer on the qualified small-KV image."""

from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_small_kv_speed as kv

bank, prior, primary, require = kv.bank, kv.prior, kv.primary, kv.require
read_counter = kv.physical.physical.upload.capacity.one
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_decode_small_kv_experts_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('base', 'extra', 'extra', 'base', 'base', 'extra')
SLOTS = {'base': 1256, 'extra': 1304}
WORKLOAD = prior.WORKLOAD
EXPERT = re.compile(r'^strata serve: decode expert cache hit rate: \d+\.\d+% \((\d+) hits / (\d+) lookups\)$', re.M)
PREFILL_ROUTE = ('residual_gpu_rows', 'direct_pieces', 'kv', 'placement_preserved', 'ple_record_window_chunks')
PLAN = dict(prior.PLAN, order=list(ORDER),
            scope='Keep 12288-cell scalar KV and the stock ranked profile on the same DFlash2 executable. '
                  'Add one expert per layer, from 1256 to 1304 slots. Use the same six-run code workload.',
            route='Check actual slot counts, profile fill, startup KV residency and mode-16 VRAM admission. '
                  'Record the bank uploads and both prefill warmup and timed request scopes.',
            decision='Require positive VRAM admission, matched prefill route and strong measured draft acceptance. '
                     'Require median paired PP-time and TTFT ratios <= 1, TG wins in at least two pairs, '
                     'TG geometric-mean ratio > 1, and less CPU expert work per lookup in the median pair.',
            limits='One code workload, first long request after the original short warmups. '
                   'An expert placement change can change output and draft counts; require the client and native '
                   'work to agree within each process. Broader quality, RESTORE, full context and the comparison '
                   'against the original larger-KV reference are separate gates.')


def baseline():
    model = kv.baseline()
    completed = kv.validation.committed(bank.RESULT, (kv.KEY,))
    require(prior.timing.wait.retained.closed(completed, 'closed')
            and completed['decision'] == kv.decision(completed['processes'])
            and all(completed[k] == model[k] for k in
                    ('binary', 'native_source_commit', 'native_build_sha256', 'restore_sha256', 'expected_request'))
            and all(p['routes'][WORKLOAD]['gpu_headroom_bytes'] > 98_227_200
                    for p in completed['processes'] if p['arm'] == 'smaller'),
            'require the isolated KV timing and enough observed 96K workspace margin to test the extra slots')
    return dict(model, kv_comparison_sha256=bank.signature(completed))


def profile_startup(log, desired):
    file = bank.P / 'data/expert-profile.bin'
    expected = (f'strata generate: profile {file}: 24576 ranked pairs, built for 24576 slots',
                f'strata generate: pre-filled {desired} of {desired} slots from the profile; slot 0 verified',
                f'R4.2g PER-LAYER: each layer owns {desired // 48} slots (0..{desired // 48 - 1}).')
    require(all(log.count(line) == 1 for line in expected)
            and len(re.findall(rf'^strata generate: expert cache {desired} slots, \d+\.\d+ GiB of VRAM; policy is$', log, re.M)) == 1
            and kv.RESIDENT.findall(log) == ['12288'], 'effective expert and KV allocation or residency differs')


def routes(log, samples, arm):
    desired = SLOTS[arm]
    checked = primary.routes(log, samples, 'dflash2', profile_check=lambda text: profile_startup(text, desired),
                             workloads=(WORKLOAD,))
    require(not any(marker in log for marker in (prior.timing.PREPARE_MARKER, prior.timing.READ_MARKER,
                prior.grouped.phase.START, prior.grouped.phase.TICKET, prior.grouped.PRODUCER, prior.grouped.CONSUMER,
                prior.grouped.geometry.timing.MARKER, *prior.grouped.geometry.OBSERVED_PREFIXES)),
            'unexpected prefix cache or observer')
    row = bank.previous.read(ROOT / 'record.json')
    timed = samples[-1]
    require(timed['workload'] == WORKLOAD and all(timed[k] == v for k, v in row['expected_request'].items()),
            'unexpected timed request')
    headers = list(re.finditer(primary.footer.HEADER, log, re.M))
    prefix = prior.grouped.MARKER
    window = (timed['read_tokens'] - 2) // primary.speed.CHUNK + 1
    require([line for line in log.splitlines() if line.startswith(prefix)] ==
            [f'{prefix}tokens_per_chunk={primary.speed.CHUNK} window_chunks={window}']
            and prefix in log[headers[-2].end():headers[-1].start()],
            'actual long request must exercise the original Direct I/O reader')
    tail = log[headers[-1].end():]
    hits, lookups = map(int, read_counter(tail, EXPERT.pattern, 'timed expert counters'))
    hit_pct, kv_lookups, mib = read_counter(tail, kv.admission.KV_STATS.pattern, 'timed KV counters')
    ready_mib = int(read_counter(log, r'^strata serve: (\d+) MiB of VRAM free with everything loaded$', 'ready VRAM'))
    work = checked[WORKLOAD]['expert_work']
    require(0 < hits < lookups and lookups - hits == work['cpu_entries'] and int(kv_lookups) > 0
            and 0 <= float(hit_pct) <= 100 and ready_mib > 0 and 'OVERFLOW' not in tail
            and checked[WORKLOAD]['gpu_headroom_bytes'] > 0,
            'deployment work must reconcile between expert counters')
    checked[WORKLOAD].update(ple_record_window_chunks=window, resident_expert_slots=desired,
                             expert_lookups=lookups, expert_hits=hits, ready_vram_mib=ready_mib,
                             kv_pool=dict(lookups=int(kv_lookups), hit_percent=float(hit_pct), requested_mib=float(mib)))
    return checked


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER),
            'require six independent completed processes in the committed order')
    pairs = []
    for left, right in zip(processes[::2], processes[1::2], strict=True):
        a, b = (left, right) if left['arm'] == 'base' else (right, left)
        x, y = (p['evidence']['samples'][-1] for p in (a, b))
        ar, br = (p['routes'][WORKLOAD] for p in (a, b))
        rate = [p['evidence']['decode_rates'][WORKLOAD] for p in (a, b)]
        jobs_per_lookup = [r['expert_work']['cpu_unique_misses'] / r['expert_lookups'] for r in (ar, br)]
        pairs.append(dict(tg=rate, tg_ratio=rate[1] / rate[0], pp_time_ratio=y['prompt_ms'] / x['prompt_ms'],
                          ttft_ratio=y['ttft_s'] / x['ttft_s'], jobs_per_lookup=jobs_per_lookup,
                          jobs_ratio=jobs_per_lookup[1] / jobs_per_lookup[0],
                          strong=all(s['drafts_offered'] and s['drafts_accepted'] / s['drafts_offered'] >= .60
                                     for s in (x, y)),
                          matched_prefill=all(x[k] == y[k] for k in ('request_sha256', 'read_tokens', 'reused_tokens'))
                          and all(ar[k] == br[k] for k in PREFILL_ROUTE)))
    tg_ratio = statistics.geometric_mean(p['tg_ratio'] for p in pairs)
    pref = all(statistics.median(p[k] for p in pairs) <= 1 for k in ('pp_time_ratio', 'ttft_ratio'))
    wins = sum(p['tg_ratio'] > 1 for p in pairs)
    return dict(pairs=pairs, tg_geomean_ratio=tg_ratio, tg_wins=wins, prefill_preserved=pref,
                capacity_advance=all(p['strong'] and p['matched_prefill'] for p in pairs)
                and wins >= 2 and tg_ratio > 1 and pref
                and statistics.median(p['jobs_ratio'] for p in pairs) < 1, adopted=False)


def experiment():
    donor = kv.experiment()
    ctx = primary.experiment()
    verify = ctx.current
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.command, ctx.routes, ctx.protocol = baseline, prior.command, routes, PLAN
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = prior.read_suite, decision

    def configuration(row, plan):
        base = donor.configuration(row, plan)
        args = list(base['args'])
        index = args.index('--expert-cache') + 1
        require(args[index] == '1256' and args.count('--expert-cache-per-layer') == 1
                and args[args.index('--pcie-frac') + 1] == args[args.index('--adapt-swaps') + 1] == '0',
                'require the measured expert layout and no misses offloaded over PCIe')
        args[index] = str(SLOTS[plan['arm']])
        return dict(base, args=args)

    def environment(row, plan):
        return donor.environment(row, dict(plan, arm='smaller'))

    def pins(revision):
        values = donor.pins(revision)
        require((bank.P / THIS).read_bytes() == kv.validation.git('show', revision + ':' + THIS),
                'commit the exact expert capacity controller')
        return dict(values, **{THIS: bank.sha(bank.P / THIS)})

    def current(row):
        result = verify(row)
        original = kv.reference()
        frozen = original['plans'][0]
        original_env = donor.environment(original, dict(frozen, arm='smaller'))
        for plan in row['plans']:
            expected = [x.replace(frozen['root'], plan['root']) for x in frozen['command']]
            expected[expected.index('--port') + 1] = str(plan['port'])
            require(expected == plan['command'], 'original code workload command differs')
            expected_env = {name: value.replace(frozen['root'], plan['root']) for name, value in original_env.items()}
            require(environment(row, plan) == expected_env,
                    'expert slots must be the only experiment setting')
        return result

    ctx.configuration, ctx.environment, ctx.pins, ctx.current = configuration, environment, pins, current
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
