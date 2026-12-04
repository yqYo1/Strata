"""Bound decode residency and verified-prefix work on a pinned DFlash2 route."""

from collections import Counter
import fcntl
from fractions import Fraction
import json
from math import ceil
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_layer_quota_replay as quota

replay = quota.replay
require = replay.require
THIS = str(Path(__file__).resolve().relative_to(replay.ROOT))
SCOPE_WINDOWS = 256
EXTRA_CAPS = (0, 256 << 20, 512 << 20, 768 << 20)
METRICS = ('cpu_jobs', 'logical_job_blob_bytes')


def count_scopes(trace, widths):
    half = len(widths) // 2
    train = [Counter() for _ in range(replay.LAYERS)]
    holdout = [[Counter() for _ in range(replay.LAYERS)]
               for _ in range((len(widths) - half + SCOPE_WINDOWS - 1) // SCOPE_WINDOWS)]
    for i, frame in enumerate(replay.window_counts(trace, widths)):
        scope = train if i < half else holdout[(i - half) // SCOPE_WINDOWS]
        for counts, jobs in zip(scope, frame, strict=True):
            counts.update(jobs.items())
    return train, holdout


def merge_counts(scopes):
    result = [Counter() for _ in range(replay.LAYERS)]
    for scope in scopes:
        for total, counts in zip(result, scope, strict=True):
            total.update(counts)
    return result


def minimum_remaining_cost(items, total, budgets):
    ordered = sorted(items, key=lambda item: Fraction(item[1], item[0]), reverse=True)
    bounds = []
    for room in budgets:
        require(room >= 0, 'the fixed costs exceed the relaxed budget')
        saved = Fraction(0)
        for size, value in ordered:
            if not room:
                break
            taken = min(room, size)
            saved += Fraction(taken * value, size)
            room -= taken
        bounds.append(ceil(total - saved))
    return bounds


def minimum_remaining(holdout, sizes, protected, caps, use_bytes):
    """Relax equal-size slots to a byte budget with fractions of experts allowed."""
    fixed = set(protected)
    remaining = Counter()
    for layer, counts in enumerate(holdout):
        for (expert, _), jobs in counts.items():
            if (layer, expert) not in fixed:
                remaining[layer, expert] += jobs
    costs = [(sizes[layer], jobs * sizes[layer] if use_bytes else jobs)
             for (layer, _), jobs in remaining.items()]
    protected_bytes = sum(sizes[layer] for layer, _ in protected)
    return minimum_remaining_cost(costs, sum(value for _, value in costs),
                                  [cap - protected_bytes for cap in caps])


def study():
    revision, trace, windows, membership, formats, observed = replay.inputs()
    for name in (THIS, quota.THIS, 'tools/make_profile.py'):
        require((replay.ROOT / name).read_bytes() == replay.git('show', revision + ':' + name),
                'commit exact static capacity replay inputs: ' + name)
    order, stock, sizes, slot_sizes = quota.stock_geometry(replay.ROOT / quota.PROFILE, membership, formats)
    train, epochs = count_scopes(trace, [width for _, width in windows])
    held = merge_counts(epochs)
    original = replay.score(merge_counts((train, held)), membership, formats)
    require(all(value == (observed[key][:4] if key == 'jobs_NT' else observed[key])
                for key, value in original.items()), 'capacity replay does not conserve observed stock work')

    def fixed_geometry(counts):
        ranked = quota.ranked_slots(stock, order, counts, lambda pair: sizes[pair[0]])
        require(ranked[:quota.PROTECTED] == stock[:quota.PROTECTED]
                and [sizes[layer] for layer, _ in ranked] == slot_sizes, 'actual cache geometry changed')
        return quota.masks(ranked)

    stock_held = replay.score(held, membership, formats)
    learned = replay.score(held, fixed_geometry(train), formats)
    ideal_static = replay.score(held, fixed_geometry(held), formats)
    ideal_scopes = [replay.score(scope, fixed_geometry(scope), formats) for scope in epochs]
    ideal_periodic = {key: sum(score[key] for score in ideal_scopes) for key in METRICS}
    caps = [quota.EXPECTED_BYTES + extra for extra in EXTRA_CAPS]
    byte_relaxed = dict(zip(METRICS, (minimum_remaining(held, sizes, stock[:quota.PROTECTED], caps, use_bytes)
                        for use_bytes in (False, True)), strict=True))
    require(all(byte_relaxed[key][0] <= ideal_static[key] <= learned[key] and
                ideal_periodic[key] <= ideal_static[key] <= stock_held[key] and
                all(a >= b for a, b in zip(byte_relaxed[key], byte_relaxed[key][1:]))
                for key in METRICS), 'inconsistent fixed-geometry and byte-only bounds')

    held_windows = len(windows) - len(windows) // 2
    return dict(source_commit=revision, capture_commit=replay.CAPTURE, routing_sha256=observed['routing_sha256'],
                training_windows=len(windows) - held_windows, holdout_windows=held_windows,
                oracle_window_period=SCOPE_WINDOWS, oracle_periods=len(epochs),
                fixed_bytes=quota.EXPECTED_BYTES, protected_slots=quota.PROTECTED, effective_slots=len(stock),
                heldout={label: {key: values[key] for key in METRICS} for label, values in (
                    ('stock', stock_held), ('training_rank', learned), ('oracle_static', ideal_static),
                    ('oracle_periodic', ideal_periodic))},
                byte_relaxed_static=[dict(cap_bytes=cap, **{key: values[i] for key, values in byte_relaxed.items()})
                                     for i, cap in enumerate(caps)],
                scope='One unchanged prose route. Oracle profiles know the evaluation routes in advance. '
                      'The periodic bound can change any unprotected slot every period at zero cost. '
                      'The byte-only static bound allows fractional experts and relaxes slot sizes/count. '
                      'These bounds concern CPU job counts and logical weight visits on this capture. '
                      'GPU service, transfers, actual DRAM use and decode rate are unmeasured.')


def accepted_prefix_study():
    revision, trace, windows, membership, formats, observed = replay.inputs()
    require((replay.ROOT / THIS).read_bytes() == replay.git('show', revision + ':' + THIS),
            'commit the exact accepted-prefix replay reader')
    capture = json.loads(replay.git('show', replay.CAPTURE + ':' + replay.EVIDENCE))[replay.KEY]
    process, = capture['processes']
    sample = process['evidence']['samples'][-1]
    widths = [width for _, width in windows]
    # The next verifier position advances by the target token and its accepted drafts.
    # Keep the last window intact because EOS can hide some committed positions.
    prefix = [next_pos - pos for (pos, _), (next_pos, _) in zip(windows, windows[1:])]
    emitted = sample['generated_tokens'] - sum(prefix)
    accepted = sample['drafts_accepted'] - sum(width - 1 for width in prefix)
    require(0 <= accepted < widths[-1] and 0 <= emitted <= accepted + 1,
            'verifier position advances do not reconcile with generation and acceptance')
    prefix.append(widths[-1])
    verified_rows, prefix_rows = sum(widths), sum(prefix)

    full = [Counter() for _ in formats]
    kept = [Counter() for _ in formats]
    frames = replay.window_routes(trace, widths)
    for take, frame in zip(prefix, frames, strict=True):
        for original, truncated, rows in zip(full, kept, frame, strict=True):
            jobs = Counter(expert for row in rows for expert in row)
            selected = jobs if take == len(rows) else Counter(expert for row in rows[:take] for expert in row)
            original.update(jobs.items())
            truncated.update(selected.items())

    baseline, oracle = (replay.score(counts, membership, formats) for counts in (full, kept))
    require(all(value == (observed[key][:4] if key == 'jobs_NT' else observed[key])
                for key, value in baseline.items()), 'prefix replay does not conserve original CPU work')
    metrics = (*METRICS, 'cpu_entries')
    removed = {key: baseline[key] - oracle[key] for key in metrics}
    require(0 <= removed['cpu_jobs'] <= removed['cpu_entries'] <= 10 * len(formats) * (verified_rows - prefix_rows)
            and removed['logical_job_blob_bytes'] >= 0, 'removed work violates captured route geometry')
    return dict(source_commit=revision, capture_commit=replay.CAPTURE, trace_sha256=observed['routing_sha256'],
                read_tokens=sample['read_tokens'], generated_tokens=sample['generated_tokens'],
                drafts_accepted=sample['drafts_accepted'], drafts_offered=sample['drafts_offered'],
                windows=len(windows), trimmed_windows=sum(a < b for a, b in zip(prefix, widths, strict=True)),
                verified_rows=verified_rows, prefix_rows=prefix_rows,
                stock={key: baseline[key] for key in metrics}, removed=removed,
                scope='Keep the observed advancing prefix and final window at each original position. '
                      'All retained routes and residency stay fixed. This hindsight count covers CPU '
                      'work only. Predictor cost, changed routes and attainable speed need separate evidence.')


def independent_service_study():
    import dflash2_decode_service_rank_capture as capture

    rank, bank = capture.rank, capture.bank
    ctx = capture.experiment()
    stored = bank.previous.read(capture.ROOT / 'record.json')
    evidence = rank.validation.committed(bank.RESULT, (capture.KEY,))
    require(capture.capture.primary.retained.closed(stored, 'closed')
            and bank.signature(ctx.compact(stored)) == bank.signature(evidence)
            and ctx.pins(stored['source_commit']) == stored['sources'],
            'require the original closed independent route capture and controllers')
    revision = replay.git('rev-parse', 'HEAD').decode().strip()
    require((replay.ROOT / THIS).read_bytes() == replay.git('show', revision + ':' + THIS),
            'commit the exact service bound calculation')

    (stock_masks, _, formats, digest, _), _, leaf = capture.selected()
    require(digest == evidence['frozen_rank_sha256'], 'capture used another rank')
    order, stock, sizes, slot_bytes = quota.stock_geometry(replay.ROOT / quota.PROFILE, stock_masks, formats)
    fixed = set(stock[:quota.PROTECTED])
    caps = [sum(slot_bytes) + extra for extra in EXTRA_CAPS]
    physical_cores, target_tok_s = 6, 70
    cases = {}
    for process in stored['processes']:
        arm = process['arm']
        samples = process['evidence']['samples']
        root = capture.ROOT / str(process['index'])
        log = root / 'engine.stderr'
        require(log.stat().st_size <= stored['budgets']['file_cap'], 'routing log exceeds the original budget')
        text = log.read_text()
        original = capture.routes(text, samples, arm)
        require(bank.signature(original) == bank.signature(process['routes']),
                'independent route no longer matches its original receipt')
        headers = list(re.finditer(capture.capture.primary.footer.HEADER, text, re.M))
        frame = text[headers[-2].end():headers[-1].start()]
        widths = [int(width) for width in re.findall(r'(?m)^strata trace: window \d+ (\d+)$', frame)]
        trace = (root / capture.capture.TRACE).read_bytes()
        require(replay.sha(trace) == original['routing_sha256'], 'route trace changed before computing the bound')
        counts = merge_counts(replay.count_routes(trace, widths))
        estimated = [{(expert, width): jobs * leaf[gu, down, width]
                      for (expert, width), jobs in layer.items()}
                     for layer, (gu, down, _) in zip(counts, formats, strict=True)]
        ideal = quota.ranked_slots(stock, order, estimated, lambda pair: pair[0])
        ideal_masks = quota.masks(ideal)
        ideal_cost = rank.score(counts, ideal_masks, formats, leaf)['leaf_cpu_ns']
        stock_cost = original['placement_work']['stock']['leaf_cpu_ns']
        prices = list(rank.mode_counts(counts, formats, leaf))
        swaps = []
        for layer, (current, chosen) in enumerate(zip(stock_masks, ideal_masks, strict=True)):
            removed = sorted(prices[layer][e] for e in range(replay.EXPERTS)
                             if current >> e & 1 and not chosen >> e & 1)
            added = sorted((prices[layer][e] for e in range(replay.EXPERTS)
                            if chosen >> e & 1 and not current >> e & 1), reverse=True)
            swaps.extend((sizes[layer], add - remove) for add, remove in zip(added, removed, strict=True))
        require(all(gain >= 0 for _, gain in swaps) and sum(gain for _, gain in swaps) == stock_cost - ideal_cost
                and set(ideal[:quota.PROTECTED]) == fixed, 'ideal same-layer swaps do not conserve service cost')
        limited, = minimum_remaining_cost(swaps, stock_cost, [rank.BASELINE_BYTES])
        global_bounds = minimum_remaining(estimated, sizes, stock[:quota.PROTECTED], caps, False)
        selected = original['placement_work']['service_ranked']['leaf_cpu_ns']
        require(global_bounds[0] <= ideal_cost <= limited <= min(selected, stock_cost)
                and all(a >= b for a, b in zip(global_bounds, global_bounds[1:])), 'inconsistent service bounds')
        outputs = samples[-1]['generated_tokens']
        cases[arm] = dict(generated_tokens=outputs, routing_sha256=original['routing_sha256'],
                          leaf_cpu_ns_at_target=physical_cores * 10**9 * outputs // target_tok_s,
                          measured_route_costs=original['placement_work'], ideal_same_layer_cpu_ns=ideal_cost,
                          copy_budget_cpu_ns_lower_bound=limited, global_cpu_ns_lower_bounds=global_bounds)

    return dict(source_commit=revision, capture_source_commit=stored['source_commit'], budgets_bytes=caps,
                fixed_slots=quota.PROTECTED, one_way_copy_budget_bytes=rank.BASELINE_BYTES,
                physical_cores=physical_cores, target_tok_s=target_tok_s, cases=cases,
                scope='Hindsight fixed-route CPU leaf cost with measured stock prices. Independent per-workload '
                      'oracles may select different maps and are never used to train a placement. The copy bound '
                      'permits a fractional same-layer replacement. The global bounds also relax layer quotas '
                      'and omit copy costs. No actual memory admission, latency, or device speed is measured.')


if __name__ == '__main__':
    studies = {(): study, ('--accepted-prefix',): accepted_prefix_study,
               ('--independent-service',): independent_service_study}
    request = tuple(sys.argv[1:])
    require(sys.executable == quota.PYTHON and request in studies, 'use the pinned Python and a supported study')
    with (quota.STATE / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = studies[request]()
        print(json.dumps(result, indent=2))
