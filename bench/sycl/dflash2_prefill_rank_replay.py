"""Score prompt-selected expert placement against the following stock decode."""

from bisect import bisect_left, bisect_right
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import re
import struct
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dflash2_decode_adapt_cost_replay as adaptive
import dflash2_decode_layer_quota_replay as quota


replay, require = quota.replay, quota.require
PREFIX = 'strata MoE rank census: '
FIELDS = {'version', 'layer', 'first_row', 'rows', 'end', 'tail_rows', 'counts', 'tail_counts'}
WINDOW = re.compile(r'^strata trace: window (\d+) (\d+)$')
CAPTURE_PHASE = re.compile(r'^strata verify: phase=(prompt|decode) tokens=(\d+) '
                           r'q6_reference_calls=\d+ q6_columns_calls=\d+$', re.M)
CAPTURE_MEMORY = re.compile(r'^strata verify: capture (\d+) tokens \d+\.\d+ ms, '
                            r'free VRAM (\d+\.\d) MiB$', re.M)
CAPACITY, RECENT, OPENING = 262144, 8192, 128
SWITCH_AFTER = 32
OUTPUT_PREFIXES = (OPENING, 512, 1024)
SCORES = ('cpu_jobs', 'logical_job_blob_bytes')
DECODE_TARGET = 70


def prompt_counts(lines, end):
    """Require continuous, independent coverage for every layer of a fresh prompt."""
    require(type(end) is int and 0 < end <= CAPACITY, 'invalid observed prefill extent')
    next_row = [0] * replay.LAYERS
    hist = {name: [[0] * replay.EXPERTS for _ in next_row] for name in ('whole', 'recent')}
    boundary = max(0, end - RECENT)
    for line in lines:
        item = json.loads(line)
        require(type(item) is dict and item.keys() == FIELDS
                and all(type(item[k]) is int for k in FIELDS - {'counts', 'tail_counts'}),
                'invalid prefill rank record')
        layer, first, rows = (item[k] for k in ('layer', 'first_row', 'rows'))
        require(item['version'] == 1 and item['end'] == end and 0 <= layer < len(next_row)
                and first == next_row[layer] and 0 < rows <= end - first,
                'stale, missing or overlapping prefill rank extent')
        recent_rows = max(0, first + rows - max(first, boundary))
        require(item['tail_rows'] == recent_rows, 'wrong 8192-row subrange')
        counts, tail = item['counts'], item['tail_counts']
        require(all(type(xs) is list and len(xs) == replay.EXPERTS for xs in (counts, tail))
                and all(type(a) is int and type(b) is int and 0 <= b <= min(a, recent_rows)
                        and 0 <= a - b <= rows - recent_rows for a, b in zip(counts, tail, strict=True))
                and sum(counts) == 10 * rows and sum(tail) == 10 * recent_rows,
                'rank counters do not conserve the full and recent route work')
        for name, values in (('whole', counts), ('recent', tail)):
            for expert, value in enumerate(values):
                hist[name][layer][expert] += value
        next_row[layer] += rows
    require(all(row == end for row in next_row), 'incomplete 48-layer prefill rank')
    return hist


def placements(hist, stock, formats, profile):
    """Freeze both rankings using prompt rows before opening any decode trace."""
    order, slots, _, _ = quota.stock_geometry(profile, stock, formats)
    layers = [[] for _ in stock]
    for layer, expert in order:
        layers[layer].append(expert)
    result = {}
    for name, counts in hist.items():
        visits = [{(expert, 1): n for expert, n in enumerate(layer) if n} for layer in counts]
        changed, swaps, moved = adaptive.choose('routed_rows', visits, layers, stock, formats, {})
        chosen = []
        for mask, edits in zip(stock, changed, strict=True):
            require(all((mask >> e & 1) == (direction == -1) for e, direction in edits.items()),
                    'rank swap disagrees with stock membership')
            chosen.append(mask ^ sum(1 << e for e in edits))
        require(all(old.bit_count() == new.bit_count() for old, new in zip(stock, chosen, strict=True))
                and all(chosen[l] >> e & 1 for l, e in slots[:quota.PROTECTED])
                and sum((old & ~new).bit_count() for old, new in zip(stock, chosen, strict=True)) == swaps
                and sum((old & ~new).bit_count() * fmt[2]
                        for old, new, fmt in zip(stock, chosen, formats, strict=True)) == moved,
                'placement changed the protected prefix, slot geometry or copy accounting')
        pack = struct.Struct(f'<{replay.EXPERTS}I')
        result[name] = (chosen, dict(swaps=swaps, replacement_payload_bytes=moved,
                                     rank_sha256=replay.sha(b''.join(pack.pack(*layer) for layer in counts)),
                                     membership_sha256=replay.sha(b''.join(
                                         mask.to_bytes(replay.EXPERTS // 8, 'little') for mask in chosen))))
    return result


def fixed_blend(stock, formats, profile, reference):
    order, slots, sizes, widths = quota.stock_geometry(profile, stock, formats)
    path = Path(reference['path'])
    require(replay.sha(path.read_bytes()) == reference['sha256'], 'the frozen comparison profile changed')
    ranking = quota.read_profile(path)
    selected = ranking[:len(slots)]
    masks = quota.masks(selected)
    require(selected[:quota.PROTECTED] == slots[:quota.PROTECTED]
            and [sizes[layer] for layer, _ in selected] == widths
            and [mask.bit_count() for mask in masks] == [mask.bit_count() for mask in stock]
            and quota.rank_sha256(ranking) == reference['ranking_sha256']
            and quota.global_profile(selected, order, sizes) == (ranking, reference['requested_expert_cache']),
            'the frozen blend changed the protected prefix, per-layer quota, or packed slot geometry')
    moved = [(old & ~new).bit_count() for old, new in zip(stock, masks, strict=True)]
    return masks, dict(swaps=sum(moved), replacement_payload_bytes=sum(n * size for n, size in zip(moved, sizes, strict=True)),
                       rank_sha256=reference['ranking_sha256'], membership_sha256=replay.sha(b''.join(
                           mask.to_bytes(replay.EXPERTS // 8, 'little') for mask in masks)))


def combined_counts(segments):
    counts = [Counter() for _ in range(replay.LAYERS)]
    for segment in segments:
        for total, layer in zip(counts, segment, strict=True):
            total.update(layer)
    return counts


def replay_segments(data, widths, positions):
    # Charge an entire verifier window to the interval in which it starts.
    boundaries = (SWITCH_AFTER, *OUTPUT_PREFIXES)
    counts = [[Counter() for _ in range(replay.LAYERS)] for _ in range(len(boundaries) + 1)]
    for pos, window in zip(positions, replay.window_counts(data, widths), strict=True):
        for total, expert_rows in zip(counts[bisect_right(boundaries, pos)], window, strict=True):
            # Each (expert, row count) in a window is one grouped CPU job.
            total.update(expert_rows.items())
    return counts


def decode_capture_memory(frame):
    """Summarize the driver's rounded free-memory readings after decode captures."""
    by_width = {}
    markers = list(CAPTURE_PHASE.finditer(frame))
    ends = [marker.start() for marker in markers[1:]] + [len(frame)]
    for marker, end in zip(markers, ends):
        phase, width = marker.groups()
        if phase != 'decode':
            continue
        samples = list(CAPTURE_MEMORY.finditer(frame, marker.end(), end))
        if not samples:
            continue
        require(len(samples) == 1 and samples[0][1] == width and 1 <= int(width) <= 4,
                'free-memory reading has ambiguous decode capture ownership')
        by_width.setdefault(width, []).append(float(samples[0][2]))
    return {width: dict(samples=len(values), min_free_mib=min(values), max_free_mib=max(values))
            for width, values in by_width.items()}


def format_jobs(counts, masks, formats):
    jobs = Counter()
    for layer, mask, (gu, down, _) in zip(counts, masks, formats, strict=True):
        for (expert, width), count in layer.items():
            if not mask >> expert & 1:
                jobs[gu, down, width] += count
    return jobs


def leaf_saving(counts, stock, masks, formats, costs):
    baseline, candidate = (format_jobs(counts, selected, formats) for selected in (stock, masks))
    change = {key: baseline[key] - candidate[key] for key in baseline.keys() | candidate.keys()
              if baseline[key] != candidate[key]}
    missing = sorted(change.keys() - costs.keys())
    if missing:
        return dict(uncalibrated_bins=[list(key) for key in missing])
    return dict(modeled_saved_cpu_ns=sum(delta * costs[key] for key, delta in change.items()))


def relaxed_swap_bound(proposals, swap_limit, byte_limit):
    """Bound savings by relaxing the copy and swap budgets independently."""
    by_count = sum(sorted((gain for gain, _ in proposals), reverse=True)[:swap_limit])
    room = byte_limit
    by_bytes = Fraction(0)
    for gain, size in sorted(proposals, key=lambda item: Fraction(item[0], item[1]), reverse=True):
        taken = min(room, size)
        by_bytes += Fraction(taken * gain, size)
        room -= taken
        if not room:
            break
    return min(by_count, int(by_bytes))


def hindsight_bounds(suffix, stock, formats, profile, costs):
    """Bound a single same-layer update using the future verifier trace."""
    _, slots, sizes, _ = quota.stock_geometry(profile, stock, formats)
    protected = quota.masks(slots[:quota.PROTECTED])
    metrics = ('cpu_jobs', 'modeled_cpu_ns') if costs is not None else ('cpu_jobs',)
    proposals = {metric: [] for metric in metrics}
    missing = set()
    for hist, mask, locked, fmt, size in zip(suffix, stock, protected, formats, sizes, strict=True):
        jobs, cpu_ns = Counter(), Counter()
        for (expert, width), count in hist.items():
            if locked >> expert & 1:
                continue
            jobs[expert] += count
            if costs is not None:
                key = (*fmt[:2], width)
                if key not in costs:
                    missing.add(key)
                else:
                    cpu_ns[expert] += count * costs[key]
        outgoing = [expert for expert in range(replay.EXPERTS) if (mask & ~locked) >> expert & 1]
        incoming = [expert for expert in range(replay.EXPERTS) if not mask >> expert & 1]
        for metric in metrics:
            scores = cpu_ns if metric == 'modeled_cpu_ns' else jobs
            keep = sorted(scores[expert] for expert in outgoing)
            bring = sorted((scores[expert] for expert in incoming), reverse=True)
            # For any k swaps in this layer, the first k marginals give the best possible gain.
            proposals[metric].extend((new - old, size) for old, new in zip(keep, bring)
                                     if new > old)
    proposals['logical_job_blob_bytes'] = [(gain * size, size) for gain, size in proposals['cpu_jobs']]
    result = {key: relaxed_swap_bound(values, adaptive.SWAPS, adaptive.COPY_LIMIT)
              for key, values in proposals.items() if key != 'modeled_cpu_ns' or not missing}
    if missing:
        result['uncalibrated_bins'] = [list(key) for key in sorted(missing)]
    return result


def added_residency_floor(counts, stock, formats, costs, needed_ns):
    """Lower-bound extra cache bytes if each saved expert can be loaded fractionally."""
    if needed_ns <= 0:
        return 0
    opportunities = []
    for hist, mask, (gu, down, size) in zip(counts, stock, formats, strict=True):
        savings = Counter()
        for (expert, width), jobs in hist.items():
            if not mask >> expert & 1:
                savings[expert] += jobs * costs[gu, down, width]
        opportunities.extend((value, replay.aligned(size)) for value in savings.values() if value > 0)

    allocated = 0
    for gain, size in sorted(opportunities, key=lambda item: Fraction(item[0], item[1]), reverse=True):
        if needed_ns <= gain:
            return allocated + (needed_ns * size + gain - 1) // gain
        allocated += size
        needed_ns -= gain
    return None


def delayed_switch(receipt, stock, masks, formats, prefixes, stock_work, first_output, calibration, costs):
    """Conditional transfer-only break-even on the unchanged verifier routes."""
    rates = calibration['requested_GB_s']
    round_trip = 2 * receipt['replacement_payload_bytes']
    serial_ms = [round_trip / (rate * 1e6) for rate in (max(rates), min(rates))]
    work = []
    for (length, counts), original in zip(prefixes, stock_work, strict=True):
        candidate = replay.score(counts, masks, formats)
        affected = length - first_output
        require(affected > 0, 'output prefix ends before the selected verifier window')
        point = dict(output_prefix=length, outputs_with_new_placement=affected,
                     saved={metric: original[metric] - candidate[metric] for metric in SCORES},
                     required_saved_ms_per_affected_output=[ms / affected for ms in serial_ms])
        if costs is not None:
            point['cpu_leaf_model'] = leaf_saving(counts, stock, masks, formats, costs)
        work.append(point)
    return dict(round_trip_payload_bytes=round_trip, serial_bulk_copy_ms=serial_ms, prefixes=work)


def score_request(frame, sample, validated_route, profile, formats, read_trace, blend, calibration, leaf=None):
    """Call with the selected long request's verified native and client records."""
    profile = Path(profile)
    end = validated_route['residual_gpu_rows']
    require(sample['reused_tokens'] == 0 and sample['read_tokens'] == sample['prompt_tokens'] == end + 1
            and sample['generated_tokens'] > OPENING, 'expected the fresh long-input prefill and sustained decode')
    counts, windows = [], []
    for line in frame.splitlines():
        if line.startswith(PREFIX):
            require(not windows, 'prefill rank record after decode started')
            counts.append(line[len(PREFIX):])
        elif line.startswith('strata trace: window '):
            match = WINDOW.fullmatch(line)
            require(match, 'malformed verifier-window record')
            windows.append(tuple(map(int, match.groups())))
    stock = replay.expected_membership(profile)
    ranked = placements(prompt_counts(counts, end), stock, formats, profile)
    ranked['fixed_blend'] = fixed_blend(stock, formats, profile, blend)
    widths = [width for _, width in windows]
    advances = [q - p for (p, _), (q, _) in zip(windows, windows[1:])]
    require(windows and windows[0] == (end, 1)
            and all(1 <= width <= 4 and 0 <= pos <= CAPACITY - width for pos, width in windows)
            and all(1 <= advance <= width for advance, width in zip(advances, widths[:-1], strict=True))
            and sum(widths) - len(widths) == sample['drafts_offered'], 'incorrect verifier trace framing')
    final_accepted = sample['drafts_accepted'] - sum(advance - 1 for advance in advances)
    final_emitted = sample['generated_tokens'] - sum(advances)
    require(0 <= final_accepted < widths[-1] and 0 <= final_emitted <= final_accepted + 1,
            'verified positions disagree with observed output or draft acceptance')
    positions = [pos - end for pos, _ in windows]
    activation = bisect_left(positions, SWITCH_AFTER)
    split = bisect_left(positions, OPENING)
    require(0 < activation < split < len(windows), 'opening and later decode both need observed work')
    # An entire verifier window is charged to the scope in which it starts.
    data = read_trace()
    require(data and len(data) <= 64 << 20, 'missing or oversized route capture')
    segments = replay_segments(data, widths, positions)
    scopes = dict(opening=combined_counts(segments[:2]), later=combined_counts(segments[2:]),
                  whole=combined_counts(segments))
    results = {'stock': {key: replay.score(value, stock, formats) for key, value in scopes.items()}}
    original = results['stock']['whole']
    native = validated_route['expert_work']
    require(original['cpu_jobs'] == native['cpu_unique_misses'] and original['cpu_entries'] == native['cpu_entries'],
            'replayed stock work differs from the native footer')
    costs = None
    if leaf is not None:
        bins = {(g['gu'], g['down'], g['nt']): g for g in leaf['formats']}
        require({key: g['jobs'] for key, g in bins.items()} == format_jobs(scopes['whole'], stock, formats),
                'replayed stock work differs from the measured CPU kernel format and width bins')
        costs = {key: round(sum(g['cpu_ns'].values()) / g['jobs']) for key, g in bins.items()}
    prefixes = [(length, combined_counts(segments[1:i + 2])) for i, length in enumerate(OUTPUT_PREFIXES)
                if length <= sample['generated_tokens']]
    stock_work = [replay.score(counts, stock, formats) for _, counts in prefixes]
    suffix = combined_counts(segments[1:])
    original_suffix = replay.score(suffix, stock, formats)
    bound = hindsight_bounds(suffix, stock, formats, profile, costs)
    for name, (masks, receipt) in ranked.items():
        results[name] = dict(**receipt, **{key: replay.score(value, masks, formats) for key, value in scopes.items()})
        delayed = delayed_switch(receipt, stock, masks, formats, prefixes, stock_work,
                                 positions[activation], calibration, costs)
        candidate_suffix = replay.score(suffix, masks, formats)
        delayed['whole_request_saved'] = {key: original_suffix[key] - candidate_suffix[key] for key in SCORES}
        if name != 'fixed_blend':
            require(all(delayed['whole_request_saved'][key] <= bound[key] for key in SCORES),
                    'a budget-matched layout exceeds a relaxed hindsight bound')
        if costs is not None:
            modeled = leaf_saving(suffix, stock, masks, formats, costs)
            if 'modeled_saved_cpu_ns' in modeled:
                if name != 'fixed_blend' and 'modeled_cpu_ns' in bound:
                    require(modeled['modeled_saved_cpu_ns'] <= bound['modeled_cpu_ns'],
                            'modeled CPU saving exceeds the relaxed hindsight bound')
                candidate_ms = (leaf['cpu_ns'] - modeled['modeled_saved_cpu_ns']) / (1e6 * sample['generated_tokens'])
                require(candidate_ms > 0, 'modeled remaining CPU work must be positive')
                modeled['cpu_ms_per_output'] = candidate_ms
                modeled['cpu_ms_per_output_above_70_budget'] = max(
                    0., candidate_ms - 1000 * leaf['thread_count'] / DECODE_TARGET)
            delayed['whole_request_cpu_leaf_model'] = modeled
        results[name]['delayed_switch'] = delayed
    suffix_bytes = sum(widths) * replay.LAYERS * replay.ROUTE.size
    sequence = struct.Struct('<IB')
    result = dict(prefill_rows=end, recent_prefill_rows=min(end, RECENT),
                opening_end_position_offset=positions[split], switch_position_offset=positions[activation],
                windows=len(windows),
                decode_capture_memory=decode_capture_memory(frame),
                trace_bytes=len(data), trace_sha256=replay.sha(data),
                decode_route_sha256=replay.sha(data[-suffix_bytes:]),
                window_sequence_sha256=replay.sha(b''.join(sequence.pack(*w) for w in windows)),
                capped_hindsight_upper_savings=bound, cases=results)
    if leaf is not None:
        result['cpu_leaves'] = dict(leaf, cpu_ms_per_output=leaf['cpu_ns'] / (1e6 * sample['generated_tokens']))
        cpu_budget = 1_000_000_000 * sample['generated_tokens'] * leaf['thread_count'] // DECODE_TARGET
        needed_ns = max(0, leaf['cpu_ns'] - cpu_budget)
        minimum_bytes = added_residency_floor(scopes['whole'], stock, formats, costs, needed_ns)
        result['additional_residency_for_cpu_budget'] = dict(
            target_tps=DECODE_TARGET, required_saved_cpu_ns=needed_ns,
            fractional_payload_lower_bound_bytes=minimum_bytes)
        if 'modeled_cpu_ns' in bound:
            best_cpu_ms = max(0., (leaf['cpu_ns'] - bound['modeled_cpu_ns']) / (1e6 * sample['generated_tokens']))
            result['capped_hindsight_cpu_ms_per_output_lower_bound'] = best_cpu_ms
    return result


def same_request_gain(result, method, *, reference='stock'):
    cases = result['cases']
    candidate, baseline = cases[method], cases[reference]
    return (candidate['swaps'] > 0
            and all(candidate['whole'][metric] < baseline['whole'][metric] for metric in SCORES)
            and all(candidate['opening'][metric] <= baseline['opening'][metric] for metric in SCORES))
