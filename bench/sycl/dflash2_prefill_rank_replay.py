"""Score prompt-selected expert placement against the following stock decode."""

from collections import Counter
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
CAPACITY, RECENT, OPENING = 262144, 8192, 128
SCORES = ('cpu_jobs', 'logical_job_blob_bytes')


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


def score_request(frame, sample, validated_route, profile, formats, read_trace, blend):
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
    split = sum(pos < end + OPENING for pos, _ in windows)
    require(0 < split < len(windows), 'opening and later decode both need observed work')
    # An entire verifier window is charged to the scope in which it starts.
    data = read_trace()
    require(data and len(data) <= 64 << 20, 'missing or oversized route capture')
    opening, later = ([Counter() for _ in stock] for _ in range(2))
    for index, jobs in enumerate(replay.window_counts(data, widths)):
        for total, layer in zip(opening if index < split else later, jobs, strict=True):
            total.update(layer.items())
    whole = [a + b for a, b in zip(opening, later, strict=True)]
    original = replay.score(whole, stock, formats)
    native = validated_route['expert_work']
    require(original['cpu_jobs'] == native['cpu_unique_misses'] and original['cpu_entries'] == native['cpu_entries'],
            'replayed stock work differs from the native footer')
    scopes = dict(opening=opening, later=later, whole=whole)
    results = {'stock': {key: replay.score(value, stock, formats) for key, value in scopes.items()}}
    for name, (masks, receipt) in ranked.items():
        results[name] = dict(**receipt, **{key: replay.score(value, masks, formats) for key, value in scopes.items()})
    return dict(prefill_rows=end, recent_prefill_rows=min(end, RECENT),
                opening_end_position_offset=windows[split][0] - end, windows=len(windows),
                trace_bytes=len(data), trace_sha256=replay.sha(data), cases=results)


def same_request_gain(result, method, *, reference='stock'):
    cases = result['cases']
    candidate, baseline = cases[method], cases[reference]
    return (candidate['swaps'] > 0
            and all(candidate['whole'][metric] < baseline['whole'][metric] for metric in SCORES)
            and all(candidate['opening'][metric] <= baseline['opening'][metric] for metric in SCORES))
