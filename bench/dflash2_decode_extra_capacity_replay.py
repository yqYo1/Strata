"""Estimate CPU expert work saved by adding decode-only cache capacity."""

from bisect import bisect_right
from collections import Counter
from fractions import Fraction
import fcntl
from itertools import accumulate
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_layer_quota_replay as quota

replay = quota.replay
require = replay.require
THIS = str(Path(__file__).resolve().relative_to(replay.ROOT))
CAPS = (0, 128 << 20, 256 << 20, 512 << 20, 768 << 20)
SAME_BUDGET = 98_227_200


def additions(order, stock, sizes, train):
    residents = set(stock)
    jobs = Counter()
    for layer, counts in enumerate(train):
        for (expert, _), count in counts.items():
            jobs[layer, expert] += count
    misses = (pair for pair in order if pair not in residents and jobs[pair] > 0)
    return sorted(misses, key=lambda pair: (-Fraction(jobs[pair], sizes[pair[0]]), pair))


def profile_geometry(order, stock, sizes, extra):
    # Insert the additional residents before the existing borrowed tail so
    # an 8192-row prefill can still borrow the same original slot sequence.
    prefix, tail = stock[:quota.PROTECTED], stock[quota.PROTECTED:]
    slots = [*prefix, *extra, *tail]
    ranking, requested = quota.global_profile(slots, order, sizes)
    first_lent = len(prefix) + len(extra)
    tail_bytes = sum(sizes[layer] for layer, _ in ranking[first_lent:len(slots)])
    require(ranking[:quota.PROTECTED] == prefix and ranking[first_lent:len(slots)] == tail
            and tail_bytes == quota.EXPECTED_TAIL, 'the protected input or prefill loan geometry changed')
    return dict(profile_sha256=quota.rank_sha256(ranking), expert_cache_argument=requested,
                expected_slots=len(slots), expected_arena_bytes=sum(sizes[layer] for layer, _ in slots),
                loan_first=first_lent, loan_slots=len(tail), loan_bytes=tail_bytes)


def same_budget(order, stock, sizes, formats, membership, halves):
    # Match --expert-cache-per-layer with one extra stock-profile slot in
    # every layer. Adding 48 keeps the last layer's existing remainder.
    next_by_layer = {}
    for layer, expert in order:
        if not (membership[layer] >> expert) & 1:
            next_by_layer.setdefault(layer, expert)
    require(len(next_by_layer) == replay.LAYERS and sum(sizes) == SAME_BUDGET,
            'the 1304-slot stock-profile expansion changed')
    uniform = [(layer, next_by_layer[layer]) for layer in range(replay.LAYERS)]
    checks = []
    for first in (0, 1):
        train, test = halves[first], halves[1 - first]
        ranked = additions(order, stock, sizes, train)
        cumulative = list(accumulate((sizes[layer] for layer, _ in ranked), initial=0))
        count = bisect_right(cumulative, SAME_BUDGET) - 1
        scores = {}
        for name, extra in (('stock', ()), ('uniform', uniform), ('ranked', ranked[:count])):
            resident = quota.masks([*stock, *extra])
            spent = sum(sizes[layer] for layer, _ in extra)
            require(sum(mask.bit_count() for mask in resident) == len(stock) + len(extra)
                    and spent <= SAME_BUDGET, 'extra residency changes stock or exceeds budget')
            scores[name] = dict(added_slots=len(extra), spent_bytes=spent,
                                extra_members_sha256=quota.rank_sha256(sorted(extra)),
                                holdout=replay.score(test, resident, formats))
            if name in ('stock', 'ranked'):
                scores[name]['profile_geometry'] = profile_geometry(order, stock, sizes, extra)
        checks.append(dict(training_half=first, cases=scores))
    fields = ('cpu_jobs', 'logical_job_blob_bytes')
    return dict(cap_bytes=SAME_BUDGET, checks=checks, ranked_beats_uniform=all(
        case['cases']['ranked']['holdout'][field] < case['cases']['uniform']['holdout'][field]
        for case in checks for field in fields))


def study():
    revision, trace, windows, membership, formats, observed = replay.inputs()
    for name in (THIS, quota.THIS, 'tools/make_profile.py'):
        require((replay.ROOT / name).read_bytes() == replay.git('show', revision + ':' + name),
                'commit the exact capacity replay input: ' + name)
    order, stock, sizes, _ = quota.stock_geometry(replay.ROOT / quota.PROFILE, membership, formats)
    train, holdout = replay.count_routes(trace, [width for _, width in windows])
    total = replay.score([a + b for a, b in zip(train, holdout, strict=True)], membership, formats)
    require(all(value == (observed[key][:4] if key == 'jobs_NT' else observed[key])
                for key, value in total.items()), 'capacity control does not conserve the captured work')

    ranked = additions(order, stock, sizes, train)
    cumulative = list(accumulate((sizes[layer] for layer, _ in ranked), initial=0))
    base = replay.score(holdout, membership, formats)
    cases = []
    for cap in CAPS:
        count = bisect_right(cumulative, cap) - 1
        slots = [*stock, *ranked[:count]]
        resident = quota.masks(slots)
        require(len(set(slots)) == len(slots) and all((a & b) == b for a, b in zip(resident, membership, strict=True))
                and cumulative[count] <= cap
                and (count == len(ranked) or cumulative[count + 1] > cap), 'capacity or existing placement changed')
        remaining = replay.score(holdout, resident, formats)
        saved = {key: base[key] - remaining[key] for key in ('cpu_jobs', 'cpu_entries', 'logical_job_blob_bytes')}
        require(min(saved.values()) >= 0, 'increasing residency added CPU work')
        cases.append(dict(cap_bytes=cap, added_slots=count, extra_bytes=cumulative[count],
                          extra_order_sha256=quota.rank_sha256(ranked[:count]),
                          extra_slots_by_layer=[(a ^ b).bit_count() for a, b in zip(resident, membership, strict=True)],
                          holdout=remaining, saved=saved))
    first = len(windows) // 2
    return dict(source_commit=revision, capture_commit=replay.CAPTURE, routing_sha256=observed['routing_sha256'],
                training_windows=first, holdout_windows=len(windows) - first, fixed_slots=len(stock),
                fixed_bytes=quota.EXPECTED_BYTES, fixed_order_sha256=quota.rank_sha256(stock), cases=cases,
                same_budget=same_budget(order, stock, sizes, formats, membership, (train, holdout)),
                sort='Highest training CPU job count per aligned extra byte, tie by layer and expert ID.',
                scope='Fixed-work replay on the held-out half of one observed prose decode. Preserve every '
                      'existing slot, including protected and lent positions. Each budget admits a prefix '
                      'of the same extra ranking. The extra bytes are optional capacity hypotheses, '
                      'not measured available memory. No engine allocation, transfer or timing.')


if __name__ == '__main__':
    require(sys.executable == quota.PYTHON and len(sys.argv) == 1, 'use the pinned Python without arguments')
    with (quota.STATE / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(study(), indent=2))
