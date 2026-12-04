"""Score byte-limited subsets of the measured DFlash2 placement map."""

from collections import Counter
from dataclasses import dataclass
import fcntl
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_blended_rank_replay as blend


replay, quota, require = blend.replay, blend.quota, blend.require
THIS = str(Path(__file__).resolve().relative_to(replay.ROOT))
TRAINED = '03d0b3cac'
PLACEMENT = 'ac3638fb3708cccaa6e73bc8629cb048af148e7d'
TRAINED_KEY = 'dflash2_decode_blended_rank_replay_v1'
PLACEMENT_KEY = 'dflash2_decode_phase_placement_speed_v1'


@dataclass(frozen=True)
class Swap:
    slot: int
    incoming: tuple[int, int]
    bytes: int
    benefit: int


def historic(revision, key):
    return json.loads(replay.git('show', revision + ':' + replay.EVIDENCE))[key]


def workload_scores(workloads, slots, formats):
    mask = quota.masks(slots)
    return {name: {key: value for key, value in replay.score(counts, mask, formats).items()
                   if key in blend.METRICS} for name, counts in workloads.items()}


def measured_rankings(order, stock, sizes, selected_digest):
    measured = historic(PLACEMENT, PLACEMENT_KEY)
    require(measured['stage'] == 'closed' and measured['complete'] and measured['passed']
            and measured['ownership_closed'] and not measured['active'],
            'require the closed full-map experiment')
    ranks = {}
    for name in ('stock', 'blend'):
        descriptor = measured['qualified_profiles'][name]
        file = Path(descriptor['path'])
        require(replay.sha(file.read_bytes()) == descriptor['sha256'], 'measured profile changed: ' + name)
        ranks[name] = quota.read_profile(file)
        require(replay.sha(file.read_bytes()) == descriptor['sha256'], 'profile changed while reading: ' + name)
        slots = ranks[name][:quota.EXPECTED_SLOTS]
        require(quota.global_profile(slots, order, sizes) == (ranks[name], 968),
                'measured profile no longer reproduces the requested and actual cache extent')
    require(ranks['stock'][:quota.EXPECTED_SLOTS] == stock
            and quota.rank_sha256(ranks['blend']) == selected_digest,
            'measured profile differs from the original stock or selected blend')
    return ranks['blend'][:quota.EXPECTED_SLOTS]


def order_swaps(stock, selected, sizes, workloads, scores):
    job_counts = []
    for name in blend.TRAINING:
        counts = Counter()
        for layer, visits in enumerate(workloads[name]):
            for (expert, _width), jobs in visits.items():
                counts[layer, expert] += jobs
        job_counts.append(counts)
    code, prose = job_counts
    code_bytes = scores['code_train']['logical_job_blob_bytes']
    prose_bytes = scores['prose_train']['logical_job_blob_bytes']
    members = set(stock)
    swaps = []
    for slot, (previous, incoming) in enumerate(zip(stock, selected, strict=True)):
        if previous == incoming:
            continue
        require(slot >= quota.PROTECTED and previous[0] == incoming[0] and incoming not in members,
                'a swap changes a protected slot, a layer quota, or an already resident expert')
        # Same-layer packed bytes cancel against the one-way transfer bytes.
        # Use the original 75/25 workload weighting and exact integer ratios.
        benefit = (3 * (code[incoming] - code[previous]) * prose_bytes
                   + (prose[incoming] - prose[previous]) * code_bytes)
        swaps.append(Swap(slot, incoming, sizes[previous[0]], benefit))
    require(len(swaps) == 979 and sum(s.bytes for s in swaps) == 2_010_419_200
            and len({s.incoming for s in swaps}) == len(swaps),
            'the original changed slot set or transfer extent differs')
    return sorted(swaps, key=lambda s: (-s.benefit, s.slot))


def select_within_budget(stock, swaps, budget):
    slots = stock.copy()
    used = changed = 0
    for swap in swaps:
        if swap.benefit <= 0:
            break
        if used + swap.bytes <= budget:
            slots[swap.slot] = swap.incoming
            used += swap.bytes
            changed += 1
    return slots, used, changed


def analyze():
    revision = replay.git('rev-parse', 'HEAD').decode().strip()
    for name in (THIS, blend.THIS, quota.THIS, 'tools/make_profile.py'):
        require((replay.ROOT / name).read_bytes() == replay.git('show', revision + ':' + name),
                'commit the exact bounded replay inputs: ' + name)
    trace_revision, data, windows, masks, formats, observed = replay.inputs()
    require(trace_revision == revision, 'the source revision changed while preparing the replay')
    archive = json.loads(replay.git('show', replay.CAPTURE + ':' + replay.EVIDENCE))
    code, code_hash, code_windows = blend.code_counts(archive, masks, formats)
    prose, suffix = replay.count_routes(data, [width for _, width in windows])
    blend.verify_stock([a + b for a, b in zip(prose, suffix, strict=True)], masks, formats, observed)
    workloads = dict(code_train=code, prose_train=prose, prose_suffix=suffix)
    trained = historic(TRAINED, TRAINED_KEY)
    order, stock, sizes, _ = quota.stock_geometry(replay.ROOT / quota.PROFILE, masks, formats)
    stock_scores = workload_scores(workloads, stock, formats)
    reference = trained['candidates'][3]
    require(trained['selected_code_weight_quarters'] == 3 and trained['stock'] == stock_scores
            and trained['code_usage_sha256'] == code_hash and trained['code_train_windows'] == code_windows
            and trained['prose_trace_sha256'] == observed['routing_sha256'],
            'the rank training or held-out data changed')
    selected = measured_rankings(order, stock, sizes, reference['ranking_sha256'])
    full_scores = workload_scores(workloads, selected, formats)
    require(full_scores == reference['work'], 'full replacement no longer reproduces the original scores')
    swaps = order_swaps(stock, selected, sizes, workloads, stock_scores)
    full_bytes = sum(s.bytes for s in swaps)

    points = []
    for divisor in (8, 4, 2):
        budget = full_bytes // divisor
        slots, used, changed = select_within_budget(stock, swaps, budget)
        ranking, requested = quota.global_profile(slots, order, sizes)
        require(requested == 968 and slots[:quota.PROTECTED] == stock[:quota.PROTECTED],
                'budgeted map changes the protected prefix or the global loader byte budget')
        points.append(dict(one_way_budget_bytes=budget, requested_roundtrip_bytes=2 * used,
                           changed_slots=changed, rank_sha256=quota.rank_sha256(ranking),
                           work=workload_scores(workloads, slots, formats)))
    return dict(source_commit=revision, ranking_training_commit=TRAINED, timing_commit=PLACEMENT,
                capture_commit=replay.CAPTURE, code_usage_sha256=code_hash,
                prose_trace_sha256=observed['routing_sha256'],
                stock=stock_scores, full=dict(changed_slots=len(swaps),
                    requested_roundtrip_bytes=2 * full_bytes, work=full_scores),
                candidates=points, live_performance_measured=False)


if __name__ == '__main__':
    require(sys.executable == quota.PYTHON and len(sys.argv) == 1, 'use the pinned Python without arguments')
    with (quota.STATE / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(analyze(), indent=2))
