"""Score byte-limited subsets of the measured DFlash2 placement map."""

from collections import Counter
from dataclasses import dataclass
import fcntl
from fractions import Fraction
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_blended_rank_replay as blend


replay, quota, require = blend.replay, blend.quota, blend.require
THIS = str(Path(__file__).resolve().relative_to(replay.ROOT))
KEY = 'dflash2_decode_placement_budget_replay_v1'
TRAINED = '03d0b3cac'
PLACEMENT = 'ac3638fb3708cccaa6e73bc8629cb048af148e7d'
TRAINED_KEY = 'dflash2_decode_blended_rank_replay_v1'
PLACEMENT_KEY = 'dflash2_decode_phase_placement_speed_v1'
INPUTS = (THIS, blend.THIS, quota.THIS, 'bench/dflash2_decode_residency_replay.py', replay.PROFILE,
          'tools/make_profile.py', 'tools/sycl/cpu_work_census.py', 'tools/sycl/measurement_guards.py',
          'tools/gguf_reader.py', 'third_party/ggml/ggml-common.h')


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


def select_candidate(points, stock, full):
    criteria = [(name, key) for name in blend.TRAINING for key in blend.METRICS]
    gain = {pair: stock[pair[0]][pair[1]] - full[pair[0]][pair[1]] for pair in criteria}
    require(all(value > 0 for value in gain.values()), 'the full map must improve both training workloads')

    recovery = [min(Fraction(stock[name][key] - point['work'][name][key], gain[name, key])
                    for name, key in criteria) for point in points]
    eligible = [i for i, value in enumerate(recovery) if value > 0]
    sufficient = [i for i in eligible if recovery[i] >= Fraction(1, 2)]
    if sufficient:
        return min(sufficient, key=lambda i: points[i]['requested_roundtrip_bytes'])
    return max(eligible, key=recovery.__getitem__, default=None)


def study():
    revision = replay.git('rev-parse', 'HEAD').decode().strip()
    source_digests = {}
    for name in INPUTS:
        data = (replay.ROOT / name).read_bytes()
        require(data == replay.git('show', revision + ':' + name),
                'commit the exact bounded replay inputs: ' + name)
        source_digests[name] = replay.sha(data)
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

    points, rankings = [], []
    for divisor in (8, 4, 2):
        budget = full_bytes // divisor
        slots, used, changed = select_within_budget(stock, swaps, budget)
        ranking, requested = quota.global_profile(slots, order, sizes)
        require(requested == 968 and slots[:quota.PROTECTED] == stock[:quota.PROTECTED],
                'budgeted map changes the protected prefix or the global loader byte budget')
        points.append(dict(one_way_budget_bytes=budget, requested_roundtrip_bytes=2 * used,
                           changed_slots=changed, rank_sha256=quota.rank_sha256(ranking),
                           work=workload_scores(workloads, slots, formats)))
        rankings.append(ranking)
    # Select from the training workloads only. The reserved suffix can reject
    # the selection without changing which subset was picked.
    selected = select_candidate(points, stock_scores, full_scores)
    training_bodies = sorted({archive[key]['processes'][0]['evidence']['samples'][-1]['request_sha256']
                              for key in (blend.CODE_RUN, replay.KEY)})
    advance = selected is not None and all(points[selected]['work']['prose_suffix'][key]
                                           < stock_scores['prose_suffix'][key] for key in blend.METRICS)
    result = dict(source_commit=revision, source_sha256=source_digests,
                  ranking_training_commit=TRAINED, timing_commit=PLACEMENT,
                  capture_commit=replay.CAPTURE, code_usage_sha256=code_hash,
                  prose_trace_sha256=observed['routing_sha256'], training_request_sha256=training_bodies,
                  stock=stock_scores, full=dict(changed_slots=len(swaps),
                      requested_roundtrip_bytes=2 * full_bytes, work=full_scores),
                  candidates=points, selected_candidate_index=selected,
                  advance_to_independent_capture=advance, live_performance_measured=False)
    placement = None
    if advance:
        mask = quota.masks(rankings[selected][:quota.EXPECTED_SLOTS])
        placement = (masks, mask, formats, points[selected]['rank_sha256'], training_bodies)
    return result, placement


def analyze():
    result, _ = study()
    return result


if __name__ == '__main__':
    require(sys.executable == quota.PYTHON and len(sys.argv) == 1, 'use the pinned Python without arguments')
    with (quota.STATE / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(analyze(), indent=2))
