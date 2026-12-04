"""Select a byte-bounded expert map using measured CPU leaf service."""

from collections import Counter, defaultdict
import fcntl
from fractions import Fraction
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_adapt_cost_replay as cost
import dflash2_decode_placement_budget_replay as prior
import dflash2_blend_independent_capture as capture


replay, quota, require = prior.replay, prior.quota, prior.require
bank, validation = capture.bank, capture.basis.validation
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_decode_service_rank_replay_v1'
REFINED_KEY = 'dflash2_decode_service_rank_replay_v2'
HOLDOUT = 'dflash2_decode_service_rank_capture_v1'
PREVIOUS = '308c855dd'
PREVIOUS_KEY = 'dflash2_decode_placement_budget_speed_v1'
BASELINE_BYTES = 1_004_236_800
TRAIN = ('code_train', 'prose_train')
WEIGHTS = (1, 2, 3)
REFINED_WEIGHTS = tuple(range(50, 76))
PLAN = dict(
    objectives=('distinct expert jobs', 'CPU leaf service'),
    code_weight_quarters=WEIGHTS,
    one_way_bytes=BASELINE_BYTES,
    selection='Score same-layer swaps per copy byte. Choose the candidate with the lowest worst normalized '
              'leaf cost on the two training workloads; use lower transfer bytes to break ties.',
    gates='Require training minimax and the reserved prose suffix leaf cost to beat the previous half-budget '
          'map. The selected map must reduce jobs and logical bytes relative to stock in every training and '
          'reserved interval. The separate code and prose requests remain outside candidate selection.',
    held_out='On the independent model captures, require fewer jobs and leaf CPU ns than stock on both '
             'routes and a lower leaf CPU cost than the previous half-budget map on both routes.',
    limits='The modeled costs reuse stock per-format/per-width CPU leaf means. They exclude GPU, overlap, '
           'publication, transfer service, quality changes and whole-request timing.',
)
REFINED_PLAN = dict(PLAN, code_weight_quarters=None, code_weight_percent=REFINED_WEIGHTS,
                    selection='Use the previously unresolved 50–75% code mixture interval. Choose the '
                              'lowest worst leaf-service ratio to the previous half-budget map on the two '
                              'training bodies. Break ties by lower copy bytes.',
                    gates='Require improvement over half-budget on both training bodies and on the '
                          'previously seen prose suffix, with jobs and bytes below stock on all three. '
                          'Reserve the separate 96K code and prose bodies for independent screening.')
INPUTS = (*prior.INPUTS, THIS, capture.THIS, 'bench/dflash2_decode_adapt_cost_replay.py',
          'tools/sycl/adaptive_cpu_leaf_evidence.py', 'tools/sycl/cpu_service_evidence.py',
          'tools/sycl/decode_footer.py', 'bench/dflash2_decode_route_snapshot_long.py',
          'bench/dflash2_decode_route_snapshot_check.py')


def historic(revision, key):
    return prior.historic(revision, key)


def profile_reference(stock, order, sizes):
    measured = historic(PREVIOUS, PREVIOUS_KEY)
    require(capture.primary.retained.closed(measured, 'closed'), 'previous half-budget result did not close')
    qualified = measured['qualified_profiles']
    previous = []
    for name in ('stock', 'half-budget'):
        pin = qualified[name]
        path = Path(pin['path'])
        require(bank.sha(path) == pin['sha256'], 'original placement profile changed')
        ranked = quota.read_profile(path)
        selected = ranked[:quota.EXPECTED_SLOTS]
        require(quota.global_profile(selected, order, sizes) == (ranked, 968)
                and quota.rank_sha256(ranked) == pin['rank_sha256'], 'old map or admitted capacity differs')
        previous.append(selected)
    before, after = previous
    require(before == stock and after[:quota.PROTECTED] == stock[:quota.PROTECTED]
            and all(a[0] == b[0] for a, b in zip(before, after, strict=True))
            and sum(sizes[a[0]] for a, b in zip(before, after, strict=True) if a != b) == BASELINE_BYTES,
            'previous half-budget bytes or slot preservation differs')
    return after, qualified


def mode_counts(counts, formats, leaf):
    for table, (gu, down, _) in zip(counts, formats, strict=True):
        totals = Counter()
        for (expert, width), jobs in table.items():
            totals[expert] += jobs * (leaf[gu, down, width] if leaf is not None else 1)
        yield totals


def swaps_at_budget(stock, sizes, first, second, code_weight, weight_total, denominators):
    # Only two relative workload costs enter training. Multiplying by the other
    # denominator preserves exact normalized order without per-expert floats.
    first_scale = code_weight * denominators[1]
    second_scale = (weight_total - code_weight) * denominators[0]
    victim_positions = defaultdict(list)
    members = set(stock)
    for index, (layer, _) in enumerate(stock):
        if index >= quota.PROTECTED:
            victim_positions[layer].append(index)
    proposals = []
    for layer, (a, b) in enumerate(zip(first, second, strict=True)):
        scores = [a[e] * first_scale + b[e] * second_scale for e in range(replay.EXPERTS)]
        incoming = sorted((e for e in range(replay.EXPERTS) if (layer, e) not in members),
                          key=lambda e: (-scores[e], e))
        victims = sorted(victim_positions[layer], key=lambda i: (scores[stock[i][1]], i))
        for slot, expert in zip(victims, incoming):
            gain = scores[expert] - scores[stock[slot][1]]
            if gain <= 0:
                break
            proposals.append((-Fraction(gain, sizes[layer]), slot, (layer, expert)))
    selected = stock.copy()
    used = 0
    for _, slot, incoming in sorted(proposals):
        extent = sizes[incoming[0]]
        if used + extent <= BASELINE_BYTES:
            selected[slot] = incoming
            used += extent
    require(len(set(selected)) == len(stock) and selected[:quota.PROTECTED] == stock[:quota.PROTECTED]
            and all(a[0] == b[0] for a, b in zip(stock, selected, strict=True)),
            'protected ownership, uniqueness or slot geometry changed')
    return selected, used


def score(counts, masks, formats, leaf):
    result = replay.score(counts, masks, formats)
    _, leaf_ns = cost.leaf_cost_for_layout(counts, masks, formats, leaf)
    return dict(cpu_jobs=result['cpu_jobs'], cpu_entries=result['cpu_entries'],
                logical_job_blob_bytes=result['logical_job_blob_bytes'], leaf_cpu_ns=leaf_ns)


def study(*, refined=False):
    revision, raw, windows, masks, formats, observed = replay.inputs()
    pins = {}
    for name in dict.fromkeys(INPUTS):
        data = (bank.P / name).read_bytes()
        require(data == replay.git('show', revision + ':' + name), 'commit the exact ranking input: ' + name)
        pins[name] = replay.sha(data)
    archive = json.loads(replay.git('show', replay.CAPTURE + ':' + replay.EVIDENCE))
    code, usage_sha, code_windows = prior.blend.code_counts(archive, masks, formats)
    prose, suffix = replay.count_routes(raw, [width for _, width in windows])
    prior.blend.verify_stock([a + b for a, b in zip(prose, suffix, strict=True)], masks, formats, observed)
    leaf_record = historic(cost.LEAF_RECORD, cost.LEAF_KEY)
    leaf = cost.calibration(archive[replay.KEY], leaf_record)
    code_groups, original_ns = cost.leaf_cost_for_layout(code, masks, formats, leaf)
    code_body = archive[prior.blend.CODE_RUN]['processes'][0]['evidence']['samples'][-1]
    selected_leaves = [p for p in leaf_record['processes'] if p['arm'] == 'leaves']
    for p in selected_leaves:
        actual = p['evidence']['samples'][-1]
        require(all(actual[k] == code_body[k] for k in ('request_sha256', 'generated_tokens', 'output_sha256',
                  'reasoning_sha256', 'drafts_accepted', 'drafts_offered'))
                and {(g['gu'], g['down'], g['nt']): g['jobs'] for g in p['routes']['leaves']['format_nt_jobs']}
                == code_groups, 'leaf calibration uses different routing or output')
    require(len(selected_leaves) == 2 and abs(2 * original_ns - sum(
        p['routes']['leaves']['concurrent_cpu_ns'] for p in selected_leaves)) <= sum(code_groups.values()),
        'stock modeled CPU time does not reconcile with the measured clocks')
    order, stock, sizes, slot_sizes = quota.stock_geometry(bank.P / quota.PROFILE, masks, formats)
    earlier, old_profiles = profile_reference(stock, order, sizes)
    workloads = dict(code_train=code, prose_train=prose, prose_suffix=suffix)

    def scores(slots):
        members = quota.masks(slots)
        return {name: score(counts, members, formats, leaf) for name, counts in workloads.items()}

    stock_scores = scores(stock)
    older_scores = scores(earlier)
    plan = REFINED_PLAN if refined else PLAN
    weight_name = 'code_weight_percent' if refined else 'code_weight_quarters'
    previous = validation.committed(bank.RESULT, (KEY,)) if refined else None
    if refined:
        require(not previous['advance_to_capture'] and previous['stock'] == stock_scores
                and previous['half_budget'] == older_scores and previous['training_bodies'][0]
                != previous['training_bodies'][1], 'refinement requires the unchanged failed coarse screen')

    def worst_train(rows):
        reference = older_scores if refined else stock_scores
        return max(Fraction(rows[name]['leaf_cpu_ns'], reference[name]['leaf_cpu_ns']) for name in TRAIN)

    candidates, ranks = [], []
    for metric, scale in (('jobs', None), ('leaf', leaf)):
        first, second = [list(mode_counts(workloads[name], formats, scale)) for name in TRAIN]
        denom = tuple(stock_scores[name]['leaf_cpu_ns' if scale else 'cpu_jobs'] for name in TRAIN)
        for weight in plan[weight_name]:
            slots, used = swaps_at_budget(stock, sizes, first, second, weight, 100 if refined else 4, denom)
            require([sizes[l] for l, _ in slots] == slot_sizes and used <= BASELINE_BYTES,
                    'the ranked swap set exceeds the original allocation or copy budget')
            rank, requested = quota.global_profile(slots, order, sizes)
            require(requested == 968, 'unexpected packed-byte cap')
            candidates.append(dict(metric=metric, **{weight_name: weight}, one_way_bytes=used,
                                   swaps=sum(a != b for a, b in zip(stock, slots, strict=True)),
                                   rank_sha256=quota.rank_sha256(rank), work=scores(slots)))
            ranks.append(quota.masks(slots))
    # Choose without consulting the reserved interval.
    pick = min(range(len(candidates)), key=lambda i: (worst_train(candidates[i]['work']),
               candidates[i]['one_way_bytes'], i))
    work = candidates[pick]['work']
    advance = (worst_train(work) < worst_train(older_scores)
               and work['prose_suffix']['leaf_cpu_ns'] < older_scores['prose_suffix']['leaf_cpu_ns']
               and all(work[n][k] < stock_scores[n][k] for n in workloads
                       for k in ('cpu_jobs', 'logical_job_blob_bytes')))
    training = sorted({code_body['request_sha256'],
                       archive[replay.KEY]['processes'][0]['evidence']['samples'][-1]['request_sha256']})
    require(len(training) == 2, 'training requests must be distinct')
    result = dict(source_commit=revision, source_sha256=pins, plan=plan, capture_commit=replay.CAPTURE,
                  calibration_commit=cost.LEAF_RECORD, reference_commit=PREVIOUS, old_profile_sha256=bank.signature(old_profiles),
                  training_bodies=training, code_usage_sha256=usage_sha, prose_route_sha256=observed['routing_sha256'],
                  windows=dict(code_train=code_windows, prose_train=len(windows)//2, prose_suffix=(len(windows)+1)//2),
                  stock=stock_scores, half_budget=older_scores,
                  candidates=([candidates[pick]] if refined else candidates), tested_candidates=len(candidates),
                  coarse_screen_sha256=bank.signature(previous) if refined else None,
                  selected=0 if refined else pick, advance_to_capture=advance, model_speed_qualified=False, adopted=False)
    return result, (masks, ranks[pick], quota.masks(earlier), formats, leaf, training)


def main():
    require(sys.executable == quota.PYTHON and len(sys.argv) == 2 and sys.argv[1] in ('study', 'refine'),
            'use the pinned interpreter and one declared study phase')
    refined = sys.argv[1] == 'refine'
    key = REFINED_KEY if refined else KEY
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        evidence = bank.previous.read(bank.RESULT)
        require(key not in evidence, 'study already has a recorded outcome')
        result, _ = study(refined=refined)
        evidence[key] = result
        bank.stage.write(bank.RESULT, evidence)
        chosen = result['candidates'][result['selected']]
        print(json.dumps(dict(selected={k: v for k, v in chosen.items() if k != 'work'},
                              advances=result['advance_to_capture']), indent=2))


if __name__ == '__main__':
    main()
