"""Screen the selected service-weighted placement on independent stock routes."""

from collections import Counter
from functools import cache
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_blend_independent_capture as capture
import dflash2_decode_service_rank_replay as rank


bank, require = capture.bank, capture.require
KEY = rank.HOLDOUT
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
SELECTED = 'e06f37e74'
PLAN = dict(capture.PLAN,
    scope='Stock DFlash2 on the separate 96K code and prose bodies. Price each frozen route against stock, '
          'the existing half-budget map and the selected 73-percent code leaf-weighted map.',
    evidence='Require stock route and native work conservation, fewer CPU jobs and logical bytes than stock '
             'on both bodies, and lower modeled CPU leaf time than stock and half-budget on both bodies.',
    limits='Keep the training-selected map frozen. All three scores replay the observed stock routes. '
           'There is no map installation, physical bandwidth or speed qualification in this scope.')


@cache
def selected():
    committed = rank.historic(SELECTED, rank.REFINED_KEY)
    actual, placement = rank.study(refined=True)
    # The live plan contains tuples, which are JSON arrays in the saved receipt.
    current = rank.validation.committed(bank.RESULT, (rank.REFINED_KEY,))
    recomputed = dict(actual, source_commit=committed['source_commit'])
    require(bank.signature(current) == bank.signature(committed)
            and bank.signature(recomputed) == bank.signature(committed)
            and committed['advance_to_capture'], 'require the committed independent-screen selection')
    old, new, half, formats, leaf, training = placement
    digest = committed['candidates'][committed['selected']]['rank_sha256']
    deduction = (old, new, formats, digest, training)
    return deduction, half, leaf


def placement():
    return selected()[0]


def routes(text, samples, arm):
    # Reuse the established stock/route admission before pricing the third
    # map. Read the same hash-checked frame and conserve the same job totals.
    result = capture.routes(text, samples, arm, root=ROOT, read_placement=placement)
    frame_headers = list(re.finditer(capture.primary.footer.HEADER, text, re.M))
    frame = text[frame_headers[-2].end():frame_headers[-1].start()]
    widths = [int(size) for size in re.findall(r'(?m)^strata trace: window \d+ (\d+)$', frame)]
    require(len(widths) == result['windows'] and sum(widths) == result['target_rows'],
            'matched request geometry changed before pricing')
    path = ROOT / str(capture.ORDER.index(arm)) / capture.TRACE
    data = path.read_bytes()
    require(len(data) == result['trace_bytes'] and rank.replay.sha(data) == result['routing_sha256'],
            'matched trace changed before pricing')
    (stock, proposed, formats, _, _), half, leaf = selected()
    counts = [Counter() for _ in stock]
    for window in rank.replay.window_counts(data, widths):
        for hist, jobs in zip(counts, window, strict=True):
            hist.update(jobs.items())
    costs = {name:rank.score(counts, masks, formats, leaf)
             for name, masks in (('stock', stock), ('half_budget', half), ('service_ranked', proposed))}
    for name, observed in (('stock', result['stock']), ('service_ranked', result['blended'])):
        require(all(costs[name][key] == observed[key] for key in ('cpu_jobs', 'cpu_entries', 'logical_job_blob_bytes')),
                'leaf-cost reader changed the admitted routed work')
    result.pop('stock')
    result.pop('blended')
    return dict(result, placement_work=costs)


def decision(processes):
    require(tuple(p['arm'] for p in processes) == capture.ORDER
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(capture.ORDER), 'require both independent native traces')
    comparisons = {}
    for p in processes:
        maps = p['routes']['placement_work']
        stock, half, novel = (maps[k] for k in ('stock', 'half_budget', 'service_ranked'))
        comparisons[p['arm']] = dict(jobs_over_stock=novel['cpu_jobs'] / stock['cpu_jobs'],
                                    logical_bytes_over_stock=novel['logical_job_blob_bytes'] / stock['logical_job_blob_bytes'],
                                    leaf_over_stock=novel['leaf_cpu_ns'] / stock['leaf_cpu_ns'],
                                    leaf_over_half=novel['leaf_cpu_ns'] / half['leaf_cpu_ns'])
    return dict(workload_ratios=comparisons, advance_to_native_placement=all(
                max(row.values()) < 1 for row in comparisons.values()), model_speed_qualified=False, adopted=False)


def experiment():
    ctx = capture.experiment(key=KEY, plan=PLAN, read_placement=placement, extra_pins=(THIS, *rank.INPUTS))
    ctx.THIS = THIS
    ctx.routes = routes
    ctx.evidence_reader.decide = decision
    return ctx


if __name__ == '__main__':
    capture.primary.clock.main(experiment())
