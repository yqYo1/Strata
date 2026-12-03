"""Estimate expert work at a fixed decode top-k using the captured stock routes.

The trace records ranked expert IDs with dummy weights. Replay estimates
expert work at the observed windows, residency, and output count. Live
experiments are required for quality, draft acceptance, and throughput.
"""

from collections import Counter
import fcntl
from fractions import Fraction
import json
from pathlib import Path
import re
import struct
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_rank_capture as capture


bank, rank, require = capture.bank, capture.rank, capture.require
replay = rank.replay
TOP_K = (10, 8, 6, 5)
ORDER_SOURCES = ('src/kernels/sycl/native_router.cpp', 'src/kernels/sycl/router.cpp',
                 'src/core/layer.cpp', 'src/core/verify.cpp', 'src/core/expert_source.cpp',
                 'src/program/generate.cpp')


def prefix_work(data, widths, stock, formats):
    histograms = {k: [Counter() for _ in stock] for k in TOP_K}
    for window in replay.window_routes(data, widths):
        for k, totals in histograms.items():
            for rows, total in zip(window, totals, strict=True):
                jobs = Counter(expert for row in rows for expert in row[:k])
                total.update(jobs.items())
    # The scorer counts experts outside its mask. Invert it to count residents.
    all_experts = (1 << replay.EXPERTS) - 1
    nonresident = [mask ^ all_experts for mask in stock]
    return {k: (replay.score(counts, stock, formats), replay.score(counts, nonresident, formats),
                rank.format_jobs(counts, stock, formats))
            for k, counts in histograms.items()}


def captured_windows(root, process, budgets):
    sample = process['evidence']['samples'][-1]
    observed = process['routes']['replay']
    log = root / 'engine.stderr'
    trace = root / capture.independent.TRACE
    require(log.stat().st_size <= budgets['text_cap'] and 0 < trace.stat().st_size <= budgets['file_cap'],
            'capture exceeds its original budget')
    text = log.read_text()
    headers = list(re.finditer(capture.primary.footer.HEADER, text, re.M))
    require(len(headers) == len(process['evidence']['samples']) == 5, 'expected four warmups and one long request')
    frame = text[headers[-2].end():headers[-1].start()]
    windows = [tuple(map(int, match.groups())) for line in frame.splitlines()
               if (match := rank.WINDOW.fullmatch(line))]
    encoded = b''.join(struct.pack('<IB', *window) for window in windows)
    widths = [width for _, width in windows]
    require(windows and len(windows) == observed['windows']
            and replay.sha(encoded) == observed['window_sequence_sha256']
            and windows[0] == (sample['read_tokens'] - 1, 1), 'verifier sequence differs from captured evidence')
    data = trace.read_bytes()
    require(len(data) == observed['trace_bytes'] and replay.sha(data) == observed['trace_sha256'],
            'expert route bytes differ from captured evidence')
    return data, widths


def analyze(row, workload, stock, formats, conditions):
    eligible = conditions['eligible']
    selected, = (p for p in row['processes'] if p['routes']['workload'] == workload
                 and eligible == ('cpu_leaves' in p['routes']['replay']))
    data, widths = captured_windows(capture.ROOT / str(selected['index']), selected, row['budgets'])
    outputs = selected['evidence']['samples'][-1]['generated_tokens']
    by_k = prefix_work(data, widths, stock, formats)
    observed = selected['routes']['replay']['cases']['stock']['whole']
    require(by_k[10][0] == observed, 'top-10 replay does not reproduce original expert work')
    costs = {}
    if eligible:
        leaf = selected['routes']['replay']['cpu_leaves']
        costs = {(g['gu'], g['down'], g['nt']): (g['jobs'], sum(g['cpu_ns'].values()))
                 for g in leaf['formats']}
        require({key: jobs for key, (jobs, _) in costs.items()} == by_k[10][2], 'stock leaf bins differ')

    points = {}
    resident_stock_entries = by_k[10][1]['cpu_entries']
    expected_rows = sum(widths) * len(stock)
    for k, (work, resident, jobs) in by_k.items():
        kept = work['cpu_entries'] + resident['cpu_entries']
        require(kept == k * expected_rows and resident['cpu_entries'] <= resident_stock_entries,
                'replayed CPU and resident routes do not cover the selected ranks')
        points[k] = dict(**work, logical_weight_gb_s_at_70=work['logical_job_blob_bytes'] * 70 / outputs / 1e9,
                         resident_jobs=resident['cpu_jobs'], resident_entries=resident['cpu_entries'],
                         resident_tail_entries=resident_stock_entries - resident['cpu_entries'])
        if costs:
            if jobs.keys() <= costs.keys():
                time = sum(Fraction(count * costs[key][1], costs[key][0]) for key, count in jobs.items())
                points[k]['modeled_cpu_ms_per_output'] = float(time / (1_000_000 * outputs))
            else:
                points[k]['uncalibrated_bins'] = sorted(jobs.keys() - costs.keys())
    return dict(original_outputs=outputs, process_index=selected['index'], **conditions, points=points)


def main():
    require(sys.executable == bank.basis.reference.model.PYTHON and len(sys.argv) == 1,
            'use the pinned interpreter without arguments')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        capture.build.builder.guards.no_model_owners([])
        revision = capture.retained.basis.validation.git('rev-parse', 'HEAD').decode().strip()
        this = Path(__file__).resolve().relative_to(bank.P)
        require((bank.P / this).read_bytes() == capture.retained.basis.validation.git('show', f'{revision}:{this}'),
                'commit the top-k replay source before running')
        row = bank.previous.read(capture.ROOT / 'record.json')
        compact = capture.retained.basis.validation.committed(bank.RESULT, (capture.KEY,))
        ctx = capture.experiment()
        processes = row['processes']
        require(ctx.compact(row) == compact and not row['active'] and row['ownership_closed']
                and len(capture.ORDER) == len(processes)
                and all(p['postconditions_complete'] for p in processes),
                'require all four committed terminal captures')
        conditions = capture.decision(processes)['cpu_leaf_observation']
        require(ctx.pins(row['source_commit']) == row['sources'], 'historical capture inputs changed')
        native, identity = capture.diagnostic_build()
        require(row['native_build_sha256'] == identity and row['binary'] == native['binaries']['strata'],
                'the reviewed router build differs from the capture')
        ranking, manifest = Path(row['expert_ranking']), row['rank_manifest']
        require(bank.sha(ranking) == row['expert_ranking_sha256'] and bank.sha(manifest['path']) == manifest['sha256'],
                'captured stock placement or expert manifest changed')
        stock, formats = replay.expected_membership(ranking), replay.manifest_formats(manifest['path'])
        output = {name: analyze(row, name, stock, formats, conditions[name]) for name in capture.primary.WORKLOADS}
        print(json.dumps(dict(source_commit=revision, capture_sha256=bank.signature(compact),
            router_sources={path: native['source_files'][path] for path in ORDER_SOURCES},
            workloads=output), indent=2))


if __name__ == '__main__':
    main()
