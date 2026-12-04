"""Reduce an eligible DFlash2 device trace inside its guarded client decode window."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_device_observer as observer
from decode_window_trace import identifier, kind
from request_profile_reader import MAX_EVENTS, PTI_REVISION, load_json, nanoseconds, raw_bound, require, union_ns


TOP = 12
COPY_SIZE = re.compile(r'(?:\(([A-Z0-9]+)\))?\[(\d+)\]$')


def reduce_window(events, *, capture_begin, capture_end, begin, end):
    require(capture_begin <= begin < end <= capture_end, 'guarded window must lie inside owned capture')
    require(type(events) is list and len(events) <= MAX_EVENTS, 'bounded Chrome event list required')
    labels = {}
    for event in events:
        require(type(event) is dict, 'trace event object required')
        if event.get('ph') == 'M' and event.get('name') == 'process_name':
            pid, label = event.get('pid'), event.get('args', {}).get('name')
            require(type(pid) is int and type(label) is str and labels.get(pid, label) == label,
                    'ambiguous trace process label')
            labels[pid] = label

    ids, lanes = set(), set()
    spans, names = defaultdict(list), defaultdict(lambda: [0, 0])
    counts, boundary = Counter(), Counter()
    contained_bytes, boundary_bytes = Counter(), Counter()
    outside = 0
    for event in events:
        tag, phase = event.get('cat'), event.get('ph')
        require(not (tag == 'cpu_op' and phase == 'X'), 'host callback output in a device-only capture')
        if tag != 'gpu_op':
            continue
        name, pid = event.get('name'), event.get('pid')
        device = labels.get(pid, '')
        require(phase == 'X' and type(name) is str and name and device.startswith('DEVICE<')
                and '] 0:5:0:0 #' in device, 'unexpected device event or PCI lane')
        work_id = identifier(event.get('args', {}).get('id'))
        require(work_id not in ids, 'duplicate device instance identity')
        ids.add(work_id)
        lanes.add(pid)
        low = nanoseconds(event.get('ts'))
        high = low + nanoseconds(event.get('dur'))
        require(capture_begin <= low <= high <= capture_end, 'GPU event outside owned capture')
        if high <= begin or low >= end:
            outside += 1
            continue

        operation = kind(name)
        require(operation != 'kernel' or low < high, 'nonpositive recorded kernel service')
        clipped = max(begin, low), min(end, high)
        spans[operation].append(clipped)
        counts[operation] += 1
        crossing = low < begin or high > end
        if crossing:
            boundary[operation] += 1
        if operation in ('copy', 'fill'):
            payload = COPY_SIZE.search(name)
            require(payload is not None, 'missing requested copy/fill payload')
            key = operation + '/' + (payload[1] or 'unspecified')
            target = boundary_bytes if crossing else contained_bytes
            target[key] += int(payload[2])
        if operation == 'kernel':
            normalized = name.split('[SIMD', 1)[0]
            names[normalized][0] += 1
            names[normalized][1] += clipped[1] - clipped[0]

    require(len(lanes) == 1 and counts['kernel'] > 0 and len(ids) == outside + sum(counts.values()),
            'single-device event inventory does not conserve')
    all_spans = [interval for group in spans.values() for interval in group]
    observed = union_ns(all_spans)
    wall = end - begin
    require(0 < observed <= wall, 'invalid observed GPU interval union')
    kernels = union_ns(spans['kernel'])
    copies = union_ns(spans['copy'])
    overlap = kernels + copies - union_ns(spans['kernel'] + spans['copy'])
    top = sorted(names.items(), key=lambda item: (-item[1][1], item[0]))[:TOP]
    return dict(window_ns=wall, observed_GPU_union_ns=observed, observed_kernel_union_ns=kernels,
                observed_copy_union_ns=copies, observed_copy_kernel_overlap_ns=overlap,
                time_outside_observed_GPU_intervals_ns=wall - observed,
                whole_capture_GPU_events=len(ids), window_GPU_events=dict(counts), outside_window_events=outside,
                boundary_crossing_events=dict(boundary), contained_requested_payload_bytes=dict(contained_bytes),
                crossing_requested_payload_bytes=dict(boundary_bytes),
                top_kernels=[dict(name=name[:512], name_sha256=hashlib.sha256(name.encode()).hexdigest(),
                                  calls=count, clipped_service_ns=service)
                             for name, (count, service) in top],
                limits='Coverage is the recorded events in the guarded client window. '
                       'Service sums may overlap. Requested payload and event gaps do not measure '
                       'physical bus traffic, device idle or resource saturation.')


def qualified_capture(commit):
    bank = observer.bank
    git = observer.basis.validation.git
    path = bank.RESULT.relative_to(bank.P).as_posix()
    require(re.fullmatch('[0-9a-f]{40}', commit), 'exact capture commit required')
    capture = json.loads(git('show', f'{commit}:{path}'))[observer.KEY]
    require(capture['stage'] == 'closed' and capture['passed'] and capture['complete']
            and capture['ownership_closed'] and not capture['active']
            and capture['device_observer_control']['pti_revision'] == PTI_REVISION,
            'closed device observer bracket required')
    for relative in (observer.THIS, 'tools/sycl/profile_cache_map_decode.py'):
        require((bank.P / relative).read_bytes() == git('show', capture['source_commit'] + ':' + relative),
                'capture decision or window source changed')
    verdict = observer.decision(capture['processes'])
    require(verdict == capture['decision'] and verdict['trace_reduction_eligible'],
            'original matched-work and overhead decision must admit attribution')
    traced = capture['processes'][1]
    trace = traced['device_trace']
    trace_path = Path(trace['path'])
    require(trace_path.resolve().parent == (Path(capture['plans'][1]['root']) / 'trace').resolve()
            and trace_path.stat().st_size == trace['bytes'] <= capture['budgets']['file_cap']
            and bank.sha(trace_path) == trace['sha256'], 'actual trace differs from the closed capture')
    clocks = traced['profile_clocks']
    window = verdict['device_window']
    summary = reduce_window(load_json(trace_path)['traceEvents'],
        capture_begin=raw_bound(clocks[0]['raw_before_ns']), capture_end=raw_bound(clocks[-1]['raw_after_ns']),
        begin=raw_bound(window['begin_ns']), end=raw_bound(window['end_ns']))
    return dict(capture_commit=commit, source_commit=capture['native_source_commit'],
                binary_sha256=capture['binary']['sha256'], trace_sha256=trace['sha256'],
                observer_ratios=verdict['observed_over_clean'], window=window, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_commit', help='Full commit of the closed overhead comparison')
    args = parser.parse_args()
    bank = observer.bank
    relative = Path(__file__).resolve().relative_to(bank.P).as_posix()
    git = observer.basis.validation.git
    reducer_source = git('rev-parse', 'HEAD').decode().strip()
    for name in (relative, 'tools/sycl/decode_window_trace.py', 'tools/sycl/request_profile_reader.py'):
        require((bank.P / name).read_bytes() == git('show', reducer_source + ':' + name),
                'commit exact reducer source and helpers first')
    result = qualified_capture(args.capture_commit)
    result['reducer_source_commit'] = reducer_source
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
