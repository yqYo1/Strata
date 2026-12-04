#!/usr/bin/env python3
"""Check device-only collection on the guarded ordinary compatibility graph."""

import argparse
import json
from pathlib import Path

from decode_window_trace import identifier, kind
from request_profile_reader import CLOCK, PTI_REVISION, load_json, nanoseconds, raw_bound, require


PRODUCE = 'StrataCompatWindowProduce'
CONSUME = 'StrataCompatWindowConsume'
PHASES = ('before-runtime', 'runtime-ready', 'captured', 'window-drained', 'before-exit')
PCI = '0:5:0:0'
COPY_BYTES = (257 + 2 * 17) * 4
MAX_EVENTS = 8192
MAX_TRACE_BYTES = 64 << 20


def operation(name):
    category = kind(name)
    if category == 'copy':
        require(name.endswith(f'[{COPY_BYTES}]'), 'unexpected guarded copy size')
        return 'copy'
    if category == 'barrier':
        return 'barrier'
    if category == 'kernel':
        matches = [part for part in (PRODUCE, CONSUME) if part in name]
        require(len(matches) == 1, 'unexpected or ambiguous graph kernel')
        return matches[0]
    raise ValueError('unexpected device operation in the fixture')


def summarize(events, receipt, *, included_kernel=None):
    """Match setup, inner replays and final replay using owned RAW gates.

    The fixture waits on its one in-order stream and checks each readback.
    Those dependencies give the repeated produce/consume/readback sequence.
    The calling supervisor still owns provider, process and session admission.
    """
    require(receipt['clock_domain'] == CLOCK and receipt['pti_revision'] == PTI_REVISION
            and receipt['unitrace_system_time'] == '1', 'pinned PTI RAW clock contract required')
    require(included_kernel in (None, PRODUCE, CONSUME), 'unknown fixture kernel filter')
    require(type(receipt['native_exit_code']) is int and receipt['native_exit_code'] == 0
            and receipt['ownership_closed'] is True and receipt['boot_unchanged'] is True
            and receipt['fresh_faults'] == [] and receipt['native_execution_complete'] is True
            and receipt['numerical_and_guard_check_passed'] is True, 'closed clean guarded fixture required')
    gates = receipt['clock_bounds']['phases']
    require(set(gates) == set(PHASES), 'exact drained fixture gates required')
    before, ready, captured, drained, retired = [raw_bound(gates[key]['raw_ns']) for key in PHASES]
    require(0 < before < ready < captured < drained < retired, 'unordered RAW fixture gates')
    require(type(events) is list and len(events) <= MAX_EVENTS
            and all(type(event) is dict for event in events), 'bounded device trace required')

    labels = {}
    for event in events:
        if event.get('ph') == 'M' and event.get('name') == 'process_name':
            pid = event.get('pid')
            label = event.get('args', {}).get('name')
            require(pid is not None and type(label) is str and labels.get(pid, label) == label,
                    'ambiguous trace process label')
            labels[pid] = label

    windows = ((ready, captured), (captured, drained), (drained, retired))
    commands = [[], [], []]
    ids = set()
    device_pids = set()
    barriers = 0
    for event in events:
        category = event.get('cat')
        require(not (category == 'cpu_op' and event.get('ph') == 'X'), 'host call logging is active')
        if category != 'gpu_op':
            continue
        require(event.get('ph') == 'X', 'complete GPU event required')
        pid = event.get('pid')
        label = labels.get(pid, '')
        require(label.startswith('DEVICE<') and f'] {PCI} #' in label, 'unexpected trace device')
        device_pids.add(pid)
        work_id = identifier(event.get('args', {}).get('id'))
        require(work_id not in ids, 'duplicate device instance identity')
        ids.add(work_id)
        begin = nanoseconds(event.get('ts'))
        end = begin + nanoseconds(event.get('dur'))
        name = event.get('name')
        require(type(name) is str and name, 'missing device operation name')
        role = operation(name)
        if role == 'barrier':
            require(before <= begin <= end <= retired, 'device barrier outside the guarded fixture')
            barriers += 1
            continue
        require(role == 'copy' or begin < end, 'nonpositive kernel interval')
        matches = [i for i, (lo, hi) in enumerate(windows) if lo <= begin < hi and end <= hi]
        require(len(matches) == 1, 'device command crosses a drained gate or lies outside the fixture')
        commands[matches[0]].append((begin, end, role))

    require(len(device_pids) == 1, 'one device trace process required')
    kernels = [role for role in (PRODUCE, CONSUME) if included_kernel is None or role == included_kernel]
    replay = [*kernels, 'copy']
    for events_in_window, expected in zip(commands, (['copy'], replay * 3, replay), strict=True):
        events_in_window.sort()
        require([role for _, _, role in events_in_window] == expected, 'unexpected replay operation order or count')
        require(all(left[1] <= right[0] for left, right in zip(events_in_window, events_in_window[1:])),
                'overlapping work on the guarded in-order stream')

    result = dict(graph_route='ordinary', attribution='device IDs and owned drained RAW gates',
                  kernels=4 * len(kernels), copies=5, inner_replays=3, final_replays=1,
                  host_calls=0, device_barriers=barriers, unique_replay_and_copy_instances=len(ids) - barriers,
                  model_coverage_qualified=False, observer_overhead_qualified=False)
    if included_kernel is not None:
        result['included_kernel'] = included_kernel
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(all(path.stat().st_size <= MAX_TRACE_BYTES for path in (args.trace, args.receipt)),
            'fixture trace or receipt exceeds its budget')
    result = summarize(load_json(args.trace)['traceEvents'], load_json(args.receipt))
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
