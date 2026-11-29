"""Attribute Level Zero module API intervals on a host-only PTI timeline."""

from request_profile_reader import MAX_EVENTS, nanoseconds, require, union_ns

MODULE_APIS = ('zeModuleCreate', 'zeModuleDynamicLink', 'zeKernelCreate')


def read_intervals(trace, pid, begin, end):
    events = trace['traceEvents']
    require(type(events) is list and 0 < len(events) <= MAX_EVENTS, 'bounded host trace required')
    spans = {name: [] for name in MODULE_APIS}
    host_count = 0
    for event in events:
        category = event.get('cat')
        require(category != 'gpu_op', 'device recording enabled in host-only trace')
        if category != 'cpu_op':
            continue
        require(event.get('pid') == pid and event.get('ph') == 'X',
                'foreign or incomplete Level Zero host call')
        host_count += 1
        name = event.get('name')
        if name in spans:
            start = nanoseconds(event['ts'])
            stop = start + nanoseconds(event['dur'])
            require(begin <= start <= stop <= end, 'module call outside owned native lifetime')
            spans[name].append((start, stop))
    require(spans['zeModuleCreate'] and union_ns(spans['zeModuleCreate']) > 0,
            'no timed module creation captured')
    return spans, host_count


def totals(spans):
    return {name: dict(calls=len(intervals), service_ns=sum(stop - start for start, stop in intervals),
                       interval_union_ns=union_ns(intervals))
            for name, intervals in spans.items()}


def partition(spans, begin, end, windows):
    """Classify whole calls; keep edge-crossing and clock-uncertain calls separate."""
    regions = {}
    previous = begin
    require(windows, 'at least one request window required')
    for i, (low, high, uncertainty) in enumerate(windows):
        require(0 <= uncertainty and previous < low - uncertainty
                and low + uncertainty < high - uncertainty
                and high + uncertainty < end, 'overlapping request/clock envelopes')
        regions['startup' if i == 0 else f'after_request_{i-1}'] = (previous, low - uncertainty)
        regions[f'request_{i}'] = (low + uncertainty, high - uncertainty)
        previous = high + uncertainty
    regions['after_last_request'] = (previous, end)
    partitions = {label: {name: [] for name in MODULE_APIS} for label in (*regions, 'boundary_uncertain')}
    for name, intervals in spans.items():
        for start, stop in intervals:
            label = next((label for label, (lo, hi) in regions.items() if lo <= start <= stop <= hi),
                         'boundary_uncertain')
            partitions[label][name].append((start, stop))
    return {label: totals(group) for label, group in partitions.items()}
