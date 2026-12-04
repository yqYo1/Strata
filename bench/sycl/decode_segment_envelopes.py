"""Read verifier graph envelopes with separate validity for estimated submit clocks."""

import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from decode_segment_clocks import compare_windows, layer_kind, window_walls

PREFIX = 'strata decode segment: '
FIELDS = ('request', 'window', 'pos', 'qsa_interval', 'segment', 'status', 'fields',
          'submit', 'start', 'end', 'resolution_ns', 'host_wait_ns', 'pool_callback_ns')
RESIDENT_PREFIX = 'strata decode resident: '
RESIDENT_FIELDS = ('request', 'window', 'pos', 'layer', 'status', 'fields',
                   'start', 'end', 'resolution_ns', 'at_pool_return')
POOL_RETURN = ('unsubmitted', 'pending', 'ready')
WINDOWS = 4
SEGMENTS = 49


def clock_values(line, prefix, fields):
    pairs = [part.split('=', 1) for part in line[len(prefix):].split()]
    if any(len(pair) != 2 for pair in pairs) or tuple(pair[0] for pair in pairs) != fields:
        raise ValueError('malformed verifier clock: ' + prefix)
    return {name: int(value) for name, value in pairs}


def segment_values(line):
    return clock_values(line, PREFIX, FIELDS)


def summarize(lines, request):
    result = []
    previous_end = 0
    count = 0
    for line in lines:
        if not line.startswith(PREFIX):
            continue
        sample = segment_values(line)
        window, segment = divmod(count, SEGMENTS)
        if window >= WINDOWS or (sample['request'], sample['window'], sample['segment']) != (
                request, 9 + window, segment):
            raise ValueError('missing, repeated, foreign or out-of-order verifier segment')
        submit, start, end = (sample[name] for name in ('submit', 'start', 'end'))
        if (sample['status'] or sample['fields'] != 7 or sample['qsa_interval'] != 4 or
                not 0 < start < end or start < previous_end or
                not 0 < sample['resolution_ns'] <= end - start or
                min(submit, sample['host_wait_ns'], sample['pool_callback_ns'], sample['pos']) < 0):
            raise ValueError('incomplete or invalid verifier start/end evidence')
        if segment == 0:
            if result and sample['pos'] <= result[-1]['position']:
                raise ValueError('sampled position did not advance')
            result.append(dict(position=sample['pos'], first_graph_start_ns=start,
                               boundaries={}, submit_clock_exceptions=[]))
        current = result[-1]
        if sample['pos'] != current['position'] or (segment == SEGMENTS - 1 and sample['pool_callback_ns']):
            raise ValueError('segment position or final callback differs')

        previous = layer_kind(segment - 1) if segment else 'input'
        following = layer_kind(segment) if segment < SEGMENTS - 1 else 'head'
        bucket = current['boundaries'].setdefault(f'{previous}_to_{following}', dict(
            segments=0, graph_ns=0, inter_graph_ns=0, queue_delay_sum_ns=0,
            queue_delay_samples=0, host_wait_ns=0, pool_callback_ns=0))
        bucket['segments'] += 1
        bucket['graph_ns'] += end - start
        if segment:
            bucket['inter_graph_ns'] += start - previous_end
        if 0 < submit <= start:
            bucket['queue_delay_sum_ns'] += start - submit
            bucket['queue_delay_samples'] += 1
        else:
            current['submit_clock_exceptions'].append(dict(segment=segment, submit=submit, start=start))
        for field in ('host_wait_ns', 'pool_callback_ns'):
            bucket[field] += sample[field]
        previous_end = end
        count += 1

        if segment == SEGMENTS - 1:
            boundaries = current['boundaries'].values()
            current['graph_ns'] = sum(bucket['graph_ns'] for bucket in boundaries)
            current['inter_graph_ns'] = sum(bucket['inter_graph_ns'] for bucket in boundaries)
            current['span_ns'] = end - current.pop('first_graph_start_ns')
            if current['span_ns'] != current['graph_ns'] + current['inter_graph_ns']:
                raise ValueError('the layer graph intervals do not account for the sampled span')
            eligible = sum(bucket['queue_delay_samples'] for bucket in boundaries)
            current['queue_delay_samples'] = eligible
            current['queue_delay_ns'] = (sum(bucket['queue_delay_sum_ns'] for bucket in boundaries)
                                         if eligible == SEGMENTS else None)
    if count != WINDOWS * SEGMENTS:
        raise ValueError(f'expected 196 completed verifier segments, got {count}')
    return result


def resident_gaps(lines, request, windows):
    """Split the conserved device gaps, keeping the host readiness counts separate."""
    layer_graphs, resident = [], []
    for line in lines:
        if line.startswith(PREFIX):
            layer_graphs.append(segment_values(line))
        elif line.startswith(RESIDENT_PREFIX):
            resident.append(clock_values(line, RESIDENT_PREFIX, RESIDENT_FIELDS))
    if len(layer_graphs) != WINDOWS * SEGMENTS or len(resident) != WINDOWS * (SEGMENTS - 1):
        raise ValueError('require one completed resident graph per sampled layer')
    per_window = []
    for index, window in enumerate(windows):
        buckets = {}
        for layer in range(SEGMENTS - 1):
            current, following = layer_graphs[index * SEGMENTS + layer:index * SEGMENTS + layer + 2]
            row = resident[index * (SEGMENTS - 1) + layer]
            begin, end = row['start'], row['end']
            if ((row['request'], row['window'], row['pos'], row['layer']) !=
                    (request, 9 + index, window['position'], layer) or row['status'] or row['fields'] != 7
                    or not current['end'] <= begin < end <= following['start']
                    or not 0 < row['resolution_ns'] <= end - begin
                    or row['resolution_ns'] != current['resolution_ns']
                    or row['resolution_ns'] != following['resolution_ns']
                    or not 0 <= row['at_pool_return'] < len(POOL_RETURN)):
                raise ValueError('resident completion is missing or outside its ordered layer gap')
            bucket = buckets.setdefault(layer_kind(layer), dict(
                before_resident_ns=0, resident_graph_ns=0, after_resident_ns=0,
                at_pool_return=dict.fromkeys(POOL_RETURN, 0)))
            bucket['before_resident_ns'] += begin - current['end']
            bucket['resident_graph_ns'] += end - begin
            bucket['after_resident_ns'] += following['start'] - end
            bucket['at_pool_return'][POOL_RETURN[row['at_pool_return']]] += 1
        total = sum(b[key] for b in buckets.values()
                    for key in ('before_resident_ns', 'resident_graph_ns', 'after_resident_ns'))
        if total != window['inter_graph_ns']:
            raise ValueError('resident intervals do not account for the sampled layer gaps')
        per_window.append(dict(position=window['position'], by_layer_kind=buckets))
    return per_window


def checked_window_walls(lines, request, device, width):
    if width == 4:
        return window_walls(lines, request, device)

    def without_width_field():
        for line in lines:
            if line.startswith('strata decode sample: '):
                line, separator, executed = line.rstrip().rpartition(' width=')
                if not separator or executed != str(width):
                    raise ValueError('sampled verifier width differs')
            yield line

    return window_walls(without_width_field(), request, device)


def paired_envelopes(profile, control, request, *, width=4, resident=False):
    """Bind four same-position wall samples before reporting device envelopes."""
    if resident and width != 4:
        raise ValueError('resident observations require width four')
    with profile.open() as stream:
        windows = summarize(stream, request)
        stream.seek(0)
        observed = checked_window_walls(stream, request, True, width)
        if resident:
            stream.seek(0)
            gaps = resident_gaps(stream, request, windows)
    with control.open() as stream:
        wall = checked_window_walls(stream, request, False, width)
        if resident:
            stream.seek(0)
            if any(line.startswith(RESIDENT_PREFIX) for line in stream):
                raise ValueError('resident observations in the wall-only control')
    if list(observed) != [sample['position'] for sample in windows]:
        raise ValueError('device and wall evidence use different positions')
    result = dict(windows=windows, profiled_window_ns=observed, wall_control_ns=wall,
                  local_overhead=compare_windows(observed, wall))
    if resident:
        result['resident_gaps'] = gaps
    if width != 4:
        result['width'] = width
    return result


def check_reader():
    lines = []
    for i in range(WINDOWS * SEGMENTS):
        window, segment = divmod(i, SEGMENTS)
        submit = 3 + 10 * i if segment == 1 else 0 if segment == 2 else 1 + 10 * i
        lines.append(f'{PREFIX}request=5 window={9 + window} pos={90 + window} qsa_interval=4 '
                     f'segment={segment} status=0 fields=7 submit={submit} start={2 + 10 * i} '
                     f'end={6 + 10 * i} resolution_ns=1 host_wait_ns=7 '
                     f'pool_callback_ns={0 if segment == SEGMENTS - 1 else 3}')
    for window in summarize(lines, 5):
        if (window['graph_ns'], window['inter_graph_ns'], window['span_ns'], window['queue_delay_samples'],
                window['queue_delay_ns'], [row['segment'] for row in window['submit_clock_exceptions']]) != (
                    196, 288, 484, 47, None, [1, 2]):
            raise ValueError('envelope, gap or invalid submit accounting')
    good = [line.replace(f"submit={segment_values(line)['submit']} ", f'submit={1 + i * 10} ', 1)
            for i, line in enumerate(lines)]
    if any(window['queue_delay_ns'] != SEGMENTS for window in summarize(good, 5)):
        raise ValueError('valid submit coverage did not qualify')
    for damaged in (lines[:-1], [lines[0].replace('end=6', 'end=1'), *lines[1:]],
                    [lines[0].replace('fields=7', 'fields=3'), *lines[1:]],
                    [lines[0].replace('status=0', 'status=1'), *lines[1:]],
                    [lines[0], lines[1].replace('segment=1', 'segment=0'), *lines[2:]]):
        try:
            summarize(damaged, 5)
        except ValueError:
            continue
        raise ValueError('damaged start/end evidence passed')
    legacy = [f'strata decode sample: request=5 window={9+i} pos={90+i} device=0 wall_ns=1000'
              for i in range(WINDOWS)]
    expected = checked_window_walls(legacy, 5, False, 4)
    narrow = [line + ' width=2' for line in legacy]
    if checked_window_walls(narrow, 5, False, 2) != expected:
        raise ValueError('narrow sample timing differs')
    for malformed in (legacy, [*narrow[:-1], legacy[-1] + ' width=1']):
        try:
            checked_window_walls(malformed, 5, False, 2)
        except ValueError:
            continue
        raise ValueError('missing or mixed executed width accepted')

    resident = []
    for i in range(WINDOWS * SEGMENTS):
        window, layer = divmod(i, SEGMENTS)
        if layer < SEGMENTS - 1:
            resident.append(f'{RESIDENT_PREFIX}request=5 window={9 + window} pos={90 + window} layer={layer} '
                            f'status=0 fields=7 start={7 + 10 * i} end={10 + 10 * i} resolution_ns=1 '
                            f'at_pool_return={layer % len(POOL_RETURN)}')
    windows = summarize(lines, 5)
    for window in resident_gaps([*lines, *resident], 5, windows):
        for kind, count in (('gdn', 36), ('qsa', 12)):
            row = window['by_layer_kind'][kind]
            if (row['before_resident_ns'], row['resident_graph_ns'], row['after_resident_ns'],
                    sum(row['at_pool_return'].values())) != (count, 3 * count, 2 * count, count):
                raise ValueError('resident intervals or readiness count differ')
    for damaged in (resident[:-1], [resident[0], *resident[:-1]],
                    [resident[0].replace('end=10', 'end=13'), *resident[1:]],
                    [resident[0].replace('at_pool_return=0', 'at_pool_return=3'), *resident[1:]]):
        try:
            resident_gaps([*lines, *damaged], 5, windows)
        except ValueError:
            continue
        raise ValueError('damaged resident graph evidence passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-reader', action='store_true')
    parser.add_argument('profile', nargs='?', type=Path)
    parser.add_argument('control', nargs='?', type=Path)
    parser.add_argument('request', nargs='?', type=int)
    parser.add_argument('--width', type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument('--resident', action='store_true')
    args = parser.parse_args()
    if args.check_reader and args.profile is None:
        check_reader()
        print('checked envelope, submit validity, gaps and damaged segment records')
    elif not args.check_reader and args.profile and args.control and args.request and args.request > 0:
        print(json.dumps(paired_envelopes(args.profile, args.control, args.request,
                                         width=args.width, resident=args.resident), indent=2))
    else:
        parser.error('use --check-reader or PROFILE CONTROL REQUEST')


if __name__ == '__main__':
    main()
