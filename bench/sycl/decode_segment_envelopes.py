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
EXPERT_PREFIX = 'strata decode expert layer: '
EXPERT_FIELDS = ('request', 'window', 'pos', 'layer', 'ready_to_next_ns', 'pool_callback_ns',
                 'copy_submit_ns', 'copy_retirement_ns', 'copied_blobs', 'copied_bytes', 'route_fingerprint',
                 'staged_expert', 'staged_rows', 'resident_ready_at_pool_return')
WINDOWS = 4
SEGMENTS = 49


def segment_values(line):
    pairs = [part.split('=', 1) for part in line[len(PREFIX):].split()]
    if any(len(pair) != 2 for pair in pairs) or tuple(pair[0] for pair in pairs) != FIELDS:
        raise ValueError('malformed verifier segment')
    return {name: int(value) for name, value in pairs}


def summarize(lines, request, *, expert_layer=None):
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
        if expert_layer is not None and segment == expert_layer + 1:
            current['expert_layer_next_graph'] = dict(
                layer=expert_layer, graph_ns=end - start, since_previous_end_ns=end - previous_end)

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


def expert_layer_samples(lines, request, layer, walls):
    samples = []
    for line in lines:
        if not line.startswith(EXPERT_PREFIX):
            continue
        pairs = [part.split('=', 1) for part in line[len(EXPERT_PREFIX):].split()]
        if any(len(pair) != 2 for pair in pairs) or tuple(pair[0] for pair in pairs) != EXPERT_FIELDS:
            raise ValueError('malformed expert layer sample')
        sample = {name: int(value) for name, value in pairs}
        position = sample['pos']
        joined, pool, submit, drain = (sample[name] for name in ('ready_to_next_ns', 'pool_callback_ns',
                                                                'copy_submit_ns', 'copy_retirement_ns'))
        blobs, copied = sample['copied_blobs'], sample['copied_bytes']
        expert, rows = sample['staged_expert'], sample['staged_rows']
        valid_copy = ((blobs, copied, expert, rows, submit) == (0, 0, -1, 0, 0)
                      or (blobs == 1 and copied > 0 and 0 <= expert < 512 and 2 <= rows <= 4 and 0 < submit <= pool))
        if ((sample['request'], sample['window'], sample['layer']) != (request, 9 + len(samples), layer)
                or position not in walls or not 0 < pool <= pool + drain <= joined <= walls[position]
                or not valid_copy or not 0 <= sample['route_fingerprint'] < 1 << 64
                or sample['resident_ready_at_pool_return'] not in (0, 1)):
            raise ValueError('invalid expert layer timing or copy evidence')
        samples.append(sample)
    if len(samples) != WINDOWS or [sample['pos'] for sample in samples] != list(walls):
        raise ValueError('expert layer samples do not match the four timed windows')
    return samples


def paired_envelopes(profile, control, request, *, width=4, expert_layer=None):
    """Bind four same-position wall samples before reporting device envelopes."""
    with profile.open() as stream:
        windows = summarize(stream, request, expert_layer=expert_layer)
        stream.seek(0)
        observed = checked_window_walls(stream, request, True, width)
        if expert_layer is not None:
            stream.seek(0)
            device_experts = expert_layer_samples(stream, request, expert_layer, observed)
    with control.open() as stream:
        wall = checked_window_walls(stream, request, False, width)
        if expert_layer is not None:
            stream.seek(0)
            wall_experts = expert_layer_samples(stream, request, expert_layer, wall)
    if list(observed) != [sample['position'] for sample in windows]:
        raise ValueError('device and wall evidence use different positions')
    result = dict(windows=windows, profiled_window_ns=observed, wall_control_ns=wall,
                  local_overhead=compare_windows(observed, wall))
    if expert_layer is not None:
        work_fields = ('pos', 'copied_blobs', 'copied_bytes', 'route_fingerprint', 'staged_expert', 'staged_rows')
        for device, control_sample in zip(device_experts, wall_experts, strict=True):
            if any(device[field] != control_sample[field] for field in work_fields):
                raise ValueError('expert layer copy work differs across observer arms')
        result['expert_layer'] = dict(device=device_experts, wall=wall_experts)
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
    selected = dict(layer=17, graph_ns=4, since_previous_end_ns=10)
    if any(window['expert_layer_next_graph'] != selected for window in summarize(good, 5, expert_layer=17)):
        raise ValueError('expert layer was paired with the wrong device graph')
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
    expert = [f'{EXPERT_PREFIX}request=5 window={9+i} pos={90+i} layer=17 ready_to_next_ns=100 '
              'pool_callback_ns=60 copy_submit_ns=20 copy_retirement_ns=10 copied_blobs=1 copied_bytes=2329600 '
              'route_fingerprint=3 staged_expert=289 staged_rows=2 resident_ready_at_pool_return=1'
              for i in range(WINDOWS)]
    if len(expert_layer_samples(expert, 5, 17, expected)) != WINDOWS:
        raise ValueError('missing expert layer samples')
    no_copy = [line.replace('copy_submit_ns=20', 'copy_submit_ns=0')
               .replace('copied_blobs=1 copied_bytes=2329600', 'copied_blobs=0 copied_bytes=0')
               .replace('staged_expert=289 staged_rows=2', 'staged_expert=-1 staged_rows=0') for line in expert]
    if any(sample['copy_submit_ns'] for sample in expert_layer_samples(no_copy, 5, 17, expected)):
        raise ValueError('unexpected copy time in the zero-copy samples')
    for malformed in (expert[:-1], [*expert[:-1], expert[-1].replace('copied_blobs=1', 'copied_blobs=0')],
                      [*expert[:-1], expert[-1].replace('ready_to_next_ns=100', 'ready_to_next_ns=65')],
                      [*expert[:-1], expert[-1].replace('copy_submit_ns=20', 'copy_submit_ns=61')],
                      [*no_copy[:-1], no_copy[-1].replace('copy_submit_ns=0', 'copy_submit_ns=1')]):
        try:
            expert_layer_samples(malformed, 5, 17, expected)
        except ValueError:
            continue
        raise ValueError('invalid expert layer accounting accepted')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-reader', action='store_true')
    parser.add_argument('profile', nargs='?', type=Path)
    parser.add_argument('control', nargs='?', type=Path)
    parser.add_argument('request', nargs='?', type=int)
    parser.add_argument('--width', type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument('--expert-layer', type=int)
    args = parser.parse_args()
    if args.expert_layer is not None and (args.width != 4 or not 0 <= args.expert_layer < SEGMENTS - 1):
        parser.error('--expert-layer needs width four and a layer from 0 to 47')
    if args.check_reader and args.profile is None:
        check_reader()
        print('checked envelope, submit validity, gaps and damaged segment records')
    elif not args.check_reader and args.profile and args.control and args.request and args.request > 0:
        print(json.dumps(paired_envelopes(args.profile, args.control, args.request, width=args.width,
                                          expert_layer=args.expert_layer), indent=2))
    else:
        parser.error('use --check-reader or PROFILE CONTROL REQUEST')


if __name__ == '__main__':
    main()
