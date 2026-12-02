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
WINDOWS = 4
SEGMENTS = 49
GDN_PREFIX = 'strata decode GDN commit: '
GDN_FIELDS = ('request', 'window', 'predecessor', 'kept', 'pos', 'state_only',
              'status', 'fields', 'submit', 'start', 'end', 'resolution_ns',
              'reader_status', 'reader_fields', 'reader_submit', 'reader_start',
              'reader_end', 'reader_resolution_ns')


def segment_values(line):
    pairs = [part.split('=', 1) for part in line[len(PREFIX):].split()]
    if any(len(pair) != 2 for pair in pairs) or tuple(pair[0] for pair in pairs) != FIELDS:
        raise ValueError('malformed verifier segment')
    return {name: int(value) for name, value in pairs}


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


def paired_envelopes(profile, control, request, *, width=4):
    """Bind four same-position wall samples before reporting device envelopes."""
    with profile.open() as stream:
        windows = summarize(stream, request)
        stream.seek(0)
        observed = checked_window_walls(stream, request, True, width)
    with control.open() as stream:
        wall = checked_window_walls(stream, request, False, width)
    if list(observed) != [sample['position'] for sample in windows]:
        raise ValueError('device and wall evidence use different positions')
    result = dict(windows=windows, profiled_window_ns=observed, wall_control_ns=wall,
                  local_overhead=compare_windows(observed, wall))
    if width != 4:
        result['width'] = width
    return result


def gdn_commit_transitions(lines, request, *, state_only):
    """Bind each predecessor commit to the completed segment reading its state."""
    segments, commits = [], []
    for line in lines:
        if line.startswith(PREFIX):
            segment = segment_values(line)
            if not segment['segment']:
                segments.append(segment)
        elif line.startswith(GDN_PREFIX):
            pairs = [part.split('=', 1) for part in line[len(GDN_PREFIX):].split()]
            if any(len(pair) != 2 for pair in pairs) or tuple(pair[0] for pair in pairs) != GDN_FIELDS:
                raise ValueError('malformed predecessor commit clocks')
            commits.append({key: int(value) for key, value in pairs})
    if len(commits) != WINDOWS or len(segments) != WINDOWS:
        raise ValueError('expected four completed commit-to-reader pairs')

    intervals = []
    previous_reader_end = 0
    for index, (commit, reader) in enumerate(zip(commits, segments, strict=True), start=9):
        key = (request, index, commit['pos'])
        if ((commit['request'], commit['window']) != (request, index)
                or key != (reader['request'], reader['window'], reader['pos'])
                or reader['qsa_interval'] != 4
                or commit['state_only'] != int(state_only)
                or commit['predecessor'] < 0 or not 1 <= commit['kept'] <= 4
                or commit['predecessor'] + commit['kept'] != commit['pos']):
            raise ValueError('unexpected request, mode or accepted-prefix extent')
        timestamp_fields = ('status', 'fields', 'submit', 'start', 'end', 'resolution_ns')
        if any(commit[f'reader_{field}'] != reader[field] for field in timestamp_fields):
            raise ValueError('the predecessor was joined to another reader')
        start, end = commit['start'], commit['end']
        resolution = commit['resolution_ns']
        if (commit['status'] or reader['status'] or commit['fields'] != 7 or reader['fields'] != 7
                or not 0 < start < end <= reader['start'] < reader['end']
                or start < previous_reader_end
                or not 0 < resolution == reader['resolution_ns'] <= min(end - start, reader['end'] - reader['start'])):
            raise ValueError('invalid device commit/reader envelope or timebase')
        sub, reader_sub = commit['submit'], reader['submit']
        residual = (max(0, end - max(start, reader_sub))
                    if 0 < sub <= start and sub <= reader_sub <= reader['start'] else None)
        intervals.append(dict(predecessor=commit['predecessor'], kept=commit['kept'], position=commit['pos'],
                              commit_ns=end - start, gap_ns=reader['start'] - end,
                              first_reader_segment_ns=reader['end'] - reader['start'],
                              commit_after_estimated_reader_submit_ns=residual))
        previous_reader_end = reader['end']
    return intervals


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

    transition_lines = []
    for i in range(WINDOWS):
        clock, pos = 1000 * (1 + i), 100 + i * 4
        reader_submit = clock - 20 if i else 0
        transition_lines.extend((
            f'{GDN_PREFIX}request=5 window={9 + i} predecessor={pos - 4} kept=4 pos={pos} '
            f'state_only=1 status=0 fields=7 submit={clock - 100} start={clock - 50} '
            f'end={clock + 10} resolution_ns=1 reader_status=0 reader_fields=7 reader_submit={reader_submit} '
            f'reader_start={clock + 30} reader_end={clock + 60} reader_resolution_ns=1',
            f'{PREFIX}request=5 window={9 + i} pos={pos} qsa_interval=4 segment=0 status=0 fields=7 '
            f'submit={reader_submit} start={clock + 30} end={clock + 60} resolution_ns=1 '
            'host_wait_ns=75 pool_callback_ns=0',
        ))
    intervals = gdn_commit_transitions(transition_lines, 5, state_only=True)
    if [item['commit_after_estimated_reader_submit_ns'] for item in intervals] != [None, 30, 30, 30]:
        raise ValueError('GDN submission timing eligibility')
    if any((item['commit_ns'], item['gap_ns'], item['first_reader_segment_ns']) != (60, 20, 30)
           for item in intervals):
        raise ValueError('GDN commit and reader interval accounting')
    for damaged in (transition_lines[:-1],
                    [transition_lines[0].replace('kept=4', 'kept=2'), *transition_lines[1:]],
                    [transition_lines[0].replace('reader_start=1030', 'reader_start=1031'), *transition_lines[1:]]):
        try:
            gdn_commit_transitions(damaged, 5, state_only=True)
        except ValueError:
            continue
        raise ValueError('unjoined GDN commit timestamp accepted')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-reader', action='store_true')
    parser.add_argument('profile', nargs='?', type=Path)
    parser.add_argument('control', nargs='?', type=Path)
    parser.add_argument('request', nargs='?', type=int)
    parser.add_argument('--width', type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    if args.check_reader and args.profile is None:
        check_reader()
        print('checked envelope, submit validity, gaps and damaged segment records')
    elif not args.check_reader and args.profile and args.control and args.request and args.request > 0:
        print(json.dumps(paired_envelopes(args.profile, args.control, args.request, width=args.width), indent=2))
    else:
        parser.error('use --check-reader or PROFILE CONTROL REQUEST')


if __name__ == '__main__':
    main()
