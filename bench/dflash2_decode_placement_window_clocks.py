"""Locate width-four verifier costs after the decode placement transition."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import decode_segment_envelopes as envelope
import dflash2_decode_layer_placement_speed as placement


primary, bank, require, validation = (
    placement.primary, placement.bank, placement.require, placement.validation)
continuation = primary.continuation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_placement_window_clocks_v2'
ROOT = bank.B / KEY.replace('_', '-')
WORKLOAD = 'regular-code'
REQUEST = 5
ORDER = ('stock-wall', 'stock-device', 'blend-device', 'blend-wall')
SELECTOR = 'STRATA_SYCL_DECODE_SEGMENT_CLOCK_REQUEST'
SAMPLE_PREFIX = 'strata decode sample: '
LIMIT = 1.10
WORK_FIELDS = ('request_sha256', 'output_sha256', 'reasoning_sha256', 'read_tokens', 'reused_tokens',
               'generated_tokens', 'drafts_accepted', 'drafts_offered')
ROUTE_FIELDS = (*placement.PREFILL, 'expert_work', 'verify_windows', 'verified_rows', 'windows_by_width')
PLAN = dict(order=list(ORDER), workload=WORKLOAD, input_case=continuation.INPUT_CASE,
    scope='Use the unchanged half-budget placement executable and the original four warmups and 96K thinking '
          'code request. Sample four width-four windows in request five. Keep a wall/device overhead bracket '
          'within each placement. Omit the unrelated subsequent prose request from this attribution run.',
    evidence='Require the executed code body, placement, native copy/work counts and four ordered windows. '
             'For blend, bind samples to positions after the completed install and before restore. Require '
             'same clean work and same wall/device positions within each placement. Both local and full-decode '
             'overhead ratios must stay within a factor of 1.10.',
    limits='Graph elapsed time, gaps, host waits and pool time are overlapping views. Summarize each placement '
           'separately. If output paths differ, comparing their four window costs is conditional on those paths. '
           'No hardware saturation, fixed-work speed or route adoption follows.',
    stop='Stop on the first source, ownership, route, placement, clock footprint or validation failure. '
         'Preserve overhead or work-matching failures in the decision.')


def workload_sample(samples):
    sample, = (row for row in samples if row.get('workload') == WORKLOAD)
    return sample


def work_identity(sample, route):
    return bank.signature({
        'request': {key: sample[key] for key in WORK_FIELDS},
        'route': {key: route[key] for key in ROUTE_FIELDS},
    })


def baseline():
    trial = placement.budget_baseline()
    clean = validation.committed(bank.RESULT, (placement.BUDGET_KEY,))
    require(placement.build.grouped.wait.retained.closed(clean, 'closed')
            and tuple(row['arm'] for row in clean['processes']) == placement.ORDER
            and clean['decision'] == placement.decision(clean['processes'], budget=True)
            and all(trial[key] == clean[key] for key in ('binary', 'native_source_commit', 'native_build_sha256',
                                                        'placement_validation_sha256', 'archived_requests')),
            'require the completed original speed experiment on the exact executable and code body')
    references = {'stock': set(), 'blend': set()}
    for process in clean['processes']:
        route = process['routes'][WORKLOAD]
        require(route['windows_by_width'][3] >= 12, 'insufficient clean width-four windows')
        references[process['arm']].add(work_identity(workload_sample(process['evidence']['samples']), route))
    return dict(trial, clean_speed_sha256=bank.signature(clean),
                clean_code_work={arm: sorted(values) for arm, values in references.items()})


def environment(row, plan):
    require(plan['arm'] in ORDER, 'unexpected placement clock arm')
    profile, observer = plan['arm'].split('-')
    env = placement.environment(row, dict(plan, arm=profile), budget=True)
    require(not any(key in env for key in (SELECTOR, 'STRATA_DECODE_TIMING',
                                           'STRATA_SYCL_DECODE_SERVICE_PROFILE')),
            'unexpected inherited decode observer')
    env[SELECTOR] = f'wall:{REQUEST}' if observer == 'wall' else str(REQUEST)
    return env


def code_frame(text, samples):
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    require(tuple(sample.get('workload') for sample in samples) == (None,) * (REQUEST - 1) + (WORKLOAD,)
            and len(headers) == len(samples), 'require the code request after four completed warmups')
    start, end = headers[-2].end(), headers[-1].start()
    outside, frame = text[:start] + text[end:], text[start:end]
    require(not any(marker in outside for marker in (SAMPLE_PREFIX, envelope.PREFIX,
                'strata decode placement:', 'strata decode placement prepare:'))
            and 'decode phase profile inactive' not in text
            and 'strata decode segment clocks: invalid' not in text,
            'clock or placement work outside the code request')
    return frame


def observe(frame, sample, profile, device, geometry):
    events = list(placement.EVENT.finditer(frame))
    preparations = placement.checked.PREPARE.findall(frame)
    require(len(events) == frame.count('strata decode placement:')
            and len(preparations) == frame.count('strata decode placement prepare:'),
            'incomplete placement records')
    lines = frame.splitlines()
    walls = envelope.checked_window_walls(lines, REQUEST, device, 4)
    prompt_position = sample['read_tokens'] - 1
    require(all(prompt_position <= p < prompt_position + sample['generated_tokens'] for p in walls),
            'clock windows lie outside the emitted code continuation')
    if profile == 'blend':
        require(len(events) == 2 and len(preparations) == 1, 'missing placement install or restore')
        install, restore = events
        (emitted, slots, prepared, preparation_ms), = preparations
        before, after = (int(event[2]) for event in events)
        times = [int(event[5]) for event in events]
        durations = [float(event[6]) for event in events]
        finished = [begin + round(ms * 1e6) for begin, ms in zip(times, durations, strict=True)]
        preparation_ms = float(preparation_ms)
        start, end = (sample['client_interval'][key]
                      for key in ('first_output_monotonic_ns', 'request_end_monotonic_ns'))
        require(install[1] == 'blend' and restore[1] == 'stock'
                and 32 <= before <= 35 and before < after == sample['generated_tokens']
                and int(emitted) == before and int(slots) == geometry[0]
                and start < int(prepared) < times[0] < times[1] < end
                and int(prepared) + round(preparation_ms * 1e6) <= times[0] + 500
                and finished[0] <= times[1] + 500 and finished[1] <= end + 500
                and all((int(event[3]), int(event[4])) == geometry for event in events)
                and preparation_ms > 0 and min(durations) > 0
                and preparation_ms + sum(durations) < sample['decode_ms']
                and all(p >= prompt_position + before for p in walls)
                and all(install.end() <= marker.start() < restore.start()
                        for marker in re.finditer(re.escape(SAMPLE_PREFIX) + '|' + re.escape(envelope.PREFIX), frame)),
                'sampled windows do not follow the completed placement switch')
    else:
        require(not events and not preparations, 'stock clock control switched placement')
    observation = dict(positions=list(walls), wall_ns=list(walls.values()))
    if device:
        windows = envelope.summarize(lines, REQUEST)
        require([window['position'] for window in windows] == list(walls),
                'device and wall records use different verifier positions')
        observation['device_windows'] = windows
    return [dict(profile=event[1], emitted=int(event[2])) for event in events], observation


def routes(text, samples, arm):
    row = bank.previous.read(ROOT / 'record.json')
    profile, observer = arm.split('-')
    report = primary.routes(text, samples, 'dflash2', workloads=(WORKLOAD,))
    route = report[WORKLOAD]
    sample = workload_sample(samples)
    require(all(sample[key] == value for key, value in row['archived_requests'][WORKLOAD].items()),
            'the executed native code body changed')
    frame = code_frame(text, samples)
    route.update(placement.checked.verification_work(
        frame, sample['generated_tokens'], sample['drafts_accepted'], sample['drafts_offered']))
    route['transitions'], route['graph_observation'] = observe(
        frame, sample, profile, observer == 'device', tuple(row['transition_geometry']))
    route['work_identity'] = identity = work_identity(sample, route)
    route['matches_clean_work'] = identity in row['clean_code_work'][profile]
    return report


def decision(processes):
    require(tuple(process['arm'] for process in processes) == ORDER
            and len({(process['native_identity']['pid'], process['native_identity']['start_ticks'])
                     for process in processes}) == len(ORDER)
            and all(process['passed'] and process['complete'] and process['ownership_closed']
                    and process['native_exit_code'] == 0 and not process['fresh_faults'] for process in processes),
            'require four independently closed clock processes')
    arms = {process['arm']: process for process in processes}
    outcome, profiled_work = {}, []
    for profile in ('stock', 'blend'):
        wall, device = (arms[profile + '-' + mode] for mode in ('wall', 'device'))
        routes = [p['routes'][WORKLOAD] for p in (wall, device)]
        clocks = [route['graph_observation'] for route in routes]
        matched = (routes[0]['work_identity'] == routes[1]['work_identity']
                   and routes[0]['transitions'] == routes[1]['transitions'])
        clean = all(route['matches_clean_work'] for route in routes)
        same_positions = clocks[0]['positions'] == clocks[1]['positions']
        local = envelope.compare_windows(
            dict(zip(clocks[1]['positions'], clocks[1]['wall_ns'], strict=True)),
            dict(zip(clocks[0]['positions'], clocks[0]['wall_ns'], strict=True))) if same_positions else None
        ratio = wall['evidence']['decode_rates'][WORKLOAD] / device['evidence']['decode_rates'][WORKLOAD]
        outcome[profile] = dict(matched_work=matched, matched_clean_work=clean, matched_positions=same_positions,
            local_overhead=local, whole_decode_overhead=ratio,
            eligible=matched and clean and same_positions and local['within_ten_percent']
            and 1 / LIMIT <= ratio <= LIMIT)
        profiled_work.append(routes[1]['work_identity'])
    return dict(placements=outcome, attribution_eligible=all(row['eligible'] for row in outcome.values()),
                same_request_totals_across_placements=profiled_work[0] == profiled_work[1], adopted=False)


def experiment():
    ctx = primary.experiment()
    original_pins, original_current = ctx.pins, ctx.current
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.protocol, ctx.environment, ctx.routes = baseline, PLAN, environment, routes
    ctx.command = lambda plan: [*continuation.command(plan), '--long-generation-workload', WORKLOAD]
    ctx.evidence_reader.read_complete_suite = lambda root, workload_id: continuation.read_complete_suite(
        root, workload_id, workloads=(WORKLOAD,))
    ctx.evidence_reader.decide = decision

    def pins(revision):
        values = original_pins(revision)
        placement_inputs = (placement.THIS, placement.checked.THIS, placement.checked.stock.THIS, placement.build.THIS)
        build_receipt = bank.previous.read(placement.build.BUDGET_ROOT / 'record.json')
        # The build check invoked by current() compares these historical paths
        # to the live tree before launch and after the benchmark exits.
        build_controls = build_receipt['controller_sources']
        own_inputs = (THIS, *placement_inputs, 'bench/sycl/decode_segment_envelopes.py',
                      'bench/sycl/decode_segment_clocks.py')
        for name in own_inputs:
            path = bank.P / name
            require(path.read_bytes() == validation.git('show', f'{revision}:{name}'),
                    'commit the exact placement clock input: ' + name)
            values[name] = bank.sha(path)
        recovered = placement.build.source.blobs(bank.P, revision, build_controls)
        require(bank.stage.hashed(dict(recovered)) == build_controls
                and all(bank.sha(bank.P / name) == digest for name, digest in build_controls.items()),
                'the retained placement build controller inputs changed')
        return values | build_controls

    def current(row):
        envs = [{key: value.replace(plan['root'], '<process>') for key, value in environment(row, plan).items()
                 if key not in (SELECTOR, placement.checked.SELECTOR)} for plan in row['plans']]
        require(all(env == envs[0] for env in envs), 'unplanned environment difference between clock modes')
        return original_current(row)

    ctx.pins, ctx.current = pins, current
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
