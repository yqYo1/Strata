"""Separate decode clock overhead and measure phase time on stock placement."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True

import dflash2_decode_layer_placement_speed as placement

horizon, primary, bank = placement.horizon, placement.primary, placement.bank
checked, require, validation = placement.checked, placement.require, placement.validation
THIS = 'bench/dflash2_stock_clock_compare.py'
CANDIDATE_KEY = 'dflash2_stock_clock_candidate_v1'
REFERENCE_KEY = 'dflash2_stock_clock_reference_v1'
PHASE_KEY = 'dflash2_stock_phase_clocks_v1'
CLOCK_ORDER = ('clock-off', 'clock-on')
PHASE_ORDER = ('phase-before', 'phase-clocks', 'phase-after')
PHASE_CLOCK = 'STRATA_DECODE_TIMING'
ORDER = {'candidate': CLOCK_ORDER, 'reference': ('reference',), 'phase': PHASE_ORDER}
KEYS = {'candidate': CANDIDATE_KEY, 'reference': REFERENCE_KEY, 'phase': PHASE_KEY}
CAMPAIGN_ORDER = [*CLOCK_ORDER, 'reference']
ROUTE_WORK = (*horizon.earlier.PREFILL_WORK, 'ple_record_window_chunks', 'expert_work')
STOCK_INPUTS = ('configuration', 'validated_dflash2_args', 'boot', 'driver', 'runtime_manifest',
                'native_validation_probe', 'dflash2_assets', 'model_assets')
PLAN = dict(primary.PLAN, campaign_order=CAMPAIGN_ORDER,
    scope='A matched candidate clock-off/on pair followed by one retained grouped-engine repeat. '
          'Use the production continuation workloads with stock placement and ordinary PLE cache in all cases.',
    timing='Compare client first-output through request completion with the same interval in every case. '
           'Keep the native footer clock separate. Candidate clock-on includes the final commit wait, '
           'and also enables width counting. The candidate clock-off and retained footer stop before that wait.',
    decision='Report the matched-work client and native ratios for clock-on/off and candidate-off/reference. '
             'One pair and one repeat screen where the timing difference persists. Require more matched '
             'repetitions and resource evidence before attributing a change to hardware or adopting an engine.',
    stop='Stop on a missing or changed source, executable, input, actual route, runtime or ownership proof.')
PHASE_PLAN = dict(primary.PLAN, order=list(PHASE_ORDER),
    scope='Bracket the existing coarse decode phase clocks with two independent stock processes. '
          'Keep the same placement binary, PLE settings, workloads and native request boundary. '
          'Hold the placement clock on in all arms and change only STRATA_DECODE_TIMING.',
    timing='Reconcile each coarse footer with native verify work and client decode clocks. '
           'Keep draft, verification and commit/emit distinct. GPU-reach waits and CPU pool service '
           'account for portions of verification wall time.',
    decision='Require both client and native decode ratios within a factor of 1.10 against both '
             'controls, with the same work and verifier width counts. Report eligible phase '
             'attribution only. Large drift leaves attribution inconclusive.',
    stop=PLAN['stop'])


def closed_campaign():
    completed = validation.committed(bank.RESULT, (placement.KEY,))
    retained = placement.build.grouped.wait.retained
    require(retained.closed(completed, 'closed') and len(completed['processes']) == len(placement.ORDER)
            and tuple(p['arm'] for p in completed['processes']) == placement.ORDER
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and not p['fresh_faults']
                    and p['native_exit_code'] == 0 for p in completed['processes']),
            'first close all frozen placement measurements')
    return completed


def candidate_receipt():
    row = validation.committed(bank.RESULT, (CANDIDATE_KEY,))
    frozen_controller = validation.git('show', f"{row['source_commit']}:{THIS}")
    require(placement.build.grouped.wait.retained.closed(row, 'closed')
            and row['plan']['campaign_order'] == CAMPAIGN_ORDER
            and frozen_controller == (bank.P / THIS).read_bytes()
            and row['decision'] == candidate_decision(row['processes']),
            'the candidate clock pair must close before repeating the retained reference')
    return row


def baseline(role):
    campaign = closed_campaign()
    candidate = placement.baseline()
    root = horizon.baseline() if role == 'reference' else candidate
    require(campaign['binary'] == candidate['binary']
            and campaign['native_build_sha256'] == candidate['native_build_sha256']
            and campaign['archived_requests'] == candidate['archived_requests']
            and all(root[key] == candidate[key] for key in STOCK_INPUTS),
            'the same placement inputs, runtime and exact request bodies are required')
    result = dict(root, archived_requests=candidate['archived_requests'],
                  placement_campaign_sha256=bank.signature(campaign))
    normalized = dict(arm='clock-off', index=0, root=str(bank.B / 'stock-clock-environment-identity'))
    result['stock_environment_sha256'] = bank.signature(environment(result, normalized))
    if role == 'reference':
        pair = candidate_receipt()
        require(pair['binary'] == candidate['binary']
                and pair['archived_requests'] == result['archived_requests']
                and pair['stock_environment_sha256'] == result['stock_environment_sha256']
                and pair['placement_campaign_sha256'] == result['placement_campaign_sha256'],
                'candidate pair belongs to another build or workload configuration')
        result['candidate_pair_sha256'] = bank.signature(pair)
    return result


def environment(row, plan):
    arm = plan['arm']
    require(arm in CAMPAIGN_ORDER or arm in PHASE_ORDER, 'unexpected stock clock arm')
    env = horizon.environment(row, dict(plan, arm=checked.PREFILL_CACHE))
    require(not any(k in env for k in (checked.SELECTOR, checked.CLOCK, checked.AUDIT,
                                        checked.FAULT, PHASE_CLOCK, 'STRATA_SYCL_DECODE_SERVICE_PROFILE')),
            'the stock clock comparison requires ordinary placement and no inherited observer')
    if arm == 'clock-on' or arm in PHASE_ORDER:
        env[checked.CLOCK] = '1'
    if arm == 'phase-clocks':
        env[PHASE_CLOCK] = '1'
    return env


def routes(text, samples, arm, root):
    work_clocks = arm == 'clock-on' or arm in PHASE_ORDER
    phase_clocks = arm == 'phase-clocks'
    timing = re.compile(primary.footer.TIMING, re.M)
    count = sum(sample['generated_tokens'] > 0 for sample in samples) if phase_clocks else 0
    require(len(timing.findall(text)) == text.count('strata decode timing:') == count,
            'require an exact decode phase timing footer per generated request')
    result = horizon.routes(timing.sub('', text), samples, checked.PREFILL_CACHE)
    row = bank.previous.read(root / 'record.json')
    require(not any(k in text for k in ('strata decode placement:', 'strata decode placement prepare:',
                                       'strata decode placement copy failure test:', 'decode phase profile inactive')),
            'an unexpected decode placement operation reached the stock route')
    start = 0
    for header, sample in zip(re.finditer(primary.footer.HEADER, text, re.M), samples, strict=True):
        frame = text[start:header.start()]
        start = header.end()
        matches = timing.findall(frame)
        require(len(matches) == int(phase_clocks and sample['generated_tokens'] > 0),
                'phase timing belongs to a different request')
        if not work_clocks:
            require(checked.WORK_PREFIX not in frame, 'decode placement clock ran in a clean arm')
        name = sample.get('workload')
        if name in primary.WORKLOADS:
            require(all(sample[k] == v for k, v in row['archived_requests'][name].items()),
                    'sustained request differs from the frozen placement comparison')
            if work_clocks:
                route = result[name]
                route.update(checked.verification_work(
                    frame, sample['generated_tokens'], sample['drafts_accepted'], sample['drafts_offered']))
                if phase_clocks:
                    phase = horizon.clocks.adaptive.decode_clocks(matches[0], sample, route['expert_work'])
                    require(phase['windows'] == route['verify_windows']
                            and phase['target_rows'] == route['verified_rows'],
                            'phase clock work differs from the placement counters')
                    clocks = phase['wall_ms_per_window']
                    require(clocks['verify'] + .025 >= sum(clocks[k] for k in
                            ('GPU_reach_wait', 'per_layer_host', 'stage'))
                            and clocks['per_layer_host'] + .025 >= sum(clocks[k] for k in
                            ('plan', 'activation_quant', 'jobs', 'CPU_pool_run')),
                            'phase clocks do not fit their enclosing wall intervals')
                    route['phase_clocks'] = phase
    require(checked.WORK_PREFIX not in text[start:], 'stray verifier counts after the final request')
    return result


def client_decode_seconds(sample):
    clocks = sample['client_interval']
    start = clocks['request_begin_monotonic_ns']
    first = clocks['first_output_monotonic_ns']
    end = clocks['request_end_monotonic_ns']
    require(type(start) is type(first) is type(end) is int and 0 < start < first < end,
            'the comparison needs positive ordered client request clocks')
    return (end - first) / 1e9


def compare(reference, trial):
    controls = (reference, trial)
    rows = [{s['workload']: s for s in p['evidence']['samples'] if s.get('workload')}
            for p in controls]
    result = {}
    for name in primary.WORKLOADS:
        a, b = (row[name] for row in rows)
        x, y = (p['routes'][name] for p in controls)
        client = [client_decode_seconds(s) for s in (a, b)]
        result[name] = dict(
            matched_work=all(a[key] == b[key] for key in horizon.clocks.WORK)
                and all(x[key] == y[key] for key in ROUTE_WORK),
            pp_time_ratio=b['prompt_ms'] / a['prompt_ms'], ttft_ratio=b['ttft_s'] / a['ttft_s'],
            client_after_first_s=client, client_ratio=client[1] / client[0],
            native_decode_ratio=b['decode_ms'] / a['decode_ms'])
    return result


def outcomes(processes, roles):
    require(tuple(p['arm'] for p in processes) == roles and all(
        p['passed'] and p['complete'] and p['ownership_closed'] and p['postconditions_complete']
        and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes),
        'require every independent process, normal closure and verified runtime')
    return {(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}


def candidate_decision(processes):
    require(len(outcomes(processes, CLOCK_ORDER)) == len(CLOCK_ORDER), 'candidate processes must be independent')
    return dict(clock_on_over_off=compare(*processes), adopted=False)


def reference_decision(processes):
    pair = candidate_receipt()
    owners = outcomes(pair['processes'], CLOCK_ORDER) | outcomes(processes, ORDER['reference'])
    require(len(owners) == len(CAMPAIGN_ORDER), 'reference and candidate must be independent native processes')
    return dict(candidate_off_over_reference=compare(processes[0], pair['processes'][0]),
                candidate_clock_pair_sha256=bank.signature(pair), adopted=False)


def phase_decision(processes):
    require(len(outcomes(processes, PHASE_ORDER)) == len(PHASE_ORDER),
            'phase attribution requires independent owners')
    before, measured, after = processes
    controls = [compare(control, measured) for control in (before, after)]
    result = {}
    for name in primary.WORKLOADS:
        ratios = [points[name] for points in controls]
        width_counts = [p['routes'][name]['windows_by_width'] for p in processes]
        eligible = width_counts[0] == width_counts[1] == width_counts[2] and all(
            point['matched_work'] and all(1 / 1.10 <= point[key] <= 1.10
                for key in ('client_ratio', 'native_decode_ratio')) for point in ratios)
        clocks = measured['routes'][name]['phase_clocks']
        result[name] = dict(eligible=eligible, relative_to_controls=ratios, observed_channels=clocks)
    return dict(workloads=result, adopted=False)


def experiment(role):
    ctx, inputs = primary.experiment(), placement.experiment()
    ctx.KEY = KEYS[role]
    ctx.ROOT, ctx.THIS, ctx.ORDER = bank.B / ctx.KEY.replace('_', '-'), THIS, ORDER[role]
    ctx.protocol = dict(PHASE_PLAN if role == 'phase' else PLAN, order=list(ctx.ORDER), stage_role=role)
    ctx.baseline = lambda: baseline(role)
    ctx.environment = environment
    ctx.routes = lambda text, samples, arm: routes(text, samples, arm, ctx.ROOT)
    ctx.evidence_reader.decide = {
        'candidate': candidate_decision, 'reference': reference_decision, 'phase': phase_decision}[role]
    check = ctx.current

    def pins(revision):
        values = inputs.pins(revision)
        file = bank.P / THIS
        require(file.read_bytes() == validation.git('show', f'{revision}:{THIS}'),
                'commit the exact stock clock controller')
        return dict(values, **{THIS: bank.sha(file)})

    def current(row):
        observer = PHASE_CLOCK if role == 'phase' else checked.CLOCK
        normalized = [{key: val.replace(plan['root'], '<process>')
                       for key, val in environment(row, plan).items() if key != observer}
                      for plan in row['plans']]
        require(all(env == normalized[0] for env in normalized), 'candidate environment differs beyond its clock')
        return check(row)

    ctx.pins, ctx.current = pins, current
    return ctx


if __name__ == '__main__':
    role, action = sys.argv[1:]
    require(role in ORDER, 'choose the candidate, reference or phase stock clock stage')
    sys.argv[1:] = [action]
    primary.clock.main(experiment(role))
