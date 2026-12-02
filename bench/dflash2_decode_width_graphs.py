"""Locate GPU execution and waits within four DFlash2 verification windows."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_width_clocks as widths
import decode_segment_envelopes as envelope


bank, basis, require = widths.bank, widths.basis, widths.require
clocks, primary = widths.clocks, widths.clocks.primary
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
SELECTOR = 'STRATA_SYCL_DECODE_SEGMENT_CLOCK_REQUEST'
TARGETS = {1: 'varied-prose', 2: 'varied-prose', 4: 'regular-code'}
# Four standard warmups precede the 96K code request, then the optional prose request.
REQUESTS = {'regular-code': 5, 'varied-prose': 6}
ORDERS = {1: ('wall', 'device'), 2: ('device', 'wall'), 4: ('wall', 'device')}


def request_scope(width):
    target = TARGETS[width]
    workloads = (target,) if width == 4 else primary.WORKLOADS
    return target, REQUESTS[target], workloads


def baseline(width):
    target, _, workloads = request_scope(width)
    row = widths.baseline()
    comparison = basis.validation.committed(bank.RESULT, (widths.KEY,))
    require(comparison['stage'] == 'closed' and comparison['complete'] and comparison['passed']
            and comparison['ownership_closed'] and not comparison['active']
            and all(comparison[k] == row[k] for k in ('binary', 'native_build_sha256', 'workload_reference'))
            and tuple(p['arm'] for p in comparison['processes']) == clocks.ORDER,
            'require the same-image request-wide width comparison')
    observed = comparison['processes'][1]
    bins = observed['routes'][target]['decode_clocks']['verify_by_width']
    count = bins.get(str(width), {}).get('windows', 0)
    require(count >= 8 + envelope.WINDOWS, 'the selected request lacks enough measured windows at this width')
    if width == 4:
        require(comparison['decision']['workloads'][target]['eligible'], 'the code width comparison must qualify')
        reference = row['workload_reference']
        row['workload_reference'] = dict(reference, requests={name: reference['requests'][name] for name in workloads})
    return dict(row, measured_width_windows=count, width_comparison_sha256=bank.signature(comparison))


def routes(text, samples, arm, width):
    target, request, workloads = request_scope(width)
    require(not any(mark in text for mark in ('strata decode timing:', clocks.WIDTH_PREFIX,
                                              'strata decode segment clocks: invalid request or width')),
            'unexpected request-wide observer or invalid graph selector')
    clocks.caller.extract(text, ())
    require(tuple(sample.get('workload') for sample in samples) == (None,) * 4 + workloads,
            'the selected native request must have its original warmup and request order')
    report = primary.routes(text, samples, 'dflash2', workloads=workloads)
    device = arm == 'device'
    lines = text.splitlines()
    walls = envelope.checked_window_walls(lines, request, device, width)
    graph = dict(positions=list(walls), wall_ns=list(walls.values()))
    if device:
        segments = envelope.summarize(lines, request)
        require([window['position'] for window in segments] == graph['positions'],
                'device graph and completed verifier positions differ')
        graph['device_windows'] = segments
    report[target]['graph_observation'] = graph
    return report


def decision(processes, width):
    target, request, workloads = request_scope(width)
    require(tuple(p['arm'] for p in processes) == ORDERS[width]
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == 2
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] for p in processes), 'require both closed independent graph arms')
    arms = {p['arm']: p for p in processes}
    wall, device = (arms[name] for name in ('wall', 'device'))
    graphs = [p['routes'][target]['graph_observation'] for p in (wall, device)]
    work = [
        [
            ([sample[k] for k in clocks.WORK], process['routes'][name]['expert_work'])
            for name in workloads
            for sample in process['evidence']['samples'] if sample.get('workload') == name]
        for process in (wall, device)]
    require(all(len(rows) == len(workloads) for rows in work), 'require the selected native workloads in each arm')
    matched_positions = graphs[0]['positions'] == graphs[1]['positions']
    local = None
    if matched_positions:
        wall_ns, device_ns = (dict(zip(g['positions'], g['wall_ns'], strict=True)) for g in graphs)
        local = envelope.compare_windows(device_ns, wall_ns)
    whole_ratio = wall['evidence']['decode_rates'][target] / device['evidence']['decode_rates'][target]
    matched_work = work[0] == work[1]
    eligible = (matched_work and matched_positions and local['within_ten_percent']
                and 1 / clocks.LIMIT <= whole_ratio <= clocks.LIMIT)
    return dict(width=width, request=request, width_windows=envelope.WINDOWS, matched_work=matched_work,
                matched_positions=matched_positions, local_overhead=local,
                observed_over_wall_decode_time_per_token=whole_ratio,
                attribution_eligible=eligible, hardware_saturation_qualified=False, adopted=False)


def experiment(width):
    target, request, workloads = request_scope(width)
    ctx = primary.experiment()
    key = f'dflash2_decode_width_{width}_graphs_v1'
    root, order = bank.B / key.replace('_', '-'), ORDERS[width]
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = root, key, THIS, order
    ctx.baseline = lambda: baseline(width)
    ctx.routes = lambda text, samples, arm: routes(text, samples, arm, width)
    ctx.evidence_reader.decide = lambda processes: decision(processes, width)
    scope = ('Compare wall-only and device clocks for width-four windows 9–12 in the 96K thinking-on '
             'code request, after its four original warmups.' if width == 4 else
             'Compare wall-only and device clocks for windows 9–12 at the selected width in the second '
             '96K thinking-on request. Keep the first code request as part of the original process workload.')
    ctx.protocol = dict(primary.PLAN, order=list(order), width=width, native_request=request, workloads=list(workloads),
        scope=scope,
        evidence='Require four completed wall samples and 49 ordered GPU graph envelopes per profiled '
                 'window. Match positions and work in separate processes. Require each wall ratio and '
                 'request per-token decode time ratio within a factor of 1.10 for attribution.',
        limits='Treat graph elapsed time, inter-graph gaps, host waits and pool callback as overlapping '
               'views. Validate submit times independently. No engine speed or resource saturation claim.')
    base_pins, base_env, base_current = ctx.pins, ctx.environment, ctx.current
    base_command = ctx.command
    if width == 4:
        ctx.command = lambda plan: [*base_command(plan), '--long-generation-workload', target]

    def environment(row, plan):
        env = base_env(row, plan)
        require(plan['arm'] in order and not any(k in env for k in (SELECTOR, *clocks.adaptive.OBSERVERS)),
                'another decode observer is enabled')
        selector = f'{request}:{width}'
        env[SELECTOR] = f'wall:{selector}' if plan['arm'] == 'wall' else selector
        return env

    def current(row):
        envs = [{key: val.replace(plan['root'], '<process>') for key, val in environment(row, plan).items()
                 if key != SELECTOR} for plan in row['plans']]
        require(len(envs) == 2 and envs[0] == envs[1], 'another setting differs between graph arms')
        return base_current(row)

    def pins(revision):
        values = base_pins(revision)
        readers = ('bench/sycl/decode_segment_envelopes.py', 'bench/sycl/decode_segment_clocks.py',
                   'tools/sycl/decode_service_evidence.py', 'bench/sycl/dflash2_v2_decode_clocks.py')
        for name in (THIS, widths.THIS, widths.build.THIS, clocks.THIS, *readers):
            path = bank.P / name
            require(path.read_bytes() == basis.validation.git('show', revision + ':' + name),
                    'commit the exact graph observation input: ' + name)
            values[name] = bank.sha(path)
        return values

    def read_complete_suite(path, workload_id):
        evidence = primary.continuation.read_complete_suite(path, workload_id, workloads=workloads)
        return widths.check_reference_workloads(evidence, root)

    ctx.environment, ctx.current, ctx.pins = environment, current, pins
    ctx.evidence_reader.read_complete_suite = read_complete_suite
    return ctx


if __name__ == '__main__':
    require(len(sys.argv) == 3 and sys.argv[1] in ('1', '2', '4'), 'choose width 1, 2 or 4 and one measurement stage')
    primary.clock.main(experiment(int(sys.argv.pop(1))))
