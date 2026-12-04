"""Measure caller intervals on the qualified DFlash2 CPU top-five route."""

from functools import partial
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_cpu_top5_speed as speed
import dflash2_primary_decode_clocks as timing


bank, basis, require = speed.bank, speed.basis, speed.require
primary, retained = speed.primary, speed.retained
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_cpu_top5_clocks_v1'
ROOT = bank.B / KEY.replace('_', '-')
REPEAT_KEY = 'dflash2_decode_cpu_top5_clocks_v2'
REPEAT_ROOT = bank.B / REPEAT_KEY.replace('_', '-')
OBSERVERS = timing.adaptive.OBSERVERS
PLAN = dict(speed.PLAN, order=list(timing.ORDER),
    scope='Repeat the qualified 96K code and prose requests with CPU top five selected in all three processes. '
          'Enable the request and caller clocks only in the middle process.',
    evidence='Reconcile native rows, active CPU jobs, omitted entries and resident hits. Conserve disjoint caller '
             'time and report nested native wait and caller-thread CPU time separately.',
    decision='Require identical work within the bracket and both decode observer ratios within a factor of 1.10. '
             'Report the remaining per-window budget at 70 tok/s and the exposed caller regions.',
    limits='Caller intervals identify waits and host service. Physical PCIe and DRAM traffic, GPU arithmetic '
           'utilization and worker-thread CPU time need separate measurement.')


def normalized_environment(env, root):
    return {key: value.replace(root, '<process>') for key, value in env.items() if key not in OBSERVERS}


def baseline(repeat=False, *, workload=None):
    if workload is None:
        comparison, selector = speed.experiment(repeat=repeat), '1'
    else:
        comparison, selector = speed.delayed_experiment(workload), 'after-32'
    reference = comparison.baseline()
    row = bank.previous.read(comparison.ROOT / 'record.json')
    evidence = basis.validation.committed(bank.RESULT, (comparison.KEY,))
    require(evidence == comparison.compact(row) and evidence['stage'] == 'closed'
            and evidence['passed'] and evidence['complete'] and evidence['ownership_closed']
            and evidence['decision'] == comparison.evidence_reader.decide(evidence['processes'])
            and evidence['decision']['eligible_for_qualification']
            and all(row[k] == v for k, v in reference.items()),
            'finish and commit the qualifying speed comparison on the exact candidate')
    candidate = next(plan for plan in row['plans'] if plan['arm'] == speed.TOP5)
    env = comparison.environment(row, candidate)
    require(bank.signature(env) == candidate['environment_sha256'] and env[speed.admission.FLAG] == selector
            and not any(key in env for key in OBSERVERS), 'the original candidate launch changed')
    args = reference['validated_dflash2_args']
    manifest = Path(args[args.index('--pack') + 1]) / 'native_experts.txt'
    expected = bank.P / timing.EXPERT_LAYOUT
    require(manifest.read_bytes() == expected.read_bytes(), 'the actual expert pack differs from the pinned layout')
    return dict(reference, cpu_top5_speed_sha256=bank.signature(evidence),
                cpu_top5_launch_sha256=bank.signature(normalized_environment(env, candidate['root'])),
                expert_manifest_sha256=bank.sha(expected), request_identities=row['request_identities'])


def decision(processes, *, workloads=primary.WORKLOADS, match_warmups=None):
    result = timing.decision(processes, workloads=workloads)
    if match_warmups is not None:
        samples = [p['evidence']['samples'] for p in processes]
        match_warmups(samples[0], samples[1])
        match_warmups(samples[1], samples[2])
    for name, workload in result['workloads'].items():
        routes = [process['routes'][name] for process in processes]
        fields = (*retained.previous.PREFILL_WORK, 'omitted_entries')
        if match_warmups is not None:
            fields = (*fields, 'start_after_outputs')
        work = [tuple(route[key] for key in fields) for route in routes]
        workload['matched_prefill_and_omissions'] = work[0] == work[1] == work[2]
        workload['eligible'] &= workload['matched_prefill_and_omissions']
        if not workload['eligible']:
            workload.pop('remaining_gap_ms_per_window_after_removing_one_region', None)
            continue
        observed = routes[1]
        windows = observed['decode_clocks']['windows']
        ledger = observed['caller_decode_service']
        names = ('layer_wait', 'pool', 'submit', 'final_compute_wait', 'final_copy_wait')
        workload['caller_ms_per_window'] = {
            name: {field.removesuffix('_ns'): value / (windows * 1e6)
                   for field, value in ledger['regions'][name].items() if field.endswith('_ns')}
            for name in names}
        workload['caller_unclassified_ms_per_window'] = ledger['unclassified']['wall_ns'] / (windows * 1e6)
    return result


def experiment(repeat=False, *, workload=None):
    ctx = retained.jit_experiment()
    base_env, base_config, base_current = ctx.environment, ctx.configuration, ctx.current
    if workload is None:
        measured = speed.experiment(repeat=repeat)
        root, key = (REPEAT_ROOT, REPEAT_KEY) if repeat else (ROOT, KEY)
        protocol = dict(PLAN, speed_comparison=measured.KEY) if repeat else PLAN
        workloads, selector = primary.WORKLOADS, '1'
    else:
        measured = speed.delayed_experiment(workload)
        key = 'dflash2_decode_cpu_top5_delayed_clocks_' + workload.replace('-', '_') + '_v1'
        root = bank.B / key.replace('_', '-')
        protocol = dict(PLAN, speed_comparison=measured.KEY, workload=workload,
            scope='Run the qualified 96K workload as the first long request on the same build. '
                  'In all three processes begin CPU omission after 32 emitted tokens and observe only the middle process.',
            evidence='Match the four warmups and all sustained request work across the bracket. Reconcile the '
                     'actual cutoff, omitted entries, resident hits, CPU jobs and verifier width clocks. '
                     'Measure the complete decode interval and conserve disjoint caller time.')
        workloads, selector = (workload,), 'after-32'
        ctx.command = measured.command
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER, ctx.protocol = root, key, THIS, timing.ORDER, protocol
    ctx.baseline = partial(baseline, repeat=repeat, workload=workload)

    def environment(row, plan):
        env = base_env(row, plan)
        require(speed.admission.FLAG not in env and not any(k in env for k in OBSERVERS)
                and 'STRATA_TRACE' not in env and 'STRATA_DRAFT_TIMING' not in env
                and all(env.get(key, '0') == '0' for key in ('STRATA_CPU_SERVICE', 'STRATA_CPU_WORK_CENSUS')),
                'unexpected inherited CPU selector or timing observer')
        env[speed.admission.FLAG] = selector
        if plan['arm'] == 'clocks':
            env.update(dict.fromkeys(OBSERVERS, '1'))
        return env

    def current(row):
        launches = [normalized_environment(environment(row, p), p['root']) for p in row['plans']]
        require(all(bank.signature(env) == row['cpu_top5_launch_sha256'] for env in launches),
                'an executable setting differs from the measured candidate outside the clocks')
        return base_current(row)

    def routes(text, samples, arm):
        def top_five(log, rows):
            return measured.routes(log, rows, speed.TOP5)

        checked = timing.routes(text, samples, arm, route_reader=top_five)
        if arm == 'clocks':
            for route in checked.values():
                clocks = route['decode_clocks']
                # The initial anchor retains all ten ranks in each layer.
                maximum_omitted = 5 * 48 * (clocks['target_rows'] - 1)
                require('verify_by_width' in clocks and 0 < route['omitted_entries'] <= maximum_omitted,
                        'missing verifier-width clocks or invalid CPU tail count')
        return checked

    def read_complete(process_root, workload_id):
        evidence = primary.continuation.read_complete_suite(process_root, workload_id, workloads=workloads)
        frozen = bank.previous.read(root / 'record.json')['request_identities']
        require(retained.request_identities(evidence['samples']) == frozen, 'the original 96K requests changed')
        return evidence

    ctx.configuration = lambda row, plan: base_config(row, dict(plan, arm='dflash2'))
    ctx.environment, ctx.current, ctx.routes = environment, current, routes
    ctx.pins = retained.previous.context.pin_reader(measured.pins, (THIS, timing.THIS,
        timing.adaptive.THIS, timing.EXPERT_LAYOUT,
        Path(timing.census.__file__).resolve().relative_to(bank.P).as_posix()))
    ctx.evidence_reader.read_complete_suite = read_complete
    ctx.evidence_reader.decide = partial(decision, workloads=workloads,
        match_warmups=measured.match_samples if workload is not None else None)
    return ctx


if __name__ == '__main__':
    repeat = sys.argv[1:2] == ['--repeat']
    workload = None
    if repeat:
        del sys.argv[1]
    elif sys.argv[1:2] == ['--after-warmup']:
        require(len(sys.argv) >= 4, 'choose the delayed workload before the action')
        workload = sys.argv[2]
        del sys.argv[1:3]
    primary.clock.main(experiment(repeat=repeat, workload=workload))
