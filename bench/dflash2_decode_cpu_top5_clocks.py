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


def baseline(repeat=False):
    comparison = speed.experiment(repeat=repeat)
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
    require(bank.signature(env) == candidate['environment_sha256'] and env[speed.admission.FLAG] == '1'
            and not any(key in env for key in OBSERVERS), 'the original candidate launch changed')
    args = reference['validated_dflash2_args']
    manifest = Path(args[args.index('--pack') + 1]) / 'native_experts.txt'
    expected = bank.P / timing.EXPERT_LAYOUT
    require(manifest.read_bytes() == expected.read_bytes(), 'the actual expert pack differs from the pinned layout')
    return dict(reference, cpu_top5_speed_sha256=bank.signature(evidence),
                cpu_top5_launch_sha256=bank.signature(normalized_environment(env, candidate['root'])),
                expert_manifest_sha256=bank.sha(expected), request_identities=row['request_identities'])


def decision(processes):
    result = timing.decision(processes)
    for name, workload in result['workloads'].items():
        routes = [process['routes'][name] for process in processes]
        fields = (*retained.previous.PREFILL_WORK, 'omitted_entries')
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


def experiment(repeat=False):
    ctx = retained.jit_experiment()
    measured = speed.experiment(repeat=repeat)
    base_env, base_config, base_current = ctx.environment, ctx.configuration, ctx.current
    root, key = (REPEAT_ROOT, REPEAT_KEY) if repeat else (ROOT, KEY)
    protocol = dict(PLAN, speed_comparison=measured.KEY) if repeat else PLAN
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER, ctx.protocol = root, key, THIS, timing.ORDER, protocol
    ctx.baseline = partial(baseline, repeat=repeat)

    def environment(row, plan):
        env = base_env(row, plan)
        require(speed.admission.FLAG not in env and not any(k in env for k in OBSERVERS)
                and 'STRATA_TRACE' not in env and 'STRATA_DRAFT_TIMING' not in env,
                'unexpected inherited CPU selector or timing observer')
        env[speed.admission.FLAG] = '1'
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
            return speed.routes(log, rows, speed.TOP5, root=measured.ROOT)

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
        evidence = primary.continuation.read_complete_suite(process_root, workload_id)
        frozen = bank.previous.read(root / 'record.json')['request_identities']
        require(retained.request_identities(evidence['samples']) == frozen, 'the original 96K requests changed')
        return evidence

    ctx.configuration = lambda row, plan: base_config(row, dict(plan, arm='dflash2'))
    ctx.environment, ctx.current, ctx.routes = environment, current, routes
    ctx.pins = retained.previous.context.pin_reader(measured.pins, (THIS, timing.THIS,
        timing.adaptive.THIS, timing.EXPERT_LAYOUT,
        Path(timing.census.__file__).resolve().relative_to(bank.P).as_posix()))
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_complete, decision
    return ctx


if __name__ == '__main__':
    repeat = sys.argv[1:2] == ['--repeat']
    if repeat:
        del sys.argv[1]
    primary.clock.main(experiment(repeat=repeat))
