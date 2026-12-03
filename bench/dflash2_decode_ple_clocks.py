"""Measure exposed direct PLE work in the matched 33K DFlash2 verifier."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_confidence_speed as confidence
import dflash2_decode_ple_build as native
import dflash2_primary_decode_clocks as timing


bank, require, clock = confidence.bank, confidence.require, confidence.clock
screen, retained = confidence.screen, confidence.retained
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_ple_clocks_v2'
ROOT = bank.B / KEY.replace('_', '-')
REFERENCE = '8c8838a4eb981c3723c1eeee05f83b87d6e94cec'
PREVIOUS = 'dflash2_decode_ple_clocks_v1'
REFUSAL = 'ac74ecd95a5ba26cf8a4e84446a12aa9c8a18915'
OBSERVERS = timing.adaptive.OBSERVERS
PLAN = dict(screen.PLAN, order=list(timing.ORDER), confidence=confidence.REFERENCE, previous_attempt=REFUSAL,
    scope='Repeat the two original 33K thinking requests on the full-rebuild diagnostic JIT binary. '
          'Use all ten experts, the original placement and the exact 0.6 reference launch in each process. '
          'Enable the decode and caller clocks only in the middle process.',
    admission='Require the exact rebuild, same-build host controls, route, context and request identities. '
              'Check the engine ranking against the absolute path and hash in the sealed launch. '
              'Require one complete PLE record per observed request, conserved staging and verified rows.',
    decision='Report PLE only with exact matched warm-up work, route and decode work, and both clean comparisons within '
             'the factor of 1.10. Bound possible overlap by the smaller of collect and draft wall time. '
             'This is a request-level upper bound for moving an anchor read. It gives no guarantee '
             'about the anchor share, the added reads from separate tickets or a throughput gain.',
    stop='Stop on a failed source, owner, runtime, fault, workload or accounting check. '
         'Preserve failed overhead or work comparisons without replacing samples.')


def baseline():
    base = retained.closed_jit_baseline()
    original = bank.previous.historic(REFERENCE, confidence.KEY)
    sample, plan = original['processes'][0], original['plans'][0]
    require(plan['arm'] == sample['arm'] == confidence.REFERENCE and sample['passed']
            and sample['complete'] and sample['ownership_closed'] and sample['native_exit_code'] == 0
            and not sample['fresh_faults'] and all(original[k] == base[k]
                for k in ('binary', 'native_build_sha256', 'native_source_commit', 'boot', 'driver', 'runtime_manifest')),
            'require the original closed confidence control on the JIT fallback')
    manifest = Path(base['validated_dflash2_args'][base['validated_dflash2_args'].index('--pack') + 1])
    expected = bank.P / timing.EXPERT_LAYOUT
    require((manifest / 'native_experts.txt').read_bytes() == expected.read_bytes(), 'the expert layout changed')
    row = native.checked_native()
    host = row[native.PLE.host_label]
    failed = bank.previous.historic(REFUSAL, PREVIOUS)
    refusal, = failed['processes']
    require(failed['stage'] == 'failed' and failed['ownership_closed'] and not failed['active']
            and failed['binary'] == row['binaries']['strata']
            and refusal['ownership_closed'] and not refusal['fresh_faults']
            and "actual startup ranking or per-layer capacity differs" in refusal['error'],
            'preserve the original closed ranking-path refusal on this executable')
    require(host['passed'] and host['exit_code'] == 0 and host['binary'] == row['binaries'][native.PLE.host_target]
            and row['base_binary'] == base['binary'] and row['base_build_sha256'] == base['native_build_sha256'],
            'require the same-build host probe and original engine inputs')
    return dict(base, binary=row['binaries']['strata'], native_source_commit=row['native_source_commit'],
                native_build_sha256=bank.signature(native.builder.compact(row)),
                ple_reference_launch={k: plan[k] for k in ('root', 'environment_sha256')},
                expert_manifest_sha256=bank.sha(expected))


def decision(processes):
    result = timing.decision(processes)
    warmups = [[tuple(sample[k] for k in timing.WORK) for sample in process['evidence']['samples']
                if 'workload' not in sample] for process in processes]
    result['matched_warmups'] = warmups[0] == warmups[1] == warmups[2]
    for name, workload in result['workloads'].items():
        routes = [p['routes'][name] for p in processes]
        prefill = [{k: v for k, v in route.items() if k not in
                    ('expert_work', 'decode_clocks', 'caller_decode_service', 'decode_ple')} for route in routes]
        workload['matched_prefill'] = prefill[0] == prefill[1] == prefill[2]
        workload['eligible'] &= workload['matched_prefill'] and result['matched_warmups']
        if not workload['eligible']:
            for key in ('remaining_gap_ms_per_window_after_removing_one_region', 'ple_gather_ms_per_window',
                        'ple_collect_ms_per_window', 'remaining_gap_ms_per_window_after_removing_ple_gather'):
                workload.pop(key, None)
            continue
        draft = routes[1]['decode_clocks']['wall_ms_per_window']['draft']
        workload['anchor_overlap_upper_bound_ms_per_window'] = min(workload['ple_collect_ms_per_window'], draft)
    return result


def experiment():
    ctx = retained.jit_experiment()
    original = confidence.experiment()
    original_env, original_cfg = ctx.environment, original.configuration
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.ORDER = KEY, ROOT, THIS, timing.ORDER
    ctx.WORKLOAD_ID, ctx.protocol, ctx.baseline, ctx.command = screen.WORKLOAD_ID, PLAN, baseline, screen.command

    def environment(row, plan):
        env = original_env(row, plan)
        reference = row['ple_reference_launch']
        rebased = {k: v.replace(plan['root'], reference['root']) for k, v in env.items()}
        require(bank.signature(rebased) == reference['environment_sha256']
                and not any(k in env for k in (*OBSERVERS, confidence.top_five.admission.FLAG)),
                'the native launch differs beyond the PLE observer')
        if plan['arm'] == 'clocks':
            env.update(dict.fromkeys(OBSERVERS, '1'))
        return env

    def routes(text, samples, arm):
        require(not confidence.top_five.admission.OMITTED.search(text), 'the CPU expert policy changed')
        saved = bank.previous.read(ROOT / 'record.json')
        ranking = Path(saved['expert_ranking'])
        args = saved['validated_dflash2_args']
        require(ranking.is_absolute() and args.count('--expert-profile') == 1
                and args[args.index('--expert-profile') + 1] == str(ranking)
                and bank.sha(ranking) == saved['expert_ranking_sha256'], 'the sealed expert ranking changed')
        return timing.routes(text, samples, arm,
                             route_reader=lambda log, rows: screen.routes(log, rows, 'dflash2', ranking=ranking),
                             require_ple=True)

    ctx.configuration = lambda row, plan: original_cfg(row, dict(plan, arm=confidence.REFERENCE))
    ctx.environment, ctx.routes, ctx.match_samples = environment, routes, confidence.top_five.matched
    readers = (timing.caller, timing.census)
    extra = tuple(Path(m.__file__).resolve().relative_to(bank.P).as_posix() for m in readers)
    ctx.pins = retained.previous.context.pin_reader(original.pins,
        (THIS, native.THIS, native.build.THIS, timing.THIS, timing.adaptive.THIS, timing.EXPERT_LAYOUT, *extra))
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = screen.read_suite, decision
    return ctx


if __name__ == '__main__':
    clock.main(experiment())
