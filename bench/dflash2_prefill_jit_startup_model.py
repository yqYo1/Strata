"""Qualify DFlash2 agent sessions and screen weak agreement after QSA startup."""

from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_jit_startup_context as context
import dflash2_primary_continuation as primary
import dflash2_sampled_continuation as sampled
import dflash2_seeded_qsa_agent as agent
import dflash2_seeded_qsa_agent_audit as audit


bank, basis, require = primary.bank, primary.basis, primary.require
timing = context.timing
cache = timing.startup.cache
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
AGENT_KEY = 'dflash2_prefill_jit_startup_agent_v1'
SAMPLED_KEY = 'dflash2_prefill_jit_startup_sampled_continuation_v1'
AGENT_ORDER = ('none', 'overlap', 'overlap', 'none', 'none', 'overlap')
AGENT_PLAN = dict(agent.PLAN, order=list(AGENT_ORDER),
    scope='Compare three fresh same-executable pairs with no QSA preparation or preparation during GGUF reading. '
          'Keep ordinary PLE, DFlash2, the original private NEO seed and the standard thinking agent suite.',
    admission='Require the closed same-build physical fill, STOP and parked RESTORE. Check startup intervals, '
              'every agent request, actual DFlash2 work and live prefix reuse. Keep other settings fixed.',
    decision='Compare matched work in all three pairs. Require follow-up TTFT and decode geomeans to preserve '
             'performance and check actual fresh extent for nominal 32K separately. Keep divergent histories.',
    stop='Keep every closed session and stop on an input, runtime, validation, owner or fault failure.')
SAMPLED_PLAN = dict(sampled.PLAN,
    scope='Screen the fixed seed-1 96K thinking prose request on the measured overlapped startup schedule.',
    admission='Require the exact timed engine and closed physical fill, STOP and parked RESTORE. '
              'Keep the measured ordered-exp, expert placement and DFlash2 settings.')


def qualified_startup_baseline():
    native, digest, speed, speed_sha = context.measured_build()
    physical = context.experiment()
    closed = basis.validation.committed(bank.RESULT, (context.KEY,))
    raw = bank.previous.read(context.ROOT / 'record.json')
    cases = closed['outcomes']
    require(timing.build.retained.closed(closed, 'closed') and physical.compact(raw) == closed
            and closed['binary'] == native['binaries']['strata']
            and closed['diagnostic'] == native['binaries']['strata_full_context_diagnostic']
            and closed['native_source_commit'] == native['native_source_commit']
            and closed['build_sha256'] == digest and closed['startup_speed_sha256'] == speed_sha
            and closed['startup_schedule'] == context.STARTUP and tuple(cases) == context.reference.ORDER
            and all(case['complete'] and case['passed'] and case['ownership_closed']
                    and case['native_exit_code'] == 0 and not case['fresh_faults']
                    and case['arena_startup']['overlap_ns'] > 0 for case in cases.values()),
            'require the closed QSA startup physical context and the exact timed engine')
    cap = context.physical.CAPACITY
    fills = [cases[arm]['requests']['fill'] for arm in ('fresh', 'parked')]
    snapshot = cases['parked']['requests']['restore-full']['snapshot']
    cancelled = cases['stop']['cancelled']
    require(all(int(fill['state']['L']) == fill['prompt'] == cap and fill['generated'] == 0 for fill in fills)
            and snapshot['result'] == 'PASS' and snapshot['source'] == 'ram' and int(snapshot['upto']) == cap
            and cancelled['retry_from_zero'] and cancelled['output_tokens'] == 0,
            'require the final physical slot, a verified parked snapshot and a clean STOP retry')
    fields = ('configuration', 'environment_template', 'ordinary_control', 'model_assets', 'dflash2_assets',
              'validated_dflash2_args', 'python_contract', 'python_selected', 'boot', 'driver',
              'runtime_manifest', 'native_validation_probe', 'template')
    seed = speed['seed']
    require(cache.inventory(Path(seed['path'])) == tuple(seed['inventory']), 'require the original private NEO seed')
    return dict({key: speed[key] for key in fields}, **speed['arms']['overlap'], selected_arm='retain',
                seed=seed, startup_speed_sha256=speed_sha, startup_context_sha256=bank.signature(closed))


def agent_decision(processes):
    starts = [p['native_identity']['start_ticks'] for p in processes]
    require(tuple(p['arm'] for p in processes) == AGENT_ORDER and all(a < b for a, b in zip(starts, starts[1:]))
            and all(p['complete'] and p['passed'] and p['ownership_closed']
                    and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes),
            'require all independent agent processes in the frozen order')
    pairs = []
    route_matches = []
    for first, second in zip(processes[::2], processes[1::2], strict=True):
        control, candidate = (first, second) if first['arm'] == 'none' else (second, first)
        pairs.append(agent.paired_metrics(control, candidate))
        route_matches.append({key: control['routes'][key]['executed'] == candidate['routes'][key]['executed']
                              for key in pairs[-1]['turns']})
    ttft = statistics.geometric_mean(pair['followup_ttft_ratio'] for pair in pairs)
    tg = statistics.geometric_mean(pair['followup_tg_ratio'] for pair in pairs)
    matched_followups = all(pair['followup_exact'] and all(match[f'agent-{turn}'] for turn in range(1, 6))
                            for pair, match in zip(pairs, route_matches, strict=True))
    return dict(pairs=pairs, route_matches=route_matches, followup_ttft_ratio=ttft, followup_tg_ratio=tg,
                followup_preserved=matched_followups and ttft <= 1 and tg >= 1,
                matched_long_32k=all(pair['turns']['32K']['both_32k_fresh']
                                     and pair['turns']['32K']['matched_prefill'] and match['32K']
                                     for pair, match in zip(pairs, route_matches, strict=True)), adopted=False)


def agent_routes(log, samples):
    def request_route(frame, sample):
        actual = audit.signature(frame, sample)
        context.image.check_image(frame, 'control', int(actual['prefill']['route'] == 'layer-major'))
        return actual

    observed = agent.routes(log, samples, 'dflash2', route_details=request_route)
    require(all(route['prefill']['early_ple_reads'] == 0 for route in observed.values()),
            'require the measured ordinary PLE schedule')
    return observed


def sampled_routes(log, samples):
    observed = primary.routes(log, samples, 'dflash2', workloads=sampled.WORKLOADS)
    headers = list(re.finditer(primary.footer.HEADER, log, re.M))
    for index, sample in enumerate(samples):
        if 'workload' in sample:
            start = headers[index - 1].end() if index else 0
            context.image.check_image(log[start:headers[index].start()], 'control', 1)
    require(timing.startup.speed.seeded.timing.MARKER not in log, 'require the measured ordinary PLE schedule')
    return observed


def startup_schedule(arm):
    return context.STARTUP if arm in sampled.ORDER else arm


def experiment(campaign):
    ctx = primary.experiment()
    if campaign == 'agent':
        ctx.KEY, ctx.ORDER, ctx.protocol = AGENT_KEY, AGENT_ORDER, AGENT_PLAN
        agent.configure_agent(ctx)
        inspect_routes = agent_routes
        ctx.evidence_reader.decide = agent_decision
        controllers = (audit.THIS,)
    else:
        ctx.KEY, ctx.ORDER, ctx.protocol = SAMPLED_KEY, sampled.ORDER, SAMPLED_PLAN
        ctx.ROOT = bank.B / ctx.KEY.replace('_', '-')
        ctx.command = sampled.command
        inspect_routes = sampled_routes
        ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = sampled.read_complete_suite, sampled.decision
        controllers = (sampled.THIS,)
    ctx.THIS = THIS
    inherited_environment, inherited_current, inherited_run = ctx.environment, ctx.current, ctx.run

    def environment(row, plan):
        env = inherited_environment(row, plan)
        require(timing.SELECTOR not in env and plan['arm'] in ctx.ORDER
                and not any(k.startswith('NEO_CACHE_') for k in env),
                'keep the launch settings and private cache identical outside startup selection')
        return dict(env, NEO_CACHE_DIR=str(Path(plan['root']) / 'neo'), NEO_CACHE_PERSISTENT='1', NEO_CACHE_STATS='0',
                    STRATA_UNBUFFERED_LOAD='0', **{timing.SELECTOR: startup_schedule(plan['arm'])})

    def current(row):
        normalized = [{k: v.replace(plan['root'], '<process>') for k, v in environment(row, plan).items()
                       if k != timing.SELECTOR} for plan in row['plans']]
        configs = [dict(ctx.configuration(row, plan), log='<process>') for plan in row['plans']]
        require(all(env == normalized[0] for env in normalized) and all(cfg == configs[0] for cfg in configs),
                'another setting differs between the schedules')
        return inherited_current(row)

    def routes(log, samples, arm):
        observed = inspect_routes(log, samples)
        return dict(observed, arena_startup=timing.loader_intervals(log, startup_schedule(arm)))

    def run(index):
        row = bank.previous.read(ctx.ROOT / 'record.json')
        require(row['stage'] in ('ready', 'running') and row['host_passed'] and row['ownership_closed']
                and not row['active'] and len(row['processes']) == index, 'close and commit the previous stage')
        ctx.current(row)
        seed = row['seed']
        cache.private_copy(Path(seed['path']), Path(row['plans'][index]['root']) / 'neo', tuple(seed['inventory']))
        inherited_run(index)

    ctx.baseline, ctx.routes = qualified_startup_baseline, routes
    ctx.environment, ctx.current, ctx.run = environment, current, run
    ctx.pins = agent.pair.prior.context.pin_reader(ctx.pins, (
        THIS, context.THIS, context.reference.THIS, context.image.THIS,
        timing.THIS, timing.build.THIS, timing.host.THIS, timing.checked.THIS, cache.THIS, *controllers))
    return ctx


if __name__ == '__main__':
    require(len(sys.argv) == 3 and sys.argv[1] in ('agent', 'sampled'), 'select one model qualification campaign')
    primary.clock.main(experiment(sys.argv.pop(1)))
