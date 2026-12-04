"""Compare the speed-screened long-context planner on standard agent sessions."""

from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_kv_compact_long_context as context
import dflash2_seeded_qsa_agent as agent
import dflash2_seeded_qsa_agent_audit as audit


bank, require, speed = context.bank, context.require, context.speed
KEY = 'dflash2_decode_kv_compact_long_agent_v1'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = speed.SPEED_ORDER
RESIDENT_CELLS = 20480
PLAN = dict(agent.PLAN, order=list(ORDER),
    scope='Three counterbalanced same-build scalar and long-context compact pairs on the standard thinking agent suite. '
          'Keep JIT prefill, the DFlash2 drafter and live prefix reuse fixed.',
    admission='Require the exact eligible 96K speed result and closed same-build final-slot and RAM RESTORE checks.',
    decision='Require matched executed work, output digests and live reuse. Apply the standard agent TTFT and decode '
             'preservation gates and require median paired follow-up prefill time ratio at most one. '
             'Report the nominal 32K and compact replay coverage separately. No default adoption from this suite alone.')


def baseline():
    row = speed.baseline()
    original = context.measured()
    physical = speed.validation.committed(bank.RESULT, (context.KEY,))
    local = bank.previous.read(context.ROOT / 'record.json')
    require(physical == context.physical.terminal.compact(local)
            and physical['stage'] == 'closed' and physical['passed'] and physical['complete']
            and physical['ownership_closed'] and not physical['active']
            and physical['compact_speed_sha256'] == bank.signature(original)
            and tuple(physical['outcomes']) == context.ORDER
            and all(o['passed'] and o['complete'] and o['ownership_closed'] and not o['fresh_faults']
                    for o in physical['outcomes'].values())
            and all(physical[k] == row[k] for k in ('binary', 'native_source_commit', 'boot', 'driver'))
            and physical['build_sha256'] == row['native_build_sha256'], 'complete the exact same-build context proof')
    return dict(row, compact_context_sha256=bank.signature(physical))


def request_replays(text, samples, arm):
    headers = list(re.finditer(speed.primary.footer.HEADER, text, re.M))
    require(len(headers) == len(samples)
            and text.count('strata serve: KV_COMPACT_WINDOWS') == len(headers)
            and text.count('strata serve: KV_COMPACT_REPLAYS') == len(headers), 'one replay footer per request required')
    ends = [h.start() for h in headers[1:]] + [len(text)]
    for h, end, sample in zip(headers, ends, samples, strict=True):
        footer = text[h.end():end]
        width4, = map(int, speed.trial.WINDOWS.findall(footer))
        compact, = map(int, speed.REPLAYS.findall(footer))
        prompt, generated = sample['prompt_tokens'], sample['generated_tokens']
        if arm == 'scalar' or prompt + generated < RESIDENT_CELLS:
            require(compact == 0, 'compact replay outside long decode')
        elif prompt - 1 >= RESIDENT_CELLS:
            require(compact == width4, 'long width-four window bypassed compact resolution')
        else:
            require(compact <= width4, 'impossible compact replay count in threshold-crossing request')
        yield dict(width4=width4, compact=compact)


def paired(control, compact):
    result = agent.paired_metrics(control, compact)
    relevant = lambda p: [s for s in p['evidence']['samples'] if s['phase'] in agent.PHASES]
    matches, replays = {}, {}
    for x, y in zip(relevant(control), relevant(compact), strict=True):
        key = agent.route_key(x)
        old, new = control['routes'][key], compact['routes'][key]
        matches[key] = (result['turns'][key]['matched_decode'] and old['executed'] == new['executed']
                        and old['replays']['width4'] == new['replays']['width4']
                        and all(x[k] == y[k] for k in ('output_sha256', 'reasoning_sha256')))
        replays[key] = new['replays']['compact']
    ratios = [result['turns'][f'agent-{i}']['prefill_time_ratio'] for i in range(1, 6)]
    return dict(result, exact_outputs_and_routes=matches, compact_replays=replays,
                followup_prefill_time_ratio=statistics.geometric_mean(ratios))


def decision(processes):
    starts = [p['native_identity']['start_ticks'] for p in processes]
    require(tuple(p['arm'] for p in processes) == ORDER and all(a < b for a, b in zip(starts, starts[1:]))
            and all(p['passed'] and p['complete'] and p['ownership_closed']
                    and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes),
            'require six independently closed agent sessions in the frozen order')
    pairs = [paired(processes[0], processes[1]), paired(processes[3], processes[2]), paired(processes[4], processes[5])]
    ttft = statistics.geometric_mean(p['followup_ttft_ratio'] for p in pairs)
    tg = statistics.geometric_mean(p['followup_tg_ratio'] for p in pairs)
    prefill = statistics.median(p['followup_prefill_time_ratio'] for p in pairs)
    matched = all(p['followup_exact'] and all(p['exact_outputs_and_routes'].values()) for p in pairs)
    return dict(pairs=pairs, followup_ttft_ratio=ttft, followup_tg_ratio=tg, followup_prefill_time_ratio=prefill,
                followup_preserved=matched and prefill <= 1 and ttft <= 1 and tg >= 1,
                exercised_compact_in_agent=all(any(n for key, n in p['compact_replays'].items() if key != '32K')
                                                for p in pairs),
                matched_long_32k=matched and all(p['turns']['32K']['both_32k_fresh'] for p in pairs), adopted=False)


def experiment():
    ctx = speed.experiment()
    ctx.KEY, ctx.protocol, ctx.baseline = KEY, PLAN, baseline
    agent.configure_agent(ctx)
    ctx.THIS = THIS
    ctx.pins = agent.pair.prior.context.pin_reader(ctx.pins, (THIS, context.THIS, audit.THIS))

    def routes(log, samples, arm):
        pinned = bank.previous.read(ctx.ROOT / 'record.json')

        def executed(frame, sample):
            signature = audit.signature(frame, sample)
            context.prior.timing.check_image(frame, 'control', int(signature['prefill']['route'] == 'layer-major'))
            return signature

        checked = agent.routes(log, samples, 'dflash2', route_details=executed, ranking=pinned['expert_ranking'])
        for sample, replays in zip(samples, request_replays(log, samples, arm), strict=True):
            if sample['phase'] in agent.PHASES:
                checked[agent.route_key(sample)]['replays'] = replays
        return checked

    ctx.routes, ctx.evidence_reader.decide = routes, decision
    return ctx


if __name__ == '__main__':
    speed.primary.clock.main(experiment())
