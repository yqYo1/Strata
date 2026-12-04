"""Check query packing outside the original 96K code comparison."""

from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_qsa_query_pack_speed as speed
import dflash2_seeded_qsa_agent as agent
import dflash2_seeded_qsa_agent_audit as agent_audit


bank, basis, primary, require = speed.bank, speed.basis, speed.primary, speed.require
admission, continuation = speed.admission, speed.continuation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
CODE_RESULT = '2aad1c57c89da0e439386ee508e3d1ac7dda35fe'
PROSE = 'varied-prose'
PROSE_READ = 96274
PROSE_BODY = '4e5ddbc03361a482d7cc542bc704c343e7298b5b04191acaefc60f6a1c2833fd'
AUDIT = 'STRATA_SYCL_Q6_ROUTE_AUDIT'
T4_ROUTE = re.compile(r'^strata Q6_ROUTE request=(\d+) device=0 phase=decode tokens=4 '
                      r'capture_id=([1-9]\d*) scope=live_capture_cumulative native_half_enabled=[01] '
                      r'complete=1 shapes=\d+ cache_hits=\d+ replay_started=(\d+) replay_completed=(\d+)$', re.M)
AUDIT_SCOPE = ('Record complete request-local width-four replay counts from the matched route audits. '
               'Compare the paired clocks for matched work. Qualify clean speed and physical context separately.')
PROSE_PLAN = dict(speed.PLAN, workload=PROSE, read=PROSE_READ, request_sha256=PROSE_BODY,
    scope='Two counterbalanced pairs on one executable, with the 96K thinking prose and its four usual warmups. '
          'The existing code result remains separate. Report actual draft agreement for every run.',
    clocks=AUDIT_SCOPE,
    decision='Require matched work, prefill and width-four replay counts in both pairs and preserve the median '
             'paired decode, prefill and TTFT clocks. Retain divergent samples as descriptive evidence.')
AGENT_PLAN = dict(agent.PLAN, order=list(speed.ORDER),
    scope='Two counterbalanced pairs on the same executable with the standard six-turn thinking agent session '
          'and live-only prefix reuse. Change only query packing.',
    clocks=AUDIT_SCOPE,
    decision='Require matching follow-up work, reused prefixes, actual prefill, draft and replay routes. '
             'Preserve geometric follow-up TTFT and decode and report individual turn clocks. '
             'Report the actual fresh extent of the nominal 32K request separately.')


def baseline():
    selected = speed.baseline()
    code = basis.validation.committed(bank.RESULT, (speed.KEY,))
    require(code == bank.previous.historic(CODE_RESULT, speed.KEY) and speed.retained.closed(code, 'closed')
            and code['decision'] == speed.decision(code['processes'])
            and code['decision']['eligible_for_qualification']
            and all(code[k] == selected[k] for k in ('binary', 'native_source_commit', 'native_build_sha256',
                                                       'admission_sha256', 'boot', 'driver')),
            'require the closed same-build 96K code comparison')
    return dict(selected, code_comparison_sha256=bank.signature(code))


def replay_counts(text, samples, arm):
    captures = admission.capture_routes(text, arm)
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    require(len(headers) == len(samples), 'native request boundaries changed')
    capture_id = completed = high_water = 0
    replays = []
    for request, (header, sample) in enumerate(zip(headers, samples, strict=True), 1):
        start = headers[request - 2].end() if request > 1 else 0
        frame = text[start:header.start()]
        snapshots = T4_ROUTE.findall(frame)
        route_lines = [line for line in frame.splitlines() if line.startswith('strata Q6_ROUTE ')
                       and ' phase=decode tokens=4 ' in line]
        new_capture = len(admission.PACK.findall(frame))
        require(len(snapshots) == len(route_lines) <= 1 and new_capture <= 1,
                'invalid or repeated width-four request evidence')
        if not snapshots:
            require(not new_capture, 'a new query packing capture has no complete replay receipt')
            capture_id = completed = 0
            replays.append(0)
            continue
        actual, current, started, finished = map(int, snapshots[0])
        require(actual == request and started == finished and finished > 0,
                'foreign or incomplete native width-four replay')
        if current != capture_id:
            require(current > high_water and new_capture == 1, 'cannot bind the new width-four capture')
            high_water = current
            capture_id, completed = current, 0
        else:
            require(not new_capture, 'a retained capture unexpectedly changed')
        delta = finished - completed
        require(0 <= 3 * delta <= sample['drafts_offered'], 'width-four work exceeds the actual offered drafts')
        completed = finished
        replays.append(delta)
    return captures, replays


def read_prose(root, workload_id):
    evidence = continuation.read_complete_suite(root, workload_id, workloads=(PROSE,))
    sample = evidence['samples'][-1]
    require(sample['workload'] == PROSE and (sample['read_tokens'], sample['request_sha256']) == (PROSE_READ, PROSE_BODY)
            and sample['reused_tokens'] == 0 and sample['generated_tokens'] >= 1024 and sample['drafts_offered'] >= 256,
            'the fixed sustained prose body or work changed')
    return evidence


def prose_routes(text, samples, arm):
    checked = primary.routes(text, samples, 'dflash2', workloads=(PROSE,))
    captures, replays = replay_counts(text, samples, arm)
    require(replays[-1] > 0, 'the sustained prose request must exercise width four')
    checked[PROSE]['width4_replays'] = replays[-1]
    return dict(checked, captures=captures)


def prose_decision(processes):
    pairs = speed.counterbalanced_pairs(processes, speed.ORDER)
    comparison = speed.compare_workload(pairs, PROSE)
    replay_match = [a['routes'][PROSE]['width4_replays'] == b['routes'][PROSE]['width4_replays'] for a, b in pairs]
    matched = all(x['matched_work'] and x['matched_prefill'] and replay
                  for x, replay in zip(comparison['pairs'], replay_match, strict=True))
    return dict(pairs=comparison['pairs'], width4_replays_matched=replay_match,
                audited_preservation=matched and all(statistics.median(x[key] for x in comparison['pairs']) <= 1
                    for key in ('decode_time_ratio', 'prefill_time_ratio', 'ttft_ratio')),
                draft_acceptance=[p['evidence']['samples'][-1]['drafts_accepted'] /
                                  p['evidence']['samples'][-1]['drafts_offered'] for p in processes],
                clean_speed_qualified=False, adopted=False)


def agent_routes(text, samples, arm):
    checked = agent.routes(text, samples, 'dflash2', route_details=agent_audit.signature)
    captures, replays = replay_counts(text, samples, arm)
    for sample, completed in zip(samples, replays, strict=True):
        if sample['phase'] in agent.PHASES:
            checked[agent.route_key(sample)]['width4_replays'] = completed
    return dict(checked, captures=captures)


def agent_decision(processes):
    pairs = speed.counterbalanced_pairs(processes, speed.ORDER)
    records = [agent.paired_metrics(a, b) for a, b in pairs]
    followups = [f'agent-{n}' for n in range(1, 6)]
    matched_routes = [{turn: all(a['routes'][turn][key] == b['routes'][turn][key]
                                 for key in ('executed', 'width4_replays')) for turn in row['turns']}
                      for (a, b), row in zip(pairs, records, strict=True)]
    ttft = statistics.geometric_mean(row['followup_ttft_ratio'] for row in records)
    tg = statistics.geometric_mean(row['followup_tg_ratio'] for row in records)
    matched = all(row['followup_exact'] and all(routes[turn] for turn in followups)
                  for row, routes in zip(records, matched_routes, strict=True))
    exercised = all(any(p['routes'][turn]['width4_replays'] > 0 for turn in followups) for p in processes)
    return dict(pairs=records, route_matches=matched_routes, followup_width4_exercised=exercised,
                followup_ttft_ratio=ttft, followup_tg_ratio=tg,
                audited_preservation=matched and exercised and ttft <= 1 and tg >= 1,
                matched_long_32k=all(row['turns']['32K']['matched_prefill'] and row['turns']['32K']['both_32k_fresh']
                                    and routes['32K'] for row, routes in zip(records, matched_routes, strict=True)),
                clean_speed_qualified=False, adopted=False)


def experiment(campaign):
    ctx = speed.experiment()
    ctx.KEY = f'dflash2_decode_qsa_query_pack_{campaign}_v1'
    if campaign == 'agent':
        agent.configure_agent(ctx)
        ctx.routes, ctx.protocol, ctx.evidence_reader.decide = agent_routes, AGENT_PLAN, agent_decision
        sources = (THIS, agent_audit.THIS)
    else:
        ctx.ROOT = bank.B / ctx.KEY.replace('_', '-')
        ctx.command = lambda plan: [*continuation.command(plan), '--long-generation-workload', PROSE]
        ctx.routes, ctx.protocol, ctx.evidence_reader.decide = prose_routes, PROSE_PLAN, prose_decision
        ctx.evidence_reader.read_complete_suite = read_prose
        sources = (THIS,)
    ctx.THIS, ctx.baseline = THIS, baseline
    base_environment = ctx.environment

    def environment(row, plan):
        env = base_environment(row, plan)
        require(env.get(AUDIT, '0') == '0' and not any(k in env for k in ('STRATA_TRACE', admission.build.TRIM_FLAG)),
                'unexpected inherited route audit, tracing or drafter trimming')
        return dict(env, **{AUDIT: '1'})

    ctx.environment = environment
    ctx.pins = agent.pair.prior.context.pin_reader(ctx.pins, sources)
    return ctx


if __name__ == '__main__':
    require(len(sys.argv) == 3 and sys.argv[1] in ('prose', 'agent'), 'select one workload campaign and stage')
    primary.clock.main(experiment(sys.argv.pop(1)))
