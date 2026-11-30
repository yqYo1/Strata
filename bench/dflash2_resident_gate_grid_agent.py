"""Measure same-engine DFlash2 agent-session preservation with two resident groups."""

from pathlib import Path
import statistics

import dflash2_resident_gate_grid_continuation as grid
import dflash2_resident_gate_grid_qualification as qualification
import dflash2_seeded_qsa_agent as agent

bank, require, validation = grid.bank, grid.require, grid.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_resident_gate_grid_agent_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('0', '2', '2', '0', '0', '2')
PLAN = dict(order=list(ORDER), workload=agent.WORKLOAD,
            scope='The existing pinned bench.sh --long --think agent suite and nominal 32K request. '
                  'Three pairs of fresh servers with live prefix reuse and the same executable.',
            selection='Match prefill and decode work on all six turns. Require reused tokens on all '
                      'follow-ups. Compare follow-up TTFT and TG using the existing agent reader and '
                      'report prompt time and TTFT independently for every turn. Preserve agent '
                      'prefill time, follow-up TTFT and follow-up TG at paired geometric means.',
            stop='Stop on a changed input, incomplete session, excluded timing, runtime error, new Xe fault '
                 'or unclosed owner. Retain all completed samples. Weak draft and adoption are separate.')


def baseline():
    row = grid.baseline()
    physical = validation.committed(bank.RESULT, (qualification.CONTEXT,))
    restored = validation.committed(bank.RESULT, (qualification.RESTORE,))
    require(all(grid.retained.closed(c, 'closed') and all(c[k] == row[k] for k in (
        'native_source_commit', 'native_build_sha256', 'boot', 'driver')) for c in (physical, restored)),
        'complete the same-build physical-context and live RESTORE checks')
    require(physical['outcomes']['full-copy']['final_slot_consumed']
            and all(c['passed'] and not c['fresh_faults'] for c in restored['outcomes'].values())
            and restored['binary'] == row['binary'], 'physical boundary or restored generation did not qualify')
    return dict(row, candidate_physical_sha256=bank.signature(physical),
                candidate_live_restore_sha256=bank.signature(restored))


def routes(text, samples, arm):
    return dict(agent.routes(text, samples, 'dflash2'),
                captures=grid.admission.capture_routes(text, arm))


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER)
            and all(p['complete'] and p['passed'] and p['ownership_closed']
                    and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes),
            'require six independently closed native processes in the committed order')
    pairs = [agent.paired_metrics(processes[a], processes[b]) for a, b in ((0, 1), (3, 2), (4, 5))]
    agent_turns = [p['turns'][f'agent-{i}'] for p in pairs for i in range(6)]
    matched = all(p['followup_exact'] for p in pairs) and all(t['matched_decode'] for t in agent_turns)
    ttft = statistics.geometric_mean(p['followup_ttft_ratio'] for p in pairs)
    tg = statistics.geometric_mean(p['followup_tg_ratio'] for p in pairs)
    prefill = statistics.geometric_mean(t['prefill_time_ratio'] for t in agent_turns)
    return dict(pairs=pairs, matched_agent_work=matched, agent_prefill_time_ratio=prefill,
                followup_ttft_ratio=ttft, followup_tg_ratio=tg,
                agent_preserved=matched and prefill <= 1 and ttft <= 1 and tg >= 1,
                matched_long_32k=all(p['turns']['32K']['both_32k_fresh'] and p['turns']['32K']['matched_prefill']
                                     for p in pairs), adopted=False)


def experiment():
    ctx = grid.experiment()
    configured = ctx.configuration
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.ORDER, ctx.WORKLOAD_ID = KEY, ROOT, THIS, ORDER, agent.WORKLOAD
    ctx.baseline, ctx.protocol, ctx.command, ctx.routes = baseline, PLAN, agent.command, routes
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = agent.read_suite, decision

    def configuration(row, case):
        cfg = agent.live_cache.set_live_cache(configured(row, case))
        args = agent.model.server.engine_args(cfg, exe=cfg['exe'], announce=False)
        for flag, value in (('--prompt-cache', '1'), ('--prompt-cache-every', '0'), ('--prompt-cache-root', '0'),
                            ('--turn-token', '-1'), ('--conversation-cache-mib', '0')):
            require(args.count(flag) == 1 and args[args.index(flag) + 1] == value,
                    'unexpected effective agent setting: ' + flag)
        return dict(cfg, args=args)

    ctx.configuration = configuration
    ctx.pins = qualification.adapters.pin_reader(ctx.pins, (THIS, qualification.THIS, agent.THIS,
                                                           agent.live_cache.THIS, *agent.official.DOCS))
    return ctx


if __name__ == '__main__':
    grid.clock.main(experiment())
