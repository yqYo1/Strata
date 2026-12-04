"""Screen fixed-width DFlash2 prose with untruncated offers on the compact KV build."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_confidence_speed as confidence
import dflash2_decode_kv_compact_long_agent as qualified
import dflash2_sampled_continuation as sampled


bank, require, speed = qualified.bank, qualified.require, qualified.speed
KEY = 'dflash2_decode_kv_compact_long_weak_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('compact',)
WORKLOAD, = sampled.WORKLOADS
PROSE_KEY = 'dflash2_prefill_jit_startup_sampled_continuation_v1'
PROSE_REVISION = '95780f6d59f7f4e17196dd1531e920250abe23b8'
READ = 96274
BODY = '4ff98f9c8f91d92bdda7b0cfaca496711ada07e04f276d6d6ad0366247b4e1da'
PLAN = dict(sampled.PLAN, order=list(ORDER), confidence='0',
    scope='One fresh compact process on the exact sampled 96K prose body and four official warmups. '
          'Remove confidence truncation with --draft-conf 0. Retain spec4, the drafter, seed, JIT prefill and expert layout.',
    evidence='The archived sampled prose request accepted 61.85 percent with confidence 0.6. '
             'Earlier confidence-off prose samples accepted 31.85 to 32.49 percent at 33K. '
             'The historical 33K methods dossier accepted 90.1 percent with the default confidence.',
    decision='Pass the weak-workload screen only with the exact fresh extent, a visible answer, at least 1,024 outputs, '
             '256 offers and at most 40 percent observed acceptance. Report offered capacity and emitted yield. '
             'This is feasibility for a matched confidence-off comparison. It neither changes the default confidence '
             'nor qualifies weak acceptance under the default.')


def baseline():
    base = qualified.baseline()
    historical = bank.previous.historic(PROSE_REVISION, PROSE_KEY)
    require(historical == speed.validation.committed(bank.RESULT, (PROSE_KEY,))
            and historical['stage'] == 'closed' and historical['passed'] and historical['ownership_closed']
            and not historical['decision']['weak_band_screen'], 'require the closed default-confidence prose screen')
    process, = historical['processes']
    sample, = [s for s in process['evidence']['samples'] if s.get('workload') == WORKLOAD]
    require(sample['request_sha256'] == BODY and sample['read_tokens'] == READ
            and process['evidence']['sampling'] == sampled.SAMPLING
            and historical['dflash2_assets'] == base['dflash2_assets'], 'the sampled request or drafter changed')
    return dict(base, sampled_prose_reference_sha256=bank.signature(historical))


def experiment():
    ctx = speed.experiment()
    original_config, original_pins = ctx.configuration, ctx.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.protocol, ctx.command, ctx.baseline = PLAN, sampled.command, baseline

    def configuration(row, plan):
        cfg = original_config(row, plan)
        args = list(cfg['args'])
        flag = confidence.CONF
        require(args.count(flag) == 1 and args[args.index(flag) + 1] == confidence.REFERENCE
                and args[args.index('--spec') + 1] == '4', 'unexpected reference spec4 launch')
        args[args.index(flag) + 1] = PLAN['confidence']
        cfg = dict(cfg, args=args, user_args=[*cfg['user_args'], flag, PLAN['confidence']])
        server = speed.primary.speed.generation.model.server
        require(server.engine_args(cfg, exe=cfg['exe'], announce=False) == args,
                'the resolved launch must change only confidence')
        return cfg

    def read_suite(root, workload_id):
        evidence = sampled.read_complete_suite(root, workload_id)
        s, = [s for s in evidence['samples'] if s.get('workload') == WORKLOAD]
        require(s['read_tokens'] == READ and s['reused_tokens'] == 0 and s['request_sha256'] == BODY,
                'the fixed sampled prose body or extent changed')
        return evidence

    def routes(log, samples, arm):
        record = bank.previous.read(ROOT / 'record.json')
        checks = speed.trial.reference.jit_routes(log, samples, (WORKLOAD,), record['expert_ranking'])
        ledger = speed.replay_routes(log, arm, [s['read_tokens'] for s in samples])
        require(ledger['compact_replays'][-1] > 0, 'the sustained prose did not exercise compact decode')
        return dict(checks, replay_ledger=ledger)

    def decision(processes):
        process, = processes
        require(process['arm'] == 'compact' and process['passed'] and process['complete']
                and process['ownership_closed'] and process['native_exit_code'] == 0 and not process['fresh_faults'],
                'require the closed compact process')
        sample, = [s for s in process['evidence']['samples'] if s.get('workload') == WORKLOAD]
        require(sample['controller_eligible'] and process['evidence']['sampling'] == sampled.SAMPLING,
                'the full sampled request must qualify for agreement accounting')
        draft = confidence.draft_yield(sample)
        return dict(read_tokens=sample['read_tokens'], generated_tokens=sample['generated_tokens'],
                    actual_confidence=PLAN['confidence'], draft_yield=draft,
                    weak_band_screen=5 * draft['accepted'] <= 2 * draft['offered'], weak_case_confirmed=False,
                    decode_tps=process['evidence']['decode_rates'][WORKLOAD], comparison_qualified=False, adopted=False)

    ctx.configuration, ctx.routes = configuration, routes
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_suite, decision
    ctx.pins = qualified.agent.pair.prior.context.pin_reader(
        original_pins, (THIS, qualified.THIS, qualified.context.THIS, sampled.THIS, confidence.THIS))
    return ctx


if __name__ == '__main__':
    speed.primary.clock.main(experiment())
