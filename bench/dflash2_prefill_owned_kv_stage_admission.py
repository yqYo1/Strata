"""Check near-capacity DFlash2 admission after the standard warmup history."""

import fcntl
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_prefill_mode16_continuation as native
import dflash2_prefill_mode16_continuation_run as previous
import dflash2_prefill_owned_kv_stage_warmup as repaired
import prefill_split_continuation as frontend


bank, basis, require = repaired.bank, repaired.basis, repaired.require
clock, warmup = previous.clock, repaired.warmup
KEY = 'dflash2_prefill_owned_kv_stage_admission_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
FRONTEND = Path(frontend.__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('standard',)
PLAN = dict(previous.PLAN, order=list(ORDER), warmup='standard',
            scope='On the repaired B570 image, replay the four official warmups and then the exact fresh '
                  '249,857-token code request with thinking. Preserve the previous long prompt, placement, '
                  'sampling, K8/V8 storage and Attention copy policy.',
            gate='Require both repaired warmup reuse proofs, the standard request identities and matched '
                 'prior long body, both GPU-resident prefill passes, actual admission memory and a '
                 'normal thinking plus answer output of at least 1,024 tokens. Record whether acceptance stays strong.',
            comparisons='Compare the actual admission reserve with the old failed standard history '
                        'and the old successful chat-only history. Record PP, TTFT and decode individually. '
                        'This single diagnostic history does not qualify repeatable model speed.')


def baseline():
    proof = repaired.baseline()
    warm = basis.validation.committed(bank.RESULT, (repaired.KEY,))
    require(repaired.build.observer.parent.overlay.reference.closed(warm, 'closed')
            and warm['decision']['lifetime_screen_passed'] and warm['binary'] == proof['binary']
            and warm['native_build_sha256'] == proof['native_build_sha256'],
            'require repeated same-build allocation reuse before exercising full model admission')
    short = basis.validation.committed(bank.RESULT, (previous.KEY,))
    refused = basis.validation.committed(bank.RESULT, (previous.PREVIOUS_KEY,))
    require(repaired.build.observer.parent.overlay.reference.closed(short, 'closed')
            and refused == bank.previous.historic(previous.FAILED_WARMUP_TRIAL, previous.PREVIOUS_KEY)
            and refused['stage'] == 'failed' and not refused['active']
            and short['binary'] == refused['binary'] and short['kv_policy'] == refused['kv_policy'] == 'aligned',
            'preserve the exact earlier successful and refused histories')
    return dict(proof, kv_policy='aligned', prior_body_sha256=short['prior_body_sha256'],
                standard_warmup_sha256=bank.signature(warm), chat_history_sha256=bank.signature(short),
                refused_history_sha256=bank.signature(refused))


def command(plan):
    return [*previous.command(bank.P, plan), '--standard-warmup']


def read_complete(root, workload_id):
    row = bank.previous.read(ROOT / 'record.json')
    evidence = frontend.read_complete_suite(root, workload_id, workloads=(previous.WORKLOAD,),
        input_case=native.INPUT_CASE, maximum_output=native.MAX_OUTPUT, standard_warmup=True)
    samples = evidence['samples']
    for sample, (phase, run, read, generated, body) in zip(samples[:-1], warmup.REQUESTS, strict=True):
        require((sample['phase'], sample['run'], sample['read_tokens'], sample['generated_tokens'],
                 sample['reused_tokens'], sample['request_sha256']) == (phase, run, read, generated, 0, body),
                'standard warmup work differs from the original admission history')
    long = samples[-1]
    require(long['workload'] == previous.WORKLOAD and long['read_tokens'] == native.READ
            and long['request_sha256'] == row['prior_body_sha256'][previous.WORKLOAD],
            'the continuation did not submit the original exact long payload')
    return evidence


def decision(processes):
    result = previous.decision(processes)
    return dict(result, strong_acceptance_observed=result['draft_acceptance'] >= .60,
                model_admission_observed=True, clean_speed_qualified=False)


def experiment():
    ctx = clock.experiment()
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.ORDER = KEY, ROOT, THIS, ORDER
    ctx.WORKLOAD_ID, ctx.protocol = previous.WORKLOAD_ID, PLAN
    ctx.baseline, ctx.configuration, ctx.environment = baseline, previous.sweep.configuration, previous.environment
    ctx.command = command
    ctx.pins = warmup.sweep.sweep.adapters.pin_reader(repaired.experiment().pins,
        (THIS, FRONTEND, previous.THIS, previous.CLIENT_CHECK))
    ctx.routes = lambda text, samples, _: native.routes(text, samples, kv_policy='aligned')
    ctx.evidence_reader = SimpleNamespace(read_complete_suite=read_complete, decide=decision)
    return ctx


if __name__ == '__main__':
    ctx = experiment()
    if sys.argv[1:] == ['host']:
        require(sys.executable == basis.reference.model.PYTHON, 'use the pinned Python')
        with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            bank.builder.guards.no_model_owners([])
            basis.comparison.host(ctx,
                additional_checks=lambda owner, row, env, python:
                    previous.host_regressions(bank.P, owner, row, env, python))
    else:
        clock.main(ctx)
