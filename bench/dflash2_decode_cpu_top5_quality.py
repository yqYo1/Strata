"""Check long-context task preservation before DFlash2 CPU top-five timing."""

from dataclasses import replace
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_cpu_top5_admission as admission
import dflash2_prefill_dual_aot_continuation as retained
import dflash2_reconciliation_model as model


bank, require = model.bank, model.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
CASE = replace(model.reconciliation.RECONCILIATION, name='cpu-top5-reconciliation')
ROOT = bank.B / f'dflash2-{CASE.name}-model-v1'
ORDER = admission.ORDER
PLAN = dict(model.PLAN, order=list(ORDER),
    scope='Two fresh servers with the same native candidate, fixed resident placement, original weights and JIT '
          'prefill. Send the same held-out 35,915-token reasoning request with only the CPU tail selector varied.',
    acceptance='Require exact input and native/HTTP accounting, one checked omission marker per candidate segment, '
               'and a correct visible reconciliation answer in each arm. Preserve any failed or incomplete answer.',
    limits='This is a task screen. Report actual native generation length, draft acceptance, prompt time and TTFT. '
           'Repeated code, prose, agent, and full-context comparisons have their own gates.')


def baseline():
    reference = retained.closed_jit_baseline()
    native, digest = admission.checked_native()
    proof = admission.validation.committed(bank.RESULT, (admission.KEY,))
    require(proof['stage'] == 'closed' and proof['passed'] and proof['complete'] and proof['ownership_closed']
            and tuple(proof['outcomes']) == ORDER and all(p['passed'] and p['complete'] and p['ownership_closed']
                and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in proof['outcomes'].values())
            and proof['plan']['native_build_sha256'] == digest
            and proof['plan']['binary'] == native['binaries']['strata'] and native['base_binary'] == reference['binary'],
            'pass the same-binary native short admission before the task screen')
    return dict(reference, binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                native_build_sha256=digest, cpu_top5_admission_sha256=bank.signature(proof))


def matched(current, control):
    a, = current
    b, = control
    require(all(a[k] == b[k] for k in ('request_sha256', 'prompt_tokens', 'read_tokens', 'reused_tokens')),
            'task comparison used different prompt work')


def routes(log, samples, arm):
    route = model.routes(log, samples, 'dflash2')
    retained.jit_profile(log, bank.previous.read(ROOT / 'record.json')['expert_ranking'])
    omitted = list(map(int, admission.OMITTED.findall(log)))
    if arm == 'cpu-top5':
        require(len(omitted) == len(route['expert_work']) and sum(omitted) > 0,
                'CPU tail selection was missing from the native request segments')
    else:
        require(not omitted, 'stock process reported CPU tail omission')
    return dict(route, omitted_entries=omitted)


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and
            len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER)
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] for p in processes), 'require two independent closed task processes')
    stock, candidate = processes
    matched(candidate['evidence']['samples'], stock['evidence']['samples'])
    probes = {p['arm']: p['evidence']['observation'] for p in processes}
    preserved = all(p['answer_correct'] for p in probes.values())
    return dict(answer_correct={arm: p['answer_correct'] for arm, p in probes.items()},
                native_output_tokens={arm: p['native_generated'] for arm, p in probes.items()},
                observed_native_tg={arm: p['native_tg'] for arm, p in probes.items()},
                advance_to_repeated_speed=preserved, adopted=False)


def experiment():
    ctx = model.experiment(CASE, source=THIS, protocol=PLAN, decide=decision)
    jit = retained.jit_experiment()
    base_pins, base_config, base_current = ctx.pins, ctx.configuration, ctx.current
    ctx.ORDER, ctx.baseline, ctx.match_samples, ctx.routes = ORDER, baseline, matched, routes
    ctx.budgets = dict(ctx.budgets, wall=3600)

    def environment(row, plan):
        env = jit.environment(row, plan)
        require(admission.FLAG not in env and 'STRATA_TRACE' not in env, 'unexpected selector or timing observer')
        return dict(env, **{admission.FLAG: '1'}) if plan['arm'] == 'cpu-top5' else env

    def current(row):
        normalized = [{k: v.replace(p['root'], '<case>') for k, v in environment(row, p).items() if k != admission.FLAG}
                      for p in row['plans']]
        require(normalized[0] == normalized[1], 'another native setting changed')
        return base_current(row)

    def pins(revision):
        paths = (admission.THIS, admission.trial.THIS, admission.build.THIS)
        return retained.previous.context.pin_reader(
            lambda rev: base_pins(rev) | jit.pins(rev), paths)(revision)

    ctx.configuration = lambda row, plan: base_config(row, dict(plan, arm='dflash2'))
    ctx.command = lambda plan: [*model.command(plan, source=THIS), str(plan['index'])]
    ctx.environment, ctx.current, ctx.pins = environment, current, pins
    return ctx


if __name__ == '__main__':
    if sys.argv[1:2] == ['client']:
        _, root, port, index = sys.argv[1:]
        index = int(index)
        require(0 <= index < len(ORDER), 'unknown owned task process')
        model.collect(Path(root), int(port), case=CASE, index=index)
    else:
        model.clock.main(experiment())
