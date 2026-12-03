"""Check long-context task preservation before DFlash2 CPU top-five timing."""

from dataclasses import replace
from functools import partial
from pathlib import Path
import re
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
MASS_CASE = replace(CASE, name='cpu-tail-mass-reconciliation')
MASS_ROOT = bank.B / f'dflash2-{MASS_CASE.name}-model-v1'
MASS_ORDER = (*ORDER, 'mass-1-16')
MASS_BUDGET = '0.0625'
MASS_MARKER = re.compile(r'^strata serve: DFLASH2_CPU_TAIL_MASS fraction=([^ ]+) omitted_entries=(\d+)$', re.M)
PLAN = dict(model.PLAN, order=list(ORDER),
    scope='Two fresh servers with the same native candidate, fixed resident placement, original weights and JIT '
          'prefill. Send the same held-out 35,915-token reasoning request with only the CPU tail selector varied.',
    acceptance='Require exact input and native/HTTP accounting, one checked omission marker per candidate segment, '
               'and a correct visible reconciliation answer in each arm. Preserve any failed or incomplete answer.',
    limits='This is a task screen. Report actual native generation length, draft acceptance, prompt time and TTFT. '
           'Repeated code, prose, agent, and full-context comparisons have their own gates.')
MASS_PLAN = dict(PLAN, order=list(MASS_ORDER), max_removed_weight_fraction=float(MASS_BUDGET),
    scope='Three independent cold servers on the weighted-tail build. Compare stock, fixed rank and a one-sixteenth '
          'weight budget on the same held-out 35,915-token thinking request.',
    acceptance='Require a correct visible answer, at least 1,024 native outputs and exact API and native '
               'accounting in every arm. Require actual omission and the exact budget in the weighted arm.',
    limits='Use this single request per arm for task admission. Record native TG, output length, draft work, '
           'client TTFT and completion time as individual observations. Repeated performance uses its own plan.')


def baseline(weighted=False):
    reference = retained.closed_jit_baseline()
    if weighted:
        native, digest, _ = admission.checked_weighted_native()
        key, order = admission.MASS_KEY, admission.MASS_ORDER
        proof_field = 'cpu_tail_mass_admission_sha256'
    else:
        native, digest = admission.checked_native()
        key, order = admission.KEY, ORDER
        proof_field = 'cpu_top5_admission_sha256'
    proof = admission.validation.committed(bank.RESULT, (key,))
    require(proof['stage'] == 'closed' and proof['passed'] and proof['complete'] and proof['ownership_closed']
            and tuple(proof['outcomes']) == order and all(p['passed'] and p['complete'] and p['ownership_closed']
                and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in proof['outcomes'].values())
            and proof['plan']['native_build_sha256'] == digest
            and proof['plan']['binary'] == native['binaries']['strata'] and native['base_binary'] == reference['binary'],
            'pass the same-binary native short admission before the task screen')
    return dict(reference, binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                native_build_sha256=digest, **{proof_field: bank.signature(proof)})


def matched(current, control):
    a, = current
    b, = control
    require(all(a[k] == b[k] for k in ('request_sha256', 'prompt_tokens', 'read_tokens', 'reused_tokens')),
            'task comparison used different prompt work')


def routes(log, samples, arm, weighted=False):
    route = model.routes(log, samples, 'dflash2')
    root = MASS_ROOT if weighted else ROOT
    retained.jit_profile(log, bank.previous.read(root / 'record.json')['expert_ranking'])
    omitted = list(map(int, admission.OMITTED.findall(log)))
    mass_records = MASS_MARKER.findall(log)
    require(log.count('strata serve: DFLASH2_CPU_TAIL_MASS ') == len(mass_records),
            'malformed CPU tail weight marker')
    if weighted and arm == 'mass-1-16':
        require(not omitted and len(mass_records) == len(route['expert_work'])
                and all(fraction == MASS_BUDGET for fraction, _ in mass_records),
                'the requested CPU tail mass was not used in each native segment')
        omitted = [int(count) for _, count in mass_records]
        require(sum(omitted) > 0, 'no weighted CPU tail work was omitted')
        return dict(route, omitted_entries=omitted, max_removed_weight_fraction=float(MASS_BUDGET))
    require(not mass_records, 'unexpected CPU tail weight selector')
    if arm == 'cpu-top5':
        require(len(omitted) == len(route['expert_work']) and sum(omitted) > 0,
                'CPU tail selection was missing from the native request segments')
    else:
        require(not omitted, 'stock process reported CPU tail omission')
    return dict(route, omitted_entries=omitted)


def decision(processes, weighted=False):
    order = MASS_ORDER if weighted else ORDER
    require(tuple(p['arm'] for p in processes) == order and
            len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(order)
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] for p in processes), 'require all independent closed task processes')
    stock, *candidates = processes
    for candidate in candidates:
        matched(candidate['evidence']['samples'], stock['evidence']['samples'])
    probes = {p['arm']: p['evidence']['observation'] for p in processes}
    preserved = all(p['answer_correct'] for p in probes.values())
    verdict = dict(answer_correct={arm: p['answer_correct'] for arm, p in probes.items()},
                   native_output_tokens={arm: p['native_generated'] for arm, p in probes.items()},
                   observed_native_tg={arm: p['native_tg'] for arm, p in probes.items()},
                   advance_to_repeated_speed=preserved, adopted=False)
    if weighted:
        samples = {p['arm']: p['evidence']['samples'][0] for p in processes}
        verdict.update(client_ttft_s={arm: sample['ttft_s'] for arm, sample in samples.items()},
                       client_completion_s={arm: sample['total_s'] for arm, sample in samples.items()},
                       advance_to_repeated_speed=preserved and
                       all(p['native_generation_long_enough'] for p in probes.values()))
    return verdict


def experiment(weighted=False):
    case, order, protocol = (MASS_CASE, MASS_ORDER, MASS_PLAN) if weighted else (CASE, ORDER, PLAN)
    ctx = model.experiment(case, source=THIS, protocol=protocol, decide=partial(decision, weighted=weighted))
    jit = retained.jit_experiment()
    base_pins, base_config, base_current = ctx.pins, ctx.configuration, ctx.current
    ctx.ORDER, ctx.baseline = order, partial(baseline, weighted=weighted)
    ctx.match_samples, ctx.routes = matched, partial(routes, weighted=weighted)
    ctx.budgets = dict(ctx.budgets, wall=3600)

    def environment(row, plan):
        env = jit.environment(row, plan)
        require(admission.FLAG not in env and 'STRATA_TRACE' not in env, 'unexpected selector or timing observer')
        selection = {'cpu-top5': '1', 'mass-1-16': f'mass={MASS_BUDGET}'}.get(plan['arm'])
        return dict(env, **{admission.FLAG: selection}) if selection is not None else env

    def current(row):
        normalized = [{k: v.replace(p['root'], '<case>') for k, v in environment(row, p).items() if k != admission.FLAG}
                      for p in row['plans']]
        require(all(env == normalized[0] for env in normalized), 'another native setting changed')
        return base_current(row)

    def pins(revision):
        paths = (admission.THIS, admission.trial.THIS, admission.build.THIS)
        if weighted:
            paths += (admission.mass_trial.THIS,)
        return retained.previous.context.pin_reader(
            lambda rev: base_pins(rev) | jit.pins(rev), paths)(revision)

    ctx.configuration = lambda row, plan: base_config(row, dict(plan, arm='dflash2'))
    ctx.command = lambda plan: [*model.command(plan, source=THIS), str(plan['index']),
                                *(['weighted'] if weighted else [])]
    ctx.environment, ctx.current, ctx.pins = environment, current, pins
    return ctx


if __name__ == '__main__':
    if sys.argv[1:2] == ['client']:
        _, root, port, index, *selection = sys.argv[1:]
        require(selection in ([], ['weighted']), 'unknown task workload')
        case, order = (MASS_CASE, MASS_ORDER) if selection else (CASE, ORDER)
        index = int(index)
        require(0 <= index < len(order), 'unknown owned task process')
        model.collect(Path(root), int(port), case=case, index=index)
    else:
        weighted = sys.argv[1:2] == ['--weighted']
        if weighted:
            del sys.argv[1]
        model.clock.main(experiment(weighted))
