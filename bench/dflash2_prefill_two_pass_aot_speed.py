"""Compare JIT and B570 AOT on the repaired, ordinary-warmup two-pass route."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_module_only_model as attribution
import dflash2_prefill_two_pass_aot_build as build
import dflash2_prefill_two_pass_aot_fixture as checked
import dflash2_qsa_prefix_aot_speed as previous


bank, basis, require = previous.bank, previous.basis, previous.require
bracket = attribution.bracket
speed, sweep = bracket.speed, bracket.speed.sweep
KEY = 'dflash2_prefill_two_pass_aot_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PLAN = dict(previous.PLAN, read=sweep.READ, requests_per_process=bracket.RUNS,
    work='Use both exact 253,919-token bodies after all four standard warmups in each fresh process. '
         'Hold the borrowed Attention input, pass geometry, expert and KV work, DFlash2 and cache policy fixed.',
    scope='Change only the two ordered-exp prefix images in the repaired B570 build. Match clock, provider, '
          'route and handoff work. Charge setup and warmups to launch-to-first-output.',
    decision='Require two of three wins and geometric mean below one for first PP time, client TTFT and '
             'launch-to-output. For warmed PP time and TTFT require geometric mean <=1.0025 and every '
             'ratio <=1.005. These are advancement gates. Report sustained decode and adoption separately.')


def workload_reference(reference, native):
    trace = basis.validation.committed(bank.RESULT, (attribution.KEY,))
    require(bank.signature(trace) == native['projection']['attribution']['sha256']
            and trace['binary'] == native['base_binary'] == reference['binary']
            and trace['native_build_sha256'] == native['base_build_sha256'] == reference['native_build_sha256']
            and trace['request_hashes'] == {str(sweep.READ): list(sweep.WIRES[:bracket.RUNS])},
            'use the same repaired route, attribution and committed two-pass bodies')
    return dict(module_bracket_sha256=bank.signature(trace), request_hashes=trace['request_hashes'],
                frozen_prefill_work=trace['frozen_work'], frozen_warmup=trace['frozen_warmup']), trace


def baseline():
    reference = speed.baseline(sweep)
    native = bank.previous.read(build.ROOT / 'record.json')
    require(build.legacy.retained.closed(native, 'built'), 'complete the exact repaired B570 AOT build')
    build.context().check(native)
    digest = bank.signature(build.legacy.builder.compact(native))
    workload, trace = workload_reference(reference, native)

    proofs = {}
    for case, key in (('smoke', checked.SMOKE), ('suffix', checked.SUFFIX)):
        row = checked.probe.validation.committed(checked.probe.pti.RESULT, (key,))
        outcome, = row['outcomes']
        expected = checked.reference.EXPECTED if case == 'smoke' else checked.reference.EXPECTED_SUFFIX
        require(build.legacy.retained.closed(row, 'closed') and row['build_sha256'] == digest
                and row['fixture'] == native['binaries'][checked.legacy.TARGET]
                and row['native_source_commit'] == native['native_source_commit']
                and row['reference_build_sha256'] == reference['native_build_sha256']
                and all(row[k] == reference[k] for k in ('boot', 'driver', 'runtime_manifest', 'native_validation_probe'))
                and row['tools'] == trace['collector_proof']['tools']
                and outcome['trace']['formats'] == {name: ['native'] for name in expected}
                and outcome['passed'] and not outcome['fresh_faults'],
                'require both exact-build native prefix fixtures and their measured module identities')
        proofs[key] = bank.signature(row)
        if case == 'suffix':
            require(row['smoke_evidence_sha256'] == proofs[checked.SMOKE], 'suffix proof uses a different smoke result')

    keys = ('binary', 'native_source_commit', 'native_build_sha256')
    arms = {'control': {key: reference[key] for key in keys},
            'aot': dict(binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                        native_build_sha256=digest)}
    return dict(reference, **workload, arms=arms, fixture_sha256=proofs)


def environment(row, plan):
    return bracket.environment(sweep, row, plan)


def command(plan):
    argv = sweep.command(plan)
    argv[argv.index('--runs') + 1] = str(bracket.RUNS)
    return [*argv, '--standard-warmup']


def decision(processes):
    result = previous.decision(processes)
    warm = ('subsequent_prompt_ms', 'subsequent_ttft_s')
    preserved = all(result['geomean'][key] <= 1.0025 and max(p[key] for p in result['pairs']) <= 1.005
                    for key in warm)
    return dict(result, subsequent_preserved=preserved, candidate_eligible=result['first_use_gain'] and preserved)


def experiment(variant=None):
    variant = variant or sys.modules[__name__]
    ctx = basis.core.source.device.load_module('two_pass_qsa_aot_speed', previous.__file__)
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.PLAN = variant.KEY, variant.ROOT, variant.THIS, variant.PLAN
    ctx.READ, ctx.RUNS, ctx.BUDGET = sweep.READ, bracket.RUNS, attribution.BUDGET
    ctx.baseline, ctx.environment, ctx.benchmark_command, ctx.decision = (
        variant.baseline, variant.environment, command, decision)
    ctx.PAIRED_ENV_SELECTOR = getattr(variant, 'PAIRED_ENV_SELECTOR', None)
    ctx.prefill_work = bracket.comparable_route
    ctx.request_route = getattr(variant, 'request_route', lambda text, plan: bracket.request_route(sweep, text, plan))
    ctx.pins = sweep.sweep.adapters.pin_reader(ctx.pins,
        (previous.THIS, build.THIS, checked.THIS, attribution.THIS, bracket.THIS, speed.THIS, sweep.THIS, THIS,
         *getattr(variant, 'EXTRA_SOURCES', ())))
    base_after = ctx.after_execution

    def inputs(row, plan):
        native = ctx.native_context(row, plan)
        return {'config.json': sweep.configuration(row, plan),
                'plan.json': {key: native[key] for key in ('binary', 'native_validation_probe')}}

    def observe_gate(outcome, request, stage, timestamp):
        if stage == 'begin':
            row = bank.previous.read(ctx.ROOT / 'record.json')
            plan = row['plans'][outcome['index']]
            sweep.check_pending_wire(Path(plan['root']), request, sweep.WIRES[request])
            if request == 0:
                previous.observe_gate(outcome, request, stage, timestamp)
                speed.before_timing(outcome, row, plan)
                require(outcome['warmup_history'] == row['frozen_warmup'], 'regular warmup history differs')
            outcome['request_bodies_checked_before_submit'] = request + 1

    def after_execution(outcome, row, plan):
        require(outcome['request_bodies_checked_before_submit'] == bracket.RUNS, 'every timed input must be checked')
        base_after(outcome, row, plan)

    ctx.inputs, ctx.observe_gate, ctx.after_execution = inputs, observe_gate, after_execution
    return ctx


def main(action, variant=None):
    require(sys.executable == basis.reference.model.PYTHON and
            action in ('prepare', 'host', *map(str, range(len(previous.ORDER)))), 'use pinned Python and one planned stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build.legacy.builder.guards.no_model_owners([])
        ctx = experiment(variant)
        if action == 'prepare':
            ctx.prepare()
        elif action == 'host':
            basis.comparison.host(ctx)
        else:
            ctx.run(int(action))


if __name__ == '__main__':
    action, = sys.argv[1:]
    main(action)
