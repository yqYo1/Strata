"""Qualify the exact two-group decode executable at the physical context boundary."""

import fcntl
from pathlib import Path
import sys
from types import SimpleNamespace

import dflash2_primary_checks as fixture
import dflash2_primary_context as physical
import dflash2_primary_restore as restore
import dflash2_qsa_prefix_aot_context as adapters
import dflash2_resident_gate_grid_continuation as timing

bank, basis, require = timing.bank, timing.primary.basis, timing.require
validation = basis.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
TIMING_RESULT = 'f3dc50a9e5af70a9592147222869cb42e9376174'
CHECKS = 'dflash2_resident_gate_grid_checks_v1'
CONTEXT = 'dflash2_resident_gate_grid_physical_v1'
RESTORE = 'dflash2_resident_gate_grid_live_restore_v1'
CONTROLLERS = (THIS, adapters.THIS, fixture.THIS, physical.THIS, timing.THIS,
               timing.admission.THIS, timing.admission.build.HERE, timing.admission.build.component.HERE)


def admitted_build():
    measured = validation.committed(bank.RESULT, (timing.KEY,))
    live = bank.previous.read(timing.ROOT / 'record.json')
    require(measured == bank.previous.historic(TIMING_RESULT, timing.KEY)
            and timing.retained.closed(live, 'closed') and timing.retained.closed(measured, 'closed')
            and all(live[k] == measured[k] for k in ('processes', 'decision', 'binary', 'native_source_commit',
                                                     'native_build_sha256', 'boot', 'driver'))
            and measured['decision'] == timing.decision(measured['processes'])
            and measured['decision']['repeated_decode_gain'] and not measured['decision']['adopted'],
            'require the closed matched 96K diagnostic with repeatable gain')
    native, build_identity = timing.admission.native_build()
    reference = timing.retained.baseline()
    require(measured['native_build_sha256'] == build_identity
            and measured['native_source_commit'] == native['native_source_commit']
            and measured['binary'] == native['binaries']['strata']
            and native['projection']['base_binary'] == reference['binary']
            and native['projection']['base_receipt_sha256'] == reference['native_build_sha256']
            and all(live[k] == reference[k] for k in ('boot', 'driver', 'runtime_manifest', 'native_validation_probe')),
            'use the same qualified native engine and runtime as the paired benchmark')
    return native, reference['native_validation_probe']


def fixtures(action):
    ctx = adapters.cloned_controller(fixture, CHECKS)
    ctx.THIS, ctx.build = THIS, admitted_build
    sources = adapters.pin_reader(lambda _: {}, CONTROLLERS)
    if action == 'prepare':
        original_save = ctx.save

        def save_preparation(row):
            row['qualification_sources'] = sources(row['controller_commit'])
            row['timing_result'] = TIMING_RESULT
            original_save(row)

        ctx.save = save_preparation
        ctx.prepare()
    else:
        row = bank.previous.read(ctx.ROOT / 'record.json')
        require(row['timing_result'] == TIMING_RESULT
                and row['qualification_sources'] == sources(row['controller_commit']),
                'keep the exact same-build fixture inputs')
        ctx.execute(action)


def experiment(mode):
    context = adapters.cloned_controller(physical, CONTEXT)
    context.THIS = THIS
    context.checks = SimpleNamespace(**vars(physical.checks))
    context.checks.KEY, context.checks.build = CHECKS, admitted_build
    context.PLAN = dict(physical.PLAN,
                        scope='Same build as both measured decode arms. Enable two groups in the original '
                              'standalone copy-writer fixtures. The final physical slot has zero output room.')
    if mode == 'context':
        ctx = context.experiment()
        ctx.source_pins = adapters.pin_reader(ctx.source_pins, CONTROLLERS)
        original_evidence = ctx.evidence

        def evidence(*args):
            result = original_evidence(*args)
            require(result['same_fixture_output_ids'], 'standalone handoff output changed')
            return result

        ctx.evidence = evidence
    else:
        live = adapters.cloned_controller(restore, RESTORE)
        live.THIS, live.physical = THIS, context
        live.PLAN = dict(restore.PLAN, scope='Repeat the checked live A/B/A+suffix protocol with two groups enabled.')
        ctx = live.experiment()
        ctx.sources = adapters.pin_reader(ctx.sources, (*CONTROLLERS, restore.THIS))
    original_environment = ctx.environment

    def environment(row, case):
        env = original_environment(row, case)
        require(timing.admission.FLAG not in env, 'unexpected inherited resident selector')
        return dict(env, **{timing.admission.FLAG: '2'})

    ctx.environment = environment
    return ctx


def main(mode, action):
    require(sys.executable == basis.reference.model.PYTHON and mode in ('fixtures', 'context', 'restore'),
            'use the pinned interpreter and qualification mode')
    stages = {'fixtures': fixture.ORDER, 'context': ('host', *physical.ORDER), 'restore': restore.ORDER}
    require(action in ('prepare', *stages[mode]), 'select one planned stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if mode == 'fixtures':
            fixtures(action)
        else:
            ctx = experiment(mode)
            ctx.prepare() if action == 'prepare' else ctx.run(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
