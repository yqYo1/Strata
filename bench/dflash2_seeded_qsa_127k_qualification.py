"""Qualify the seeded ordered-exp AOT build after its ready-server speed screen."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_early_capacity as capacity
import dflash2_prefill_ple_early_restore as restore
import dflash2_qsa_prefix_aot_context as context
import dflash2_qsa_prefix_aot_qualification as fixtures
import dflash2_seeded_qsa_127k as timing

bank, basis, require = timing.bank, timing.basis, timing.require
build = timing.speed.build
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
SPEED_COMMIT = 'cfcfd400e5b774f63fb354e9e691be28c9e62aa6'
CHECKS = 'dflash2_seeded_qsa_127k_checks_v1'
PHYSICAL = 'dflash2_seeded_qsa_127k_physical_v1'
RESTORE = 'dflash2_seeded_qsa_127k_restore_v1'
CHECK_INPUTS = (THIS, timing.THIS, build.THIS, fixtures.THIS, fixtures.reference.THIS, context.THIS)


def admitted():
    row = bank.previous.read(timing.ROOT / 'record.json')
    result = bank.previous.historic(SPEED_COMMIT, timing.KEY)
    require(build.legacy.retained.closed(row, 'closed')
            and basis.compact(row) == result == basis.validation.committed(bank.RESULT, (timing.KEY,))
            and row['decision'] == timing.decision(row['processes'])
            and row['decision']['request_advance'] and not row['decision']['adopted'],
            'require the closed ready-server performance gate from the exact campaign')
    candidate = bank.previous.read(build.ROOT / 'record.json')
    require(build.legacy.retained.closed(candidate, 'built'), 'require the sealed ordered-exp AOT build')
    foundation = build.check(candidate)
    identity = {k: row['arms']['aot'][k] for k in ('binary', 'native_source_commit', 'native_build_sha256')}
    require(identity == dict(binary=candidate['binaries']['strata'],
                             native_source_commit=candidate['native_source_commit'],
                             native_build_sha256=bank.signature(build.builder.compact(candidate)))
            and row['native_validation_probe'] == foundation['native_validation_probe']
            and all(p['binary'] == identity['binary'] and p['native_source_commit'] == identity['native_source_commit']
                    for p in row['processes'] if p['arm'] == 'aot'),
            'the tested image, source or validated runtime differs')
    return candidate, row


def admitted_build():
    candidate, row = admitted()
    return candidate, row['native_validation_probe']


def prerequisites(_native_context=None):
    candidate, row = admitted()
    checked = basis.validation.committed(bank.RESULT, (CHECKS,))
    require(build.legacy.retained.closed(checked, 'restore_passed')
            and checked['build_sha256'] == row['arms']['aot']['native_build_sha256']
            and tuple(x['step'] for x in checked['results']) == fixtures.reference.ORDER
            and all(x['passed'] and x['ownership_closed'] and not x['fresh_faults'] for x in checked['results']),
            'complete the same-build transfer, extent, tap and snapshot fixtures')
    baseline = dict(row, **row['arms']['aot'])
    return candidate, baseline, bank.signature(basis.compact(row))


def checks(action):
    module = context.cloned_controller(fixtures, CHECKS)
    module.THIS = THIS
    module.CONTROLLERS = CHECK_INPUTS
    module.admitted_build = admitted_build
    module.checks(action)


def physical(action):
    module = context.cloned_controller(capacity, PHYSICAL)
    module.THIS = THIS
    module.prerequisites = prerequisites
    module.PLAN = dict(capacity.PLAN, scope='Exact ordered-exp AOT build with early PLE enabled. '
                       'Use the existing 16385-input and physical 262144-input standalone controls.')
    runner = module.experiment()
    runner.source_pins = context.pin_reader(runner.source_pins, (*CHECK_INPUTS, capacity.THIS))
    runner.prepare() if action == 'prepare' else runner.run(action)


def live_restore(action):
    prepare, run = restore.experiment(
        key=RESTORE, root=bank.B / RESTORE.replace('_', '-'), physical_key=PHYSICAL,
        prerequisites=prerequisites, extra_sources=CHECK_INPUTS)
    prepare() if action == 'prepare' else run(action)


if __name__ == '__main__':
    mode, action = sys.argv[1:]
    stages = {
        'fixtures': (checks, fixtures.reference.ORDER),
        'context': (physical, ('host', *capacity.physical.ORDER)),
        'restore': (live_restore, restore.ORDER),
    }
    require(sys.executable == basis.reference.model.PYTHON and mode in stages
            and action in ('prepare', *stages[mode][1]), 'select one planned qualification stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        stages[mode][0](action)
