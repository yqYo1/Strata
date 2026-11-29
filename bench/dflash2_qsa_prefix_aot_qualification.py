"""Run the existing handoff fixtures on the eligible AOT candidate."""

import fcntl
import sys
from pathlib import Path

import dflash2_primary_checks as reference
import dflash2_qsa_prefix_aot_build as build
import dflash2_qsa_prefix_aot_speed as timing

bank, require = reference.bank, reference.require
KEY = 'dflash2_qsa_prefix_aot_checks_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
CONTROLLERS = (THIS, reference.THIS, timing.THIS, build.THIS)


def admitted_build():
    row = bank.previous.read(timing.ROOT / 'record.json')
    committed = bank.basis.validation.committed(bank.RESULT, (timing.KEY,))
    require(build.retained.closed(row, 'closed') and timing.basis.compact(row) == committed
            and row['decision'] == timing.decision(row['processes']) and row['decision']['candidate_eligible'],
            'complete the paired AOT comparison and pass its progression criteria')
    candidate = bank.previous.read(build.ROOT / 'record.json')
    require(build.retained.closed(candidate, 'built'), 'require the measured candidate build')
    foundation = build.check(candidate)
    identity = {'binary': candidate['binaries']['strata'], 'native_source_commit': candidate['native_source_commit'],
                'native_build_sha256': bank.signature(reference.builder.compact(candidate))}
    require(row['arms']['aot'] == identity
            and all(p['binary'] == identity['binary'] and p['native_source_commit'] == identity['native_source_commit']
                    for p in row['processes'] if p['arm'] == 'aot')
            and row['native_validation_probe'] == foundation['native_validation_probe'],
            'candidate image, source or validated runtime differs from the comparison')
    return candidate, foundation['native_validation_probe']


def pinned_controllers(revision):
    source = bank.stage.source
    files = dict(source.blobs(bank.P, revision, CONTROLLERS))
    require(set(files) == set(CONTROLLERS) and
            all((bank.P / name).read_bytes() == raw for name, raw in files.items()),
            'restore the exact qualification controllers from their committed source')
    return bank.stage.hashed(files)


def checks(action):
    ctx = bank.basis.core.source.device.load_module('qsa_aot_handoff_checks', reference.__file__)
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.build = ROOT, KEY, THIS, admitted_build
    if action == 'prepare':
        save = ctx.save

        def save_prepared(row):
            row['controllers'] = pinned_controllers(row['controller_commit'])
            save(row)

        ctx.save = save_prepared
        ctx.prepare()
    else:
        row = bank.previous.read(ROOT / 'record.json')
        require(row['controllers'] == pinned_controllers(row['controller_commit']),
                'the qualification controller inventory differs')
        ctx.execute(action)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', *reference.ORDER),
            'use the pinned interpreter and one planned handoff-check stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reference.builder.guards.no_model_owners([])
        checks(action)
