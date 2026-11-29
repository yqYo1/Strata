"""Run the existing physical context and live RESTORE plans on the AOT build."""

import fcntl
import sys
from pathlib import Path
from types import SimpleNamespace

import dflash2_primary_context as physical
import dflash2_primary_restore as restore
import dflash2_qsa_prefix_aot_qualification as qualified

bank, basis, require = physical.bank, physical.basis, physical.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
CORRECTNESS_KEY = 'dflash2_qsa_prefix_aot_physical_v1'
RESTORE_KEY = 'dflash2_qsa_prefix_aot_live_restore_v1'


def cloned_controller(reference, key):
    module = basis.core.source.device.load_module(key, reference.__file__)
    module.KEY, module.ROOT, module.THIS = key, bank.B / key.replace('_', '-'), THIS
    return module


def pin_reader(reader, controllers):
    def pinned(revision):
        pins = reader(revision)
        for name, raw in bank.stage.source.blobs(bank.P, revision, controllers):
            require((bank.P / name).read_bytes() == raw, 'changed context controller: ' + name)
            pins[name] = bank.sha(bank.P / name)
        require(set(controllers) <= pins.keys(), 'all consumed context controllers must be pinned')
        return pins

    return pinned


def experiment(mode):
    context = cloned_controller(physical, CORRECTNESS_KEY)
    context.checks = SimpleNamespace(**vars(physical.checks))
    context.checks.build = qualified.admitted_build
    context.checks.KEY, context.checks.THIS = qualified.KEY, qualified.THIS
    controllers = (THIS, physical.THIS, *qualified.CONTROLLERS)
    if mode == 'context':
        ctx = context.experiment()
        ctx.source_pins = pin_reader(ctx.source_pins, controllers)
    else:
        live = cloned_controller(restore, RESTORE_KEY)
        live.physical = context
        ctx = live.experiment()
        ctx.sources = pin_reader(ctx.sources, (*controllers, restore.THIS))
    return ctx


if __name__ == '__main__':
    mode, action = sys.argv[1:]
    steps = ('host', *physical.ORDER) if mode == 'context' else restore.ORDER
    require(sys.executable == basis.reference.model.PYTHON and mode in ('context', 'restore')
            and action in ('prepare', *steps), 'select a planned context or live RESTORE stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        session = experiment(mode)
        if action == 'prepare':
            session.prepare()
        else:
            session.run(action)
