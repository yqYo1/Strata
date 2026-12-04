"""Rebuild the audited width-four model with a separate width-two decode opt-in."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_kv_compact_long_build as previous


bank, require = previous.bank, previous.require
original = previous.original
source, validation = original.source, original.validation
KEY = 'dflash2_decode_kv_compact_width2_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ADMISSION = 'bench/dflash2_decode_kv_compact_width2_admission.py'
COMPONENT = '74dc41a9dd51532178c70b66c4d7da462f7c9f37'
COMPONENT_KEY = 'decode_kv_compact_width2_v1'
WIDTH4_SOURCE = '784e7eeb5fc95f51f57a929535d1dba58b2fd4a9'
WIDTH4_SPEED = 'ec73f43afc7176391e5b8c3c9260b4041e0d08a9'
WIDTH4_SPEED_KEY = 'dflash2_decode_kv_compact_long_speed_v1'


def inputs(revision):
    prior = bank.previous.read(previous.ROOT / 'record.json')
    prior_receipt = original.builder.compact(prior)
    fallback = prior['binaries']['strata']
    speed = bank.previous.historic(WIDTH4_SPEED, WIDTH4_SPEED_KEY)
    require(original.legacy.retained.closed(prior, 'built')
            and prior_receipt == validation.committed(bank.RESULT, (previous.KEY,))
            and prior['native_source_commit'] == WIDTH4_SOURCE
            and prior['recipe']['targets'] == original.TARGETS
            and speed['stage'] == 'closed' and speed['ownership_closed']
            and speed['decision']['eligible_for_qualification']
            and speed['binary'] == fallback and speed['native_build_sha256'] == bank.signature(prior_receipt),
            'require the exact width-four model with its closed matched speed result')
    require(Path(fallback['path']).stat().st_size == fallback['bytes']
            and bank.sha(fallback['path']) == fallback['sha256'], 'retain the measured width-four model')
    native, foundation = original.historical_foundation(expected=prior['foundation'])
    require(native['external_inputs'] == prior['external_inputs']
            and prior['driver'] == original.builder.guards.driver_guard()
            and all(bank.sha(path) == digest for path, digest in prior['build_tools'].items()),
            'toolchain or GPU driver changed since the width-four build')

    component = bank.previous.historic(COMPONENT, COMPONENT_KEY)
    require(component['stage'] == 'closed' and component['complete'] and component['passed']
            and component['ownership_closed'] and not component['model_qualified']
            and component['plan']['model_resolver_commit'] == WIDTH4_SOURCE
            and component['decision']['eligible_for_model_check'] and len(component['processes']) == 11
            and all(p['passed'] and p['ownership_closed'] and not p['fresh_faults'] for p in component['processes']),
            'require the exact closed, eligible width-two component result')
    measured = dict(source.blobs(bank.P, component['source_commit'], original.KV_UNITS))
    old_pins = prior['source_files']
    require(bank.stage.hashed(measured) == {name: old_pins[name] for name in original.KV_UNITS},
            'measured width-two and width-four serving resolver sources must agree')
    controllers = (*prior['controller_sources'], THIS, ADMISSION)
    paths = (*original.legacy.primary.PREFIXES, *controllers)
    pins = source.pin(bank.P, paths)['source_sha256']
    payload = dict(source.blobs(bank.P, revision, pins))
    require(bank.stage.hashed(payload) == pins and set(pins) - set(old_pins) == {THIS, ADMISSION}
            and not set(old_pins) - set(pins)
            and {name for name, digest in old_pins.items() if pins[name] != digest} == previous.CHANGED,
            'isolate the width-two selector, caller and host control from the prior build')

    old, new = str(previous.ROOT), str(ROOT)
    recipe = prior['recipe']
    configure = [arg.replace(old, new) for arg in recipe['configure']]
    require(configure[2:5] == [str(ROOT / 'source'), '-B', str(ROOT / 'build')],
            'relocate the measured configure recipe')
    fields = dict(source_commit=revision, native_source_commit=revision, source_files=pins,
                  controller_sources={name: pins[name] for name in controllers},
                  foundation=foundation, driver=prior['driver'], external_inputs=prior['external_inputs'],
                  build_tools=prior['build_tools'], base_binary=fallback, base_build_sha256=bank.signature(prior_receipt),
                  component_sha256=bank.signature(component),
                  projection=dict(extra_aot_finalizations=[list(original.legacy.FINALIZATION)],
                                  component_evidence=COMPONENT, width4_speed_evidence=WIDTH4_SPEED),
                  recipe=dict(configure=configure, targets=recipe['targets'], environment={
                      key: value.replace(old, new) for key, value in recipe['environment'].items()}))
    return fields, payload, native, prior


def context():
    cfg = bank.basis.core.source.device.load_module('dflash2_compact_width2_builder', original.__file__)
    cfg.KEY, cfg.ROOT, cfg.TREE, cfg.inputs = KEY, ROOT, ROOT / 'source', inputs
    return cfg


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'configure', 'compile'),
            'use the pinned interpreter and a build stage')
    cfg = context()
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg.builder.guards.no_model_owners([])
        cfg.builder.KEY, cfg.builder.ROOT, cfg.builder.TARGETS = KEY, ROOT, cfg.TARGETS
        cfg.builder.check, cfg.builder.save = cfg.check, cfg.save
        if action == 'prepare':
            cfg.legacy.KEY, cfg.legacy.ROOT, cfg.legacy.TREE = KEY, ROOT, cfg.TREE
            cfg.legacy.inputs, cfg.legacy.check, cfg.legacy.save = inputs, cfg.check, cfg.save
            cfg.legacy.prepare(
                scope='Keep existing opt-in width four. Add width two only through long2 on the same complete build.',
                retention='Keep the verified width-four image for long live reuse and weak drafting. Keep the dual-image '
                          'rollback for both comparisons. Retire the width-two generation after a failed model gate, '
                          'or select the succeeding generation after the model and context comparisons.')
        else:
            cfg.builder.execute(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
