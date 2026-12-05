"""Build both dense decode C4 implementations with the retained B570 recipe."""

from pathlib import Path
import fcntl
import sys

sys.dont_write_bytecode = True
import dflash2_decode_kv_compact_long_build as previous


original = previous.original
bank, require = original.bank, original.require
KEY = 'dflash2_decode_q6_high_plane_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
TRIAL = 'bench/dflash2_decode_q6_high_plane.py'
REFERENCE = '784e7eeb5fc95f51f57a929535d1dba58b2fd4a9'
NATIVE = 'efb905fd6703316d1060722d79f2eb6778330f7a'
REFERENCE_SPEED = 'ec73f43afc7176391e5b8c3c9260b4041e0d08a9'
REFERENCE_SPEED_KEY = 'dflash2_decode_kv_compact_long_speed_v1'
COMPONENT = '8cd694dd268433fa57c4cb32165af3199d69d797'
COMPONENT_KEY = 'q6_c4_high_plane_component_v1'
SHAPES = ('6144x2560', '2560x6144', '2560x10240', '2560x12288')
KERNEL = ('src/kernels/sycl/q6_dpas_component.cpp', 'src/kernels/sycl/q6_dpas_component.hpp')
TEST_INPUTS = ('bench/sycl/q6_canonical.cpp', 'tools/sycl/q6_canonical_component.py')
CHANGED = {*KERNEL, *TEST_INPUTS, 'src/core/verify.cpp', 'include/strata/core/verify.hpp',
           'include/strata/core/verify_window_policy.hpp', 'tests/core/verify_window_policy_test.cpp'}


def inputs(revision, *, launch_check=False):
    prior = bank.previous.read(previous.ROOT / 'record.json')
    receipt = original.builder.compact(prior)
    fallback = prior['binaries']['strata']
    speed = bank.previous.historic(REFERENCE_SPEED, REFERENCE_SPEED_KEY)
    require(original.legacy.retained.closed(prior, 'built')
            and receipt == original.validation.committed(bank.RESULT, (previous.KEY,))
            and prior['native_source_commit'] == REFERENCE and prior['recipe']['targets'] == original.TARGETS
            and speed['stage'] == 'closed' and speed['ownership_closed'] and not speed['active']
            and speed['decision']['eligible_for_qualification'] and speed['binary'] == fallback
            and speed['native_build_sha256'] == bank.signature(receipt),
            'require the exact retained width-four engine and matched speed evidence')
    require(Path(fallback['path']).stat().st_size == fallback['bytes']
            and bank.sha(fallback['path']) == fallback['sha256'], 'retain the measured width-four engine')
    native, foundation = original.historical_foundation(expected=prior['foundation'])
    require(native['external_inputs'] == prior['external_inputs']
            and prior['driver'] == original.builder.guards.driver_guard()
            and all(bank.sha(path) == digest for path, digest in prior['build_tools'].items()),
            'toolchain or driver changed since the reference build')

    component = bank.previous.historic(COMPONENT, COMPONENT_KEY)
    decision = component['decision']
    require(component['stage'] == 'closed' and component['complete'] and component['passed']
            and component['ownership_closed'] and not component['active']
            and not decision['model_speed_qualified'] and not decision['inference_adopted']
            and tuple(decision['eligible_shapes']) == SHAPES
            and [len(p['samples']) for p in component['timing']] == [40, 40, 40]
            and all(0 < ratio < 1 for cell in decision['cells'].values()
                    for ratio in cell['candidate_over_reference_process_ratios']),
            'require the closed high-plane component comparison and all four winning shapes')
    measured = dict(original.source.blobs(bank.P, component['project']['revision'], (*KERNEL, *TEST_INPUTS)))
    old_pins = prior['source_files']
    payload = dict(original.source.blobs(bank.P, NATIVE, old_pins))
    pins = bank.stage.hashed(payload)
    require(set(pins) == set(old_pins)
            and {name for name, digest in old_pins.items() if pins[name] != digest} == CHANGED
            and all(payload[name] == raw for name, raw in measured.items()),
            'only the high-plane C4 component, dispatcher and matching controls may differ')
    controls = dict(original.source.blobs(bank.P, revision, (THIS, TRIAL)))
    if not launch_check:
        require(all((bank.P / name).read_bytes() == raw for name, raw in controls.items()),
                'commit the exact high-plane build and trial controllers')
    payload.update(controls)
    pins.update(bank.stage.hashed(controls))

    old, new = str(previous.ROOT), str(ROOT)
    recipe = prior['recipe']
    finalizations = prior['projection']['extra_aot_finalizations']
    configure = [arg.replace(old, new) for arg in recipe['configure']]
    require(configure[2:5] == [str(ROOT / 'source'), '-B', str(ROOT / 'build')]
            and finalizations == [list(original.legacy.FINALIZATION)],
            'relocate the exact dual-image reference recipe')
    fields = dict(source_commit=revision, native_source_commit=NATIVE, source_files=pins,
                  controller_sources={name: pins[name] for name in (*prior['controller_sources'], THIS, TRIAL)},
                  foundation=foundation, driver=prior['driver'], external_inputs=prior['external_inputs'],
                  build_tools=prior['build_tools'], base_binary=fallback, base_build_sha256=bank.signature(receipt),
                  component_sha256=bank.signature(component),
                  projection=dict(extra_aot_finalizations=finalizations,
                                  native_base=REFERENCE,
                                  component_evidence=COMPONENT, width4_speed_evidence=REFERENCE_SPEED),
                  recipe=dict(configure=configure, targets=recipe['targets'], environment={
                      name: value.replace(old, new) for name, value in recipe['environment'].items()}))
    return fields, payload, native, prior


def context():
    ctx = bank.basis.core.source.device.load_module('dflash2_q6_high_plane_build', original.__file__)
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.inputs = KEY, ROOT, ROOT / 'source', inputs
    ctx.REQUIRED = (*ctx.REQUIRED, *KERNEL)
    return ctx


def check_launch(record):
    ctx = context()
    require(ctx.legacy.retained.closed(record, 'built')
            and all(str(ctx.TREE / path) not in record['actual_inputs'][group]
                    for path in (THIS, TRIAL) for group in bank.previous.ACTUAL),
            'a launcher correction requires a sealed build with independent native inputs')
    # Check the immutable build snapshot and actual inputs. The run separately
    # pins the corrected launch controllers before it can execute this image.
    ctx.inputs = lambda revision: inputs(revision, launch_check=True)
    ctx.check(record)
    return ctx.builder.compact(record)


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'configure', 'compile'),
            'use the pinned interpreter and one build stage')
    ctx = context()
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ctx.builder.guards.no_model_owners([])
        ctx.builder.KEY, ctx.builder.ROOT, ctx.builder.TARGETS = KEY, ROOT, ctx.TARGETS
        ctx.builder.check, ctx.builder.save = ctx.check, ctx.save
        if action == 'prepare':
            ctx.legacy.KEY, ctx.legacy.ROOT, ctx.legacy.TREE = KEY, ROOT, ctx.TREE
            ctx.legacy.inputs, ctx.legacy.check, ctx.legacy.save = inputs, ctx.check, ctx.save
            ctx.legacy.prepare(scope='Rebuild the complete width-four engine with both measured dense C4 paths.',
                retention='Keep the measured width-four fallback through bounded parity and matched serving tests. '
                          'Retire the unused generation after verifying exact source and recipe recovery.')
        else:
            ctx.builder.execute(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
