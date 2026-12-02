"""Rebuild the measured two-pass engine with both ordered-exp prefill images."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_two_pass_aot_build as previous


bank, legacy, require = previous.bank, previous.legacy, previous.require
builder, source, validation = legacy.builder, previous.source, bank.basis.validation
KEY = 'dflash2_prefill_dual_aot_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PATCH = '8daac5da910e72b3ecbffe01cf08ec005099fe60'
CALLER = 'src/prefill/layer_major.inc'
HEADER = 'include/strata/kernels/qsa_bf16_prefix.hpp'
OVERLAYS = {
    legacy.RULES: '1ca402ac4e774ef690be1d2e264bbda10eae70714db2f3219683aee0ca0e6514',
    legacy.UNIT: '3013c83fce269817819cf303aa5a47dfb831b5f4a74e56fb465228ff871521e3',
    HEADER: 'eb1d88f282251126440fabaa12f7871e69b498f669537b8a38182baac3a88c1c',
    CALLER: 'e12fae79b92877fd074f9d79071eb7d6a464dc28213d1c3f41e876e469744d7f',
}
SPEED = 'dflash2_prefill_two_pass_aot_speed_v1'
SUSTAINED = 'dflash2_prefill_two_pass_aot_continuation_v1'


def inputs(revision):
    old = bank.previous.read(previous.ROOT / 'record.json')
    build = builder.compact(old)
    speed = validation.committed(bank.RESULT, (SPEED,))
    sustained = validation.committed(bank.RESULT, (SUSTAINED,))
    require(legacy.retained.closed(old, 'built') and build == validation.committed(bank.RESULT, (previous.KEY,))
            and legacy.retained.closed(speed, 'closed') and speed['decision']['first_use_gain']
            and speed['arms']['aot']['native_build_sha256'] == bank.signature(build)
            and speed['arms']['aot']['binary'] == sustained['candidate'] == old['binaries']['strata']
            and not sustained['decision']['decode_preserved'], 'recover the measured prefill gain and decode screen')
    fields, original, native, base = previous.inputs(revision)
    require(bank.stage.hashed(original) == old['source_files'] and fields['recipe'] == old['recipe'],
            'recover the original measured AOT source and recipe')
    merge = previous.repaired.observer.parent.overlay.merge_delta
    projected = {path: merge(original[path], path, PATCH + '^', PATCH) for path in OVERLAYS}
    require(bank.stage.hashed(projected) == OVERLAYS and all(
        merge(projected[path], path, PATCH, PATCH + '^') == original[path] for path in OVERLAYS),
        'the four prefill deltas must reverse against the original source')

    controller = validation.git('show', revision + ':' + THIS)
    require(controller == (bank.P / THIS).read_bytes(), 'commit the exact dual-image build controller')
    fields['controller_sources'][THIS] = bank.sha(bank.P / THIS)
    fields.update(native_source_commit=PATCH, source_files=old['source_files'] | OVERLAYS)
    fields['projection'].update(dual_image_overlays=OVERLAYS, measured_aot_build_sha256=bank.signature(build),
                                speed_sha256=bank.signature(speed), sustained_sha256=bank.signature(sustained))
    recipe = fields['recipe']
    start, end = str(previous.ROOT), str(ROOT)
    configure = [arg.replace(start, end) for arg in recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')], 'the dual-image recipe relocation differs')
    fields['recipe'] = dict(configure=configure, targets=recipe['targets'], environment={
        key: value.replace(start, end) for key, value in recipe['environment'].items()})
    return fields, original | projected, native, base


def context():
    ctx = previous.context()
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.inputs = KEY, ROOT, TREE, inputs
    check = ctx.check

    def checked(row, committed=True):
        native = check(row, committed=committed)
        if row['stage'] == 'built':
            compiled = row['actual_inputs']['compiled']
            require(all(compiled.get(str(TREE / path)) == OVERLAYS[path]
                        for path in (CALLER, HEADER, legacy.UNIT)), 'the changed prefill sources were not compiled')
        return native

    ctx.check = checked
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON
            and action in ('prepare', 'configure', 'compile'), 'select a declared dual-image build stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        ctx = context()
        legacy.KEY, legacy.ROOT, legacy.TREE = KEY, ROOT, TREE
        legacy.inputs, legacy.check = inputs, ctx.check
        builder.KEY, builder.ROOT, builder.TARGETS = KEY, ROOT, legacy.TARGETS
        builder.check, builder.save = ctx.check, legacy.save
        if action == 'prepare':
            legacy.prepare(scope='Keep both B570 AOT and JIT ordered-exp prefill images on the measured two-pass source.',
                           retention='Keep through paired prefix and retained-page fixtures. Review at the first failed '
                                     'gate or when selecting the matched same-image prefill and decode comparisons.')
        else:
            builder.execute(action)
