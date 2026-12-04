"""Build the bounded expert snapshot on the qualified DFlash2 source image."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_query_drafter_build as retained_build
from official_model_sources import merge_delta


bank, require = retained_build.bank, retained_build.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_route_snapshot_native_v2'
ROOT = bank.B / KEY.replace('_', '-')
PATCH = 'cf6a54f964f15d8a4b3bbf4301fa4b614f7cfa41'
LAYER_PATCH = 'e1ef69fdfb6d75405a40e04b07b6ada9153d0d4e'
LAYER = 18
VERIFY = 'src/core/verify.cpp'
ORIGINAL_PROJECTED = {
    VERIFY: '95929f6c93f9ffe07d42270f4927e602f244951b6e5242f9e7c22e1d0d4bc7e2',
    'include/strata/sycl/decode_segment_clocks.hpp': '5f6f0619a6b8f08cc9d0fa584b1c33c3bcca6a7d5fbfd6af728de03286b01adb',
}
PROJECTED = ORIGINAL_PROJECTED | {VERIFY: 'a2ce85378056376c98cfecea977a2405f0f08f8178747de8312568d4f84a1895'}


def overlay(payload):
    before = PATCH + '^'
    changed = {name: merge_delta(payload[name], name, before, PATCH) for name in ORIGINAL_PROJECTED}
    require(bank.stage.hashed(changed) == ORIGINAL_PROJECTED
            and all(merge_delta(content, name, PATCH, before) == payload[name] for name, content in changed.items()),
            'the snapshot must be the reversible two-file delta on the retained engine')
    original = changed[VERIFY]
    layer_before = LAYER_PATCH + '^'
    changed[VERIFY] = merge_delta(original, VERIFY, layer_before, LAYER_PATCH)
    require(bank.stage.hashed(changed) == PROJECTED
            and merge_delta(changed[VERIFY], VERIFY, LAYER_PATCH, layer_before) == original,
            'the selected layer must be a reversible delta on the qualified layer-2 snapshot')
    return changed


def context():
    load = bank.basis.core.source.device.load_module
    ctx = load('decode_route_snapshot_native', bank.P / retained_build.THIS)
    ctx.KEY, ctx.ROOT, ctx.TREE = KEY, ROOT, ROOT / 'source'
    ctx.TARGETS = list(ctx.primary.TARGETS)
    ctx.CONTROLLERS = (*ctx.CONTROLLERS, THIS)

    def inputs(revision, *, historical=False):
        fields, payload, original = ctx.retained_inputs(revision, historical=historical)
        changed = overlay(payload)
        payload.update(changed)
        fields.update(native_source_commit=LAYER_PATCH, overlays=PROJECTED, source_files=bank.stage.hashed(payload))
        return fields, payload, original

    ctx.inputs = inputs
    return ctx


if __name__ == '__main__':
    require(sys.executable == bank.basis.reference.model.PYTHON and len(sys.argv) == 2
            and sys.argv[1] in ('prepare', 'configure', 'compile'),
            'use the pinned Python and one declared snapshot build stage')
    action = sys.argv[1]
    ctx = context()
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder = ctx.builder
        builder.guards.no_model_owners([])
        builder.ROOT, builder.KEY, builder.TARGETS = ROOT, KEY, ctx.TARGETS
        builder.check, builder.save = ctx.check, ctx.save
        if action == 'prepare':
            ctx.prepare(scope='Layer-18 decode snapshot on the qualified DFlash2 source and recipe.',
                        retention='Temporary third native image for the fixed-routing capture. Preserve both phase '
                                  'references and retire this image after the capture closes.')
        else:
            builder.execute(action)
