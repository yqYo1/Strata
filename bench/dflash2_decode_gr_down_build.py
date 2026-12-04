"""Build the isolated decode down-projection test on the qualified SYCL image."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_query_drafter_build as retained_build
from official_model_sources import merge_delta


bank, require = retained_build.bank, retained_build.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_gr_down_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
PATCH = 'e92ed21c0208aefe624fae3f0ffbbcd8062e40fa'
TARGET = 'sycl_fused_gr_test'
PROJECTED = {
    'include/strata/kernels/fused_gr.hpp': 'f90b45fda36dc3034e763e30cac4dfb55831f7363d1d25c4614f6ffd9f90481d',
    'src/kernels/sycl/fused_gr.cpp': '5bef49b5c10d07abedb721f2521ea30046bb77d3bc326ffd3ef79680a283d4db',
    'tests/sycl/fused_gr.cpp': 'e7e4559168fde4a94f531c53b16e1b55fa86ef2e5747de91a23ed6ed79f14c1c',
}


def context():
    load = bank.basis.core.source.device.load_module
    ctx = load('dflash2_decode_gr_down_native', bank.P / retained_build.THIS)
    ctx.KEY, ctx.ROOT, ctx.TREE = KEY, ROOT, ROOT / 'source'
    ctx.TARGETS = [*ctx.primary.TARGETS, TARGET]
    ctx.CONTROLLERS = (*ctx.CONTROLLERS, THIS)

    def inputs(revision, *, historical=False):
        fields, payload, original = ctx.retained_inputs(revision, historical=historical)
        before = PATCH + '^'
        changed = {name: merge_delta(payload[name], name, before, PATCH) for name in PROJECTED}
        require(bank.stage.hashed(changed) == PROJECTED
                and all(merge_delta(data, name, PATCH, before) == payload[name] for name, data in changed.items()),
                'require the reversible decode down delta and exact parity fixture')
        payload.update(changed)
        fields.update(native_source_commit=PATCH, overlays=PROJECTED, source_files=bank.stage.hashed(payload))
        return fields, payload, original

    ctx.inputs = inputs
    return ctx


def main(action):
    ctx = context()
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder = ctx.builder
        builder.guards.no_model_owners([])
        builder.ROOT, builder.KEY, builder.TARGETS = ROOT, KEY, ctx.TARGETS
        builder.check, builder.save = ctx.check, ctx.save
        if action == 'prepare':
            prior = bank.B / 'dflash2-decode-route-snapshot-native-v1' / 'build' / 'strata'
            require(not prior.exists(), 'retire the closed routing capture image before building another')
            ctx.prepare(scope='Exact DFlash2 base and reversible down-only co-tile. Production dispatch remains stock.',
                        retention='Temporary additional build for the traced four-row parity check. Review at closure.')
        else:
            builder.execute(action)


if __name__ == '__main__':
    require(sys.executable == bank.basis.reference.model.PYTHON and len(sys.argv) == 2
            and sys.argv[1] in ('prepare', 'configure', 'compile'), 'use the pinned Python and one build stage')
    main(sys.argv[1])
