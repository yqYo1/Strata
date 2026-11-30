"""Project the opt-in DFlash2 residual sweep onto the retained engine."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True

import dflash2_cold_host_build as build
import dflash2_decode_ranked_refill_build as retained_inputs
from official_model_sources import merge_delta

bank, builder, source, require = build.bank, build.builder, build.source, build.require
primary = build.primary
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_sweep_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
PATCH = '43db01c93face2fe8d50bf92e8d02970a52bfaa4'
LAYER = 'src/prefill/layer_major.inc'
BEFORE = 'c6883c85b2ff46c7e1f6b6cc2c7872ffb4a89f44bc7e97ebf7c17726dbec7aa7'
AFTER = '0f84381416f825af637e356413f9c4348f08cbc97bf6fddcb39132f510d2bdd4'
CONTROLLERS = (*build.CONTROLLERS, THIS, retained_inputs.THIS,
               'bench/dflash2_prefill_sweep_context.py', 'bench/dflash2_primary_checks.py',
               'bench/dflash2_primary_context.py', 'bench/dflash2_primary_prefill_speed.py',
               'bench/dflash2_qsa_prefix_aot_context.py')
GRID_ROOT = bank.B / 'dflash2-resident-gate-grid-model-native-v1'


def inputs(revision):
    reference, base, original, payload, controls = retained_inputs.retained_build_inputs(revision, CONTROLLERS)
    original_layer = payload[LAYER]
    updated = merge_delta(original_layer, LAYER, PATCH + '^', PATCH)
    require(base['source_files'][LAYER] == BEFORE and bank.stage.hashed({LAYER: updated})[LAYER] == AFTER
            and merge_delta(updated, LAYER, PATCH, PATCH + '^') == original_layer,
            'the DFlash2 tap admission must be the sole reversible overlay')
    payload[LAYER] = updated
    hashes = bank.stage.hashed(payload)
    require({name for name, digest in hashes.items() if base['source_files'][name] != digest} == {LAYER},
            'unexpected engine source change')

    old, new = str(primary.ROOT), str(ROOT)
    recipe = base['recipe']
    configure = [arg.replace(old, new) for arg in recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')]
            and recipe['targets'] == primary.TARGETS, 'the measured build recipe differs')
    fields = dict(source_commit=revision, native_base_commit=reference['native_source_commit'],
                  native_source_commit=PATCH, overlay_commit=PATCH, overlays={LAYER: AFTER},
                  source_files=hashes, controller_sources=controls, base_binary=reference['binary'],
                  base_build_sha256=reference['native_build_sha256'], foundation=base['foundation'],
                  external_inputs=base['external_inputs'], build_tools=base['build_tools'],
                  driver=reference['driver'], native_validation_probe=reference['native_validation_probe'],
                  recipe=dict(configure=configure, targets=recipe['targets'],
                              environment={k: v.replace(old, new) for k, v in recipe['environment'].items()}))
    return fields, payload, original, base


def prepare(ctx):
    require(not ROOT.exists() and KEY not in bank.basis.validation.committed(bank.RESULT),
            'inspect the prior sweep build state')
    require(not (GRID_ROOT / 'build').exists(), 'retire the closed Gate/Up comparison build first')
    revision = source.git(bank.P, 'rev-parse', 'HEAD').decode().strip()
    fields, payload, _, _ = inputs(revision)
    ROOT.mkdir(mode=0o700)
    for name in ('owned', 'tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    for name, content in payload.items():
        target = TREE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    row = dict(fields, stage='prepared', commands=[], active=False, passed=False, complete=False,
               ownership_closed=True,
               scope='Rebuild all targets with only the DFlash2 layer tap admitted to the opt-in residual sweep.',
               retention='Keep the validated fallback and this candidate through physical fill, RESTORE '
                         'and matched prefill timing. Review at the first failed gate or comparison closure.')
    ctx.check(row, committed=False)
    ctx.save(row)


def context():
    ctx = bank.basis.core.source.device.load_module('prefill_sweep_native_build', build.__file__)
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.OVERLAYS, ctx.inputs = KEY, ROOT, TREE, (LAYER,), inputs
    ctx.prepare = lambda: prepare(ctx)
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON, 'use the pinned build interpreter')
    context().main(action)
