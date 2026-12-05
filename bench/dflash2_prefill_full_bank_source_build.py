"""Build the retained DFlash2 engine with only the full-bank host source change."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_cold_host_build as build
import dflash2_decode_ranked_refill_build as retained
from official_model_sources import merge_delta

bank, builder, source, require = build.bank, build.builder, build.source, build.require
primary, basis = build.primary, bank.basis
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_full_bank_source_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
LAYER = 'src/prefill/layer_major.inc'
PATCH = '59301d4fa77d3e1810671f4e1e1dabd1c0450120'
SOURCE_BEFORE = 'c6883c85b2ff46c7e1f6b6cc2c7872ffb4a89f44bc7e97ebf7c17726dbec7aa7'
SOURCE_AFTER = '753b229260967e6c19282dc69db1e9460252af04014382deae5ff03837ce7fcb'
LIVE_COMPARISON = '1176d7509'
LIVE_KEY = 'dflash2_prefill_sweep_live_restore_v1'
SWEEP_ROOT = bank.B / 'dflash2-prefill-sweep-native-v1'
CONTROLLERS = (*build.CONTROLLERS, retained.THIS, THIS, 'bench.sh',
               'tools/strata_bench.py', 'bench/dflash2_primary_prefill_speed.py',
               'bench/dflash2_prefill_full_bank_source_context.py',
               'bench/dflash2_primary_context.py', 'bench/dflash2_qsa_prefix_aot_context.py')


def inputs(revision, *, historical_controls=False):
    reference, base, original, payload, controls = retained.retained_build_inputs(
        revision, CONTROLLERS, historical_controls=historical_controls)
    live = bank.previous.historic(LIVE_COMPARISON, LIVE_KEY)
    ordinary = live['outcomes']['near-copy']
    require(live['stage'] == 'closed' and live['passed'] and live['ownership_closed'] and not live['active']
            and ordinary['native_exit_code'] == 0 and not ordinary['fresh_faults']
            and ordinary['requests'][0]['attention_store']['host_rows'] == 131038
            and ordinary['requests'][0]['attention_store']['window_mode'] == 10, 'recover the closed ordinary shape evidence')
    require(base['native_source_commit'] == retained.BASE and base['source_files'][LAYER] == SOURCE_BEFORE,
            'retained layer source does not match the pinned base')
    before = payload[LAYER]
    after = merge_delta(before, LAYER, PATCH + '^', PATCH)
    require(bank.stage.hashed({LAYER: after})[LAYER] == SOURCE_AFTER, 'projected layer digest differs')
    require(merge_delta(after, LAYER, PATCH, PATCH + '^') == before, 'the full-bank delta does not reverse exactly')
    files = bank.stage.hashed(dict(payload, **{LAYER: after}))
    require(files.keys() == base['source_files'].keys() and
            {name for name, digest in files.items() if base['source_files'][name] != digest} == {LAYER},
            'another native input changed')
    payload[LAYER] = after
    prior, current = str(primary.ROOT), str(ROOT)
    recipe = base['recipe']
    configure = [arg.replace(prior, current) for arg in recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')] and recipe['targets'] == primary.TARGETS,
            'relocate only the qualified native recipe paths')
    fields = dict(source_commit=revision, native_base_commit=retained.BASE, native_source_commit=PATCH,
                  overlay_commit=PATCH, source_files=files, overlays={LAYER: SOURCE_AFTER},
                  controller_sources=controls, baseline_evidence=LIVE_COMPARISON,
                  base_binary=reference['binary'], base_build_sha256=reference['native_build_sha256'],
                  foundation=base['foundation'], external_inputs=base['external_inputs'], build_tools=base['build_tools'],
                  driver=reference['driver'], native_validation_probe=reference['native_validation_probe'],
                  recipe=dict(configure=configure, targets=recipe['targets'],
                              environment={k: v.replace(prior, current) for k, v in recipe['environment'].items()}))
    return fields, payload, original, base


def prepare(ctx):
    require(not ROOT.exists() and KEY not in basis.validation.committed(bank.RESULT), 'inspect the prior attempt')
    require(not (SWEEP_ROOT / 'build').exists(), 'close the sweep comparison and review its generation before building')
    revision = source.git(bank.P, 'rev-parse', 'HEAD').decode().strip()
    fields, payload, _, _ = inputs(revision)
    ROOT.mkdir(mode=0o700)
    for name in ('owned', 'tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    for name, raw in payload.items():
        target = TREE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    row = dict(fields, stage='prepared', commands=[], active=False, passed=False, complete=False,
               ownership_closed=True, scope='Hold the qualified primary engine fixed outside the host source selection.',
               retention='Keep the primary fallback and this candidate for paired full-bank source correctness and speed.')
    ctx.check(row, committed=False)
    ctx.save(row)


def context(*, historical_controls=False):
    ctx = basis.core.source.device.load_module('prefill_full_bank_native_build', build.__file__)
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.OVERLAYS = KEY, ROOT, TREE, (LAYER,)
    ctx.inputs = lambda revision: inputs(revision, historical_controls=historical_controls)
    ctx.prepare = lambda: prepare(ctx)
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON, 'use the pinned build interpreter')
    context().main(action)
