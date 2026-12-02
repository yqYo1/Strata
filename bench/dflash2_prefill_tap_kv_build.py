"""Build the measured two-pass engine with one opt-in prefill KV change."""

from hashlib import sha256
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_mode16_speed as speed
import dflash2_prefill_qsa_overlay as overlay

bank, basis, require = overlay.bank, overlay.basis, overlay.require
KEY = 'dflash2_prefill_tap_kv_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
UNIT = 'src/prefill/prefill.cpp'
PATCH = 'c6630acac34028c4ad3456a58881f055c157794f'
PARENT_SHA = 'b843acf261dbbe6e0f52084f8cfe2dc650d3fc9a5cee0e66ee9ddcbeaaefc238'
PROJECTED_SHA = '3fdcf7e1bc767e6c301ff36f3840cc78670b7a784ed253c8703aefb94c535d1b'


def project(payload):
    before = payload[UNIT]
    after = overlay.merge_delta(before, UNIT, PATCH + '^', PATCH)
    hashes = bank.stage.hashed({'before': before, UNIT: after})
    require(hashes == {'before': PARENT_SHA, UNIT: PROJECTED_SHA}
            and overlay.merge_delta(after, UNIT, PATCH, PATCH + '^') == before,
            'the typed DFlash2 KV retention delta differs or does not reverse')
    return after


def inputs(revision, *, historical_controls=False):
    parent_root = overlay.TWO_PASS_BUILD_ROOT
    parent = bank.previous.read(parent_root / 'record.json')
    parent_compact = bank.builder.compact(parent)
    parent_identity = bank.signature(parent_compact)
    timing = basis.validation.committed(bank.RESULT, (speed.KEY,))
    require(overlay.reference.closed(parent, 'built')
            and parent_compact == basis.validation.committed(bank.RESULT, (overlay.TWO_PASS_BUILD_KEY,))
            and overlay.reference.closed(timing, 'closed')
            and timing['native_build_sha256'] == parent_identity
            and timing['binary'] == parent['binaries']['strata']
            and timing['decision'] == speed.decision(timing['processes']),
            'close the original two-pass comparison on the exact parent build first')

    fields, payload, original, base = overlay.build_inputs(
        revision, two_pass=True, historical_controls=historical_controls)
    require(fields['source_files'] == parent['source_files']
            and fields['native_deltas'] == parent['native_deltas']
            and fields['recipe'] == parent['recipe'],
            'cannot recover the measured two-pass source and recipe')
    for name in (THIS, speed.THIS, speed.physical.THIS):
        content = basis.validation.git('show', revision + ':' + name)
        if not historical_controls:
            require((bank.P / name).read_bytes() == content,
                    'commit the exact build controller and parent timing evaluator: ' + name)
        fields['controller_sources'][name] = sha256(content).hexdigest()

    payload[UNIT] = project(payload)
    fields['source_files'][UNIT] = fields['overlays'][UNIT] = PROJECTED_SHA
    require(bank.stage.hashed(payload) == fields['source_files'], 'another source input changed')
    recipe = fields['recipe']
    old, new = str(parent_root), str(ROOT)
    configure = [arg.replace(old, new) for arg in recipe['configure']]
    require(configure[2:5] == [new + '/source', '-B', new + '/build'], 'invalid recipe relocation')
    fields.update(native_source_commit=PATCH, overlay_commit=PATCH,
                  native_deltas=[*parent['native_deltas'], PATCH],
                  two_pass_build_sha256=parent_identity, two_pass_result_sha256=bank.signature(timing),
                  recipe=dict(configure=configure, targets=recipe['targets'],
                              environment={k: v.replace(old, new) for k, v in recipe['environment'].items()}))
    return fields, payload, original, base


def context():
    ctx = overlay.build_context(two_pass=True)
    ctx.KEY, ctx.ROOT, ctx.TREE = KEY, ROOT, ROOT / 'source'
    ctx.OVERLAYS = (*ctx.OVERLAYS, UNIT)
    ctx.inputs = inputs

    def prepare():
        require(not ROOT.exists() and KEY not in basis.validation.committed(bank.RESULT),
                'inspect the existing KV retention build before preparing')
        revision = basis.validation.git('rev-parse', 'HEAD').decode().strip()
        fields, payload, _, _ = inputs(revision)
        ROOT.mkdir(mode=0o700)
        for name in ('owned', 'tmp', 'cache'):
            (ROOT / name).mkdir(mode=0o700)
        for name, raw in payload.items():
            path = ctx.TREE / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        row = dict(fields, stage='prepared', commands=[], active=False, passed=False, complete=False,
                   ownership_closed=True, scope='Two-pass mode16 with typed DFlash2 tap KV retention.',
                   retention='Keep through matching tap/KV checks and same-build timing. Review on closure.')
        ctx.check(row, committed=False)
        ctx.save(row)

    ctx.prepare = prepare
    return ctx


def check_retained(row):
    """Recover the original controllers of a closed, committed native build."""
    require(overlay.reference.closed(row, 'built'), 'a closed native build is required for reuse')
    ctx = context()
    ctx.inputs = lambda revision: inputs(revision, historical_controls=True)
    return ctx.check(row)


if __name__ == '__main__':
    require(sys.executable == basis.reference.model.PYTHON and len(sys.argv) == 2,
            'use the pinned Python and select one KV retention build stage')
    context().main(sys.argv[1])
