"""Rebuild the measured DFlash2 JIT image with opt-in verifier-width clocks."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_owned_kv_stage_build as parent


bank, basis, require = parent.bank, parent.basis, parent.require
KEY = 'dflash2_decode_width_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
SEGMENTS = 'd1ba6bc77ac5c8f37bf05e9ef6539f17106b99aa'
REQUEST = '7c3c01b254226c10e450b090d2270a0e3c9718bb'
PATCHES = {
    'include/strata/sycl/decode_segment_clocks.hpp': (
        SEGMENTS, '35919618f47f219468aeb654a4eb87b332184bbe56536ed397a5f55360cda4f9'),
    'src/core/verify.cpp': (
        SEGMENTS, 'd2a59000f105397113f0f6868363de24f554b90ce98ca53a36a9b91ddb43e449'),
    'src/program/generate.cpp': (
        REQUEST, 'd5e3b8a863168f8f8fad15a1c2acf573e5cfa55db0602f5639e49763e4e4aca3'),
}
CONTINUATION = 'dflash2_prefill_two_pass_aot_continuation_control_v1'
EVIDENCE = 'd1bc81cb5b941b671aca961ccbe6bd762a239935'


def inputs(revision):
    archive = parent.observer.parent.overlay
    measured = bank.previous.read(parent.ROOT / 'record.json')
    compact = bank.builder.compact(measured)
    identity = bank.signature(compact)
    timing = bank.previous.historic(EVIDENCE, CONTINUATION)
    control = timing['processes'][0]
    require(archive.reference.closed(measured, 'built')
            and compact == basis.validation.committed(bank.RESULT, (parent.KEY,))
            and measured['binaries']['strata'] == timing['binary']
            and timing['native_build_sha256'] == identity
            and control['passed'] and control['complete'] and control['postconditions_complete']
            and control['ownership_closed']
            and control['native_exit_code'] == 0 and not control['fresh_faults'],
            'require the exact repaired JIT build with a closed 96K control')
    binary = measured['binaries']['strata']
    require(bank.sha(binary['path']) == binary['sha256'], 'the measured JIT executable changed')
    fields, payload, original, base = parent.inputs(measured['source_commit'])
    require(fields['source_files'] == bank.stage.hashed(payload) == measured['source_files']
            and fields['recipe'] == measured['recipe']
            and fields['native_deltas'] == measured['native_deltas'],
            'recover the exact JIT source and recipe')

    projected = {}
    for name, (patch, expected) in PATCHES.items():
        before = payload[name]
        archived_path = parent.ROOT / 'source' / name
        require(measured['actual_inputs']['compiled'].get(str(archived_path)) == measured['source_files'][name]
                and archived_path.read_bytes() == before, 'the actual compiled preimage changed: ' + name)
        after = archive.merge_delta(before, name, patch + '^', patch)
        require(bank.stage.hashed({name: after})[name] == expected
                and archive.merge_delta(after, name, patch, patch + '^') == before,
                'the measured verifier observer delta differs or does not reverse: ' + name)
        projected[name] = after

    payload.update(projected)
    hashes = bank.stage.hashed(projected)
    require(bank.stage.hashed(payload) == measured['source_files'] | hashes, 'another native input changed')
    controller = basis.validation.git('show', revision + ':' + THIS)
    require((bank.P / THIS).read_bytes() == controller, 'commit the exact verifier-width build controller')
    old, new = str(parent.ROOT), str(ROOT)
    recipe = measured['recipe']
    configure = [arg.replace(old, new) for arg in recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')], 'invalid JIT recipe relocation')
    fields.update(source_commit=revision, native_source_commit=REQUEST, overlay_commit=REQUEST,
                  native_deltas=[*measured['native_deltas'], SEGMENTS, REQUEST],
                  source_files=measured['source_files'] | hashes, overlays=fields['overlays'] | hashes,
                  controller_sources=fields['controller_sources'] | bank.stage.hashed({THIS: controller}),
                  observer_parent_build_sha256=identity, continuation_control_commit=EVIDENCE,
                  recipe=dict(configure=configure, targets=recipe['targets'],
                              environment={k: v.replace(old, new) for k, v in recipe['environment'].items()}))
    return fields, payload, original, base


def context():
    ctx = parent.context()
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.inputs = KEY, ROOT, TREE, inputs
    ctx.OVERLAYS = tuple(dict.fromkeys((*ctx.OVERLAYS, *PATCHES)))

    def prepare():
        require(not ROOT.exists() and KEY not in basis.validation.committed(bank.RESULT),
                'inspect the existing verifier-width generation before preparation')
        revision = basis.validation.git('rev-parse', 'HEAD').decode().strip()
        row, payload, _, _ = inputs(revision)
        ROOT.mkdir(mode=0o700)
        for name in ('owned', 'tmp', 'cache'):
            (ROOT / name).mkdir(mode=0o700)
        for name, raw in payload.items():
            path = TREE / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        row.update(stage='prepared', commands=[], active=False, passed=False, complete=False,
                   ownership_closed=True,
                   scope='Independent request-total and bounded graph observers on the measured DFlash2 JIT source.',
                   retention='Retain through the matched request and graph brackets. Retire after attribution closes.')
        ctx.check(row, committed=False)
        ctx.save(row)

    ctx.prepare = prepare
    return ctx


if __name__ == '__main__':
    require(sys.executable == basis.reference.model.PYTHON and len(sys.argv) == 2,
            'use the pinned Python and select prepare, configure or compile')
    context().main(sys.argv[1])
