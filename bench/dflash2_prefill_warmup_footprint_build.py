"""Build the measured two-pass engine with the DFlash2 allocation observer."""

from hashlib import sha256
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_tap_kv_build as parent


bank, basis, require = parent.bank, parent.basis, parent.require
KEY = 'dflash2_prefill_warmup_footprint_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PATCH = 'ea44c3e0cee0cbd58a307517c7caf5ea796bfbb6'
CHANGED = ('include/strata/sycl/runtime.hpp', 'src/sycl/runtime.cpp',
           'src/program/generate.cpp', 'tests/sycl/dflash2.cpp')
WARMUP = 'dflash2_prefill_mode16_warmup_memory_v3'


def inputs(revision):
    measured = bank.previous.read(parent.ROOT / 'record.json')
    compact = bank.builder.compact(measured)
    require(parent.overlay.reference.closed(measured, 'built')
            and compact == basis.validation.committed(bank.RESULT, (parent.KEY,)),
            'require the exact measured parent engine')
    warmup = basis.validation.committed(bank.RESULT, (WARMUP,))
    require(warmup['stage'] == 'closed' and warmup['passed'] and warmup['ownership_closed']
            and not warmup['active'] and warmup['binary'] == measured['binaries']['strata']
            and warmup['native_build_sha256'] == bank.signature(compact) and warmup['decision']['repeated_increase'],
            'require both repeated warmup residency differences on the parent binary')
    fields, payload, original, base = parent.inputs(measured['source_commit'], historical_controls=True)
    require(all(fields[k] == measured[k] for k in ('source_files', 'native_deltas', 'recipe'))
            and bank.stage.hashed(payload) == measured['source_files'], 'parent source or recipe changed')
    for name in CHANGED:
        before = payload[name]
        after = parent.overlay.merge_delta(before, name, PATCH + '^', PATCH)
        require(after != before and parent.overlay.merge_delta(after, name, PATCH, PATCH + '^') == before,
                'observer patch does not reverse against the exact parent: ' + name)
        payload[name] = after
        fields['source_files'][name] = fields['overlays'][name] = sha256(after).hexdigest()
    require(bank.stage.hashed(payload) == fields['source_files'], 'another native input changed')
    controller = basis.validation.git('show', revision + ':' + THIS)
    require((bank.P / THIS).read_bytes() == controller, 'commit the exact observer build controller')
    fields['controller_sources'][THIS] = sha256(controller).hexdigest()
    recipe = fields['recipe']
    old, new = str(parent.ROOT), str(ROOT)
    configure = [arg.replace(old, new) for arg in recipe['configure']]
    require(configure[2:5] == [new + '/source', '-B', new + '/build'], 'unexpected CMake recipe relocation')
    fields.update(source_commit=revision, native_source_commit=PATCH, overlay_commit=PATCH,
                  native_deltas=[*measured['native_deltas'], PATCH], measured_parent_sha256=bank.signature(compact),
                  warmup_result_sha256=bank.signature(warmup),
                  recipe=dict(configure=configure, targets=recipe['targets'],
                              environment={k: v.replace(old, new) for k, v in recipe['environment'].items()}))
    return fields, payload, original, base


def context():
    ctx = parent.context()
    ctx.KEY, ctx.ROOT, ctx.TREE = KEY, ROOT, ROOT / 'source'
    ctx.OVERLAYS = tuple(dict.fromkeys((*ctx.OVERLAYS, *CHANGED)))
    ctx.inputs = inputs

    def prepare():
        require(not ROOT.exists() and KEY not in basis.validation.committed(bank.RESULT),
                'inspect the existing observer generation before building')
        revision = basis.validation.git('rev-parse', 'HEAD').decode().strip()
        fields, payload, _, _ = inputs(revision)
        ROOT.mkdir(mode=0o700)
        for name in ('owned', 'tmp', 'cache'):
            (ROOT / name).mkdir(mode=0o700)
        for name, raw in payload.items():
            target = ctx.TREE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        row = dict(fields, stage='prepared', commands=[], active=False, passed=False, complete=False,
                   ownership_closed=True,
                   scope='Full rebuild of the measured two-pass image with the bounded device footprint observer.',
                   retention='Temporary third generation for the fixture and same-work warmup observation. '
                             'Keep both qualified phase references and retire this observer on attribution closure.')
        ctx.check(row, committed=False)
        ctx.save(row)

    ctx.prepare = prepare
    return ctx


if __name__ == '__main__':
    require(sys.executable == basis.reference.model.PYTHON and len(sys.argv) == 2,
            'use the pinned Python and select prepare, configure or compile')
    context().main(sys.argv[1])
