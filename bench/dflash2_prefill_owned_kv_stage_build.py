"""Rebuild the measured warmup observer with the SYCL KV staging lifetime fix."""

from hashlib import sha256
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_warmup_footprint_build as observer


bank, basis, require = observer.bank, observer.basis, observer.require
KEY = 'dflash2_prefill_owned_kv_stage_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PATCH = '6d2326c53'
UNIT = 'src/prefill/prefill.cpp'
REFERENCE = 'dflash2_prefill_warmup_footprint_v1'
PROJECTED_SHA256 = 'f54eb490dcaff28af59481a39d5c8db649ca45b9d05dc6d4beeac096438f8f82'
RETAINED_DELTA = 276825088


def inputs(revision):
    measured = bank.previous.read(observer.ROOT / 'record.json')
    compact = bank.builder.compact(measured)
    identity = bank.signature(compact)
    require(observer.parent.overlay.reference.closed(measured, 'built')
            and compact == basis.validation.committed(bank.RESULT, (observer.KEY,)),
            'recover the exact completed diagnostic build')
    comparison = basis.validation.committed(bank.RESULT, (REFERENCE,))
    require(observer.parent.overlay.reference.closed(comparison, 'closed')
            and comparison['binary'] == measured['binaries']['strata']
            and comparison['native_build_sha256'] == identity and comparison['decision']['attribution_eligible']
            and len(comparison['decision']['pairs']) == 2
            and all([p['end_delta_from_chat_bytes'] for p in pair['registered_changes']]
                    == [0, RETAINED_DELTA, 2 * RETAINED_DELTA, 3 * RETAINED_DELTA]
                    for pair in comparison['decision']['pairs']),
            'require both measured series of retained owned stages')
    fields, payload, original, base = observer.inputs(measured['source_commit'])
    require(all(fields[k] == measured[k] for k in ('source_files', 'native_deltas', 'recipe'))
            and bank.stage.hashed(payload) == measured['source_files'], 'diagnostic source or recipe changed')
    before = payload[UNIT]
    merge = observer.parent.overlay.merge_delta
    projected = merge(before, UNIT, PATCH + '^', PATCH)
    digest = sha256(projected).hexdigest()
    require(digest == PROJECTED_SHA256 and merge(projected, UNIT, PATCH, PATCH + '^') == before,
            'the lifetime change does not reverse on the measured prefill source')
    payload[UNIT] = projected
    fields['source_files'][UNIT] = fields['overlays'][UNIT] = digest
    require(bank.stage.hashed(payload) == fields['source_files'], 'another native input changed')
    controller = basis.validation.git('show', revision + ':' + THIS)
    require((bank.P / THIS).read_bytes() == controller, 'commit the exact KV stage controller')
    fields['controller_sources'][THIS] = sha256(controller).hexdigest()
    recipe = fields['recipe']
    old, new = str(observer.ROOT), str(ROOT)
    configure = [arg.replace(old, new) for arg in recipe['configure']]
    require(configure[2:5] == [new + '/source', '-B', new + '/build'], 'incorrect CMake recipe relocation')
    fix = basis.validation.git('rev-parse', PATCH).decode().strip()
    fields.update(source_commit=revision, native_source_commit=fix, overlay_commit=fix,
                  native_deltas=[*measured['native_deltas'], fix], warmup_observer_build_sha256=identity,
                  lifetime_evidence_sha256=bank.signature(comparison),
                  recipe=dict(configure=configure, targets=recipe['targets'],
                              environment={k: v.replace(old, new) for k, v in recipe['environment'].items()}))
    return fields, payload, original, base


def context():
    ctx = observer.context()
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.inputs = KEY, ROOT, ROOT / 'source', inputs

    def prepare():
        require(not ROOT.exists() and KEY not in basis.validation.committed(bank.RESULT),
                'inspect existing KV staging candidate state')
        require(not (observer.ROOT / 'build').exists(), 'retire the closed temporary attribution build first')
        revision = basis.validation.git('rev-parse', 'HEAD').decode().strip()
        fields, payload, _, _ = inputs(revision)
        ROOT.mkdir(mode=0o700)
        for name in ('owned', 'tmp', 'cache'):
            (ROOT / name).mkdir(mode=0o700)
        for name, data in payload.items():
            target = ctx.TREE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        row = dict(fields, stage='prepared', commands=[], active=False, passed=False, complete=False,
                   ownership_closed=True,
                   scope='One-unit SYCL staging lifetime change on the measured diagnostic source.',
                   retention='Keep through repeated standard warmups and near-capacity model admission. '
                             'Preserve the validated ordinary and two-pass references until comparisons close.')
        ctx.check(row, committed=False)
        ctx.save(row)

    ctx.prepare = prepare
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON, 'use the pinned Python')
    if action == 'source-check':
        revision = basis.validation.git('rev-parse', 'HEAD').decode().strip()
        fields, payload, _, _ = inputs(revision)
        print(f'Recovered {len(payload)} source inputs and the one-unit projection {fields["source_files"][UNIT]}.')
    else:
        context().main(action)
