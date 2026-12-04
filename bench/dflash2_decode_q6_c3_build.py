"""Build both Q6_K C3 serving arms from the same committed SYCL source."""
import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_build as donor
from dflash2_primary_foundation_proof import historical_foundation


bank, builder, legacy = donor.bank, donor.builder, donor.legacy
source, require, validation = donor.source, donor.require, donor.validation
KEY = 'dflash2_decode_q6_c3_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
TARGETS = legacy.TARGETS
COMPONENT = 'q6_draft_c3_component_check_v1'
REQUIRED_UNITS = ('src/program/generate.cpp', 'src/core/dflash2.cpp',
                  'src/kernels/sycl/dflash2.cpp', 'src/kernels/sycl/q6_dpas_component.cpp')
save_stage = builder.save


def inputs(revision):
    base = bank.previous.read(donor.ROOT / 'record.json')
    base_receipt = builder.compact(base)
    require(legacy.retained.closed(base, 'built') and base['recipe']['targets'] == TARGETS
            and validation.committed(bank.RESULT, (donor.KEY,)) == base_receipt,
            'the retained B570 recipe must match its original committed build')
    native, foundation = historical_foundation(expected=base['foundation'])
    require(native['external_inputs'] == base['external_inputs']
            and base['driver'] == builder.guards.driver_guard()
            and all(bank.sha(p) == h for p, h in base['build_tools'].items()),
            'the retained dependency, compiler or driver changed')
    fallback = base['binaries']['strata']
    require(Path(fallback['path']).stat().st_size == fallback['bytes']
            and bank.sha(fallback['path']) == fallback['sha256'],
            'preserve the known-good B570 executable through this comparison')
    component = validation.committed(bank.RESULT, (COMPONENT,))
    require(component['stage'] == 'closed' and not component['active']
            and component['decision']['cells']['2560x106299']['component_gain_qualified'],
            'the owned three-column Q6_K device comparison must qualify first')

    scripts = sorted(p.relative_to(bank.P).as_posix() for p in (bank.P / 'bench').glob('*.py'))
    pins = source.pin(bank.P, (*legacy.primary.PREFIXES, *scripts))['source_sha256']
    payload = dict(source.blobs(bank.P, revision, pins))
    require(bank.stage.hashed(payload) == pins and all(p in pins for p in REQUIRED_UNITS),
            'materialize the committed model and build-controller inputs')
    original, build_root = str(donor.ROOT), str(ROOT)
    recipe = base['recipe']
    configure = [arg.replace(original, build_root) for arg in recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')]
            and donor.previous.ENABLE in configure, 'relocate the pinned B570 dual-image recipe')
    return dict(source_commit=revision, native_source_commit=revision,
                controller_sources={p: h for p, h in pins.items() if p.endswith('.py')},
                source_files=pins, driver=base['driver'], foundation=foundation,
                external_inputs=base['external_inputs'], build_tools=base['build_tools'],
                base_binary=fallback, base_build_sha256=bank.signature(base_receipt),
                component_sha256=bank.signature(component),
                recipe=dict(configure=configure, targets=TARGETS, environment={
                    k: v.replace(original, build_root) for k, v in recipe['environment'].items()}),
                projection=dict(extra_aot_finalizations=[list(legacy.FINALIZATION)])), payload, native, base


def check(row, committed=True):
    if committed:
        require(validation.committed(bank.RESULT, (KEY,)) == builder.compact(row),
                'commit the preceding Q6_K C3 build stage')
    fields, _, native, _ = inputs(row['source_commit'])
    materials = {p.relative_to(TREE).as_posix() for p in TREE.rglob('*') if p.is_file()}
    require(all(row[k] == v for k, v in fields.items()) and materials == row['source_files'].keys()
            and all(bank.sha(TREE / p) == h for p, h in row['source_files'].items())
            and all(bank.sha(Path(pin['root']) / p) == h for pin in native['dependencies']
                    for p, h in pin['source_sha256'].items())
            and all(bank.sha(p) == h for p, h in row.get('configured_files', {}).items()),
            'the frozen Q6_K model build inputs changed')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        require(actual['uncovered'] == 0 and not actual['partial_archive_reuse']
                and all(actual['compiled'].get(str(TREE / p)) == row['source_files'][p]
                        for p in REQUIRED_UNITS)
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
                and set(row['binaries']) == set(TARGETS)
                and all(Path(b['path']).stat().st_size == b['bytes'] and bank.sha(b['path']) == b['sha256']
                        for b in row['binaries'].values()),
                'the serving engine and its same-build context fixtures must have complete provenance')
    return native


def save(row):
    if row['stage'] == 'configured':
        build = ROOT / 'build'
        files = [build / name for name in ('CMakeCache.txt', 'build.ninja', 'compile_commands.json')]
        files.extend(sorted((build / 'CMakeFiles').glob('*.ninja')))
        row['configured_files'] = {str(p): bank.sha(p) for p in files}
    save_stage(row)


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON
            and action in ('prepare', 'configure', 'compile'), 'use the pinned interpreter and a build stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        builder.KEY, builder.ROOT, builder.TARGETS = KEY, ROOT, TARGETS
        builder.check, builder.save = check, save
        if action == 'prepare':
            legacy.KEY, legacy.ROOT, legacy.TREE = KEY, ROOT, TREE
            legacy.inputs, legacy.check, legacy.save = inputs, check, save
            legacy.prepare(scope='Fresh current primary source with a default-off three-column draft projection.',
                           retention='Preserve the known-good dual-image engine. Keep the candidate and its '
                                     'same-build context fixtures for short checked serving admission, matched '
                                     'thinking-on throughput and physical-context qualification.')
        else:
            builder.execute(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
