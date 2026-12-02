"""Reproduce the two measured seeded QSA builds for a matched decode check."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import dflash2_seeded_qsa_ordered_aot_build as ordered
from dflash2_primary_foundation_proof import historical_foundation

bank, builder, require, source = ordered.bank, ordered.builder, ordered.require, ordered.source
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ARMS = ('control', 'aot')
CAMPAIGN = 'dflash2_seeded_qsa_pair_native_v1'
ARCHIVES = {'control': ordered.reference.KEY, 'aot': ordered.KEY}
ARCHIVE_COMMIT = '5fed9be18'
SPEED_REVISION = 'cfcfd400e5b774f63fb354e9e691be28c9e62aa6'
SPEED_KEY = 'dflash2_seeded_qsa_127k_v1'
AOT_FLAG = '-DSTRATA_SYCL_QSA_PREFILL_PREFIX_AOT:BOOL=ON'
CONTROLLERS = (THIS, *ordered.CONTROLLERS, 'bench/sycl/dflash2_primary_foundation_proof.py')


def key(arm):
    prefix, version = CAMPAIGN.rsplit('_', 1)
    return f'{prefix}_{arm}_{version}'


def root(arm):
    return bank.B / key(arm).replace('_', '-')


def archive(arm):
    name = ARCHIVES[arm]
    directory = bank.B / name.replace('_', '-')
    record = bank.previous.read(directory / 'record.json')
    require(ordered.legacy.retained.closed(record, 'built')
            and builder.compact(record) == bank.previous.historic(ARCHIVE_COMMIT, name),
            'recover the exact closed build and recipe for ' + arm)
    return directory, record


def inputs(arm, controller_revision):
    archived = {name: archive(name) for name in ARMS}
    jit_root, jit = archived['control']
    aot_root, aot = archived['aot']
    speed = bank.previous.historic(SPEED_REVISION, SPEED_KEY)
    require(ordered.legacy.retained.closed(speed, 'closed') and speed['decision']['request_advance']
            and not speed['decision']['adopted'], 'recover the measured 126977-token JIT and AOT pair')

    for name, (_, record) in archived.items():
        identity = speed['arms'][name]
        require(identity == dict(binary=record['binaries']['strata'],
                                 native_source_commit=record['native_source_commit'],
                                 native_build_sha256=bank.signature(builder.compact(record))),
                'the original build does not match its measured arm: ' + name)
        controls = record['controller_sources']
        require(bank.stage.hashed(dict(source.blobs(bank.P, record['source_commit'], controls))) == controls,
                'historical build controller inputs changed: ' + name)

    original = jit['recipe']
    altered = aot['recipe']
    configure = [arg.replace(str(jit_root), str(aot_root)) for arg in original['configure']]
    require(altered['configure'] == [*configure, AOT_FLAG]
            and altered['environment'] == {k: v.replace(str(jit_root), str(aot_root))
                                           for k, v in original['environment'].items()}
            and altered['targets'] == [*original['targets'], 'sycl_qsa_bf16_prefix_ordered_exp_test']
            and aot['native_base_commit'] == jit['native_source_commit']
            and aot['base_binary'] == jit['binaries']['strata']
            and aot['base_build_sha256'] == speed['arms']['control']['native_build_sha256']
            and all(aot[k] == jit[k] for k in ('foundation', 'external_inputs', 'driver', 'build_tools')),
            'the measured recipes may differ only by the isolated AOT rule and its fixture')

    native, foundation = historical_foundation(expected=jit['foundation'])
    require(native['external_inputs'] == jit['external_inputs']
            and builder.guards.driver_guard() == jit['driver']
            and all(bank.sha(p) == h for p, h in jit['build_tools'].items()),
            'a compiler, dependency or driver differs from the paired evidence')
    old, record = archived[arm]
    if arm == 'control':
        payload = dict(source.blobs(bank.P, jit['native_source_commit'], jit['source_files']))
    else:
        payload = ordered.projected(jit, aot['source_commit'])
    require(bank.stage.hashed(payload) == record['source_files'], 'recover all measured source files')

    pinned = source.pin(bank.P, CONTROLLERS)['source_sha256']
    require(bank.stage.hashed(dict(source.blobs(bank.P, controller_revision, pinned))) == pinned,
            'commit the current build controllers before execution')
    recipe = record['recipe']
    dest = root(arm)
    configure = [arg.replace(str(old), str(dest)) for arg in recipe['configure']]
    require(configure[2:5] == [str(dest / 'source'), '-B', str(dest / 'build')],
            'relocate the original configure command')
    fields = {k: record[k] for k in ('native_source_commit', 'source_files', 'external_inputs', 'driver', 'build_tools')}
    fields.update(source_commit=controller_revision, controller_sources=pinned, foundation=foundation,
                  archive=dict(key=ARCHIVES[arm], commit=ARCHIVE_COMMIT,
                               sha256=speed['arms'][arm]['native_build_sha256']),
                  projection=record.get('projection', {}),
                  recipe=dict(configure=configure, targets=recipe['targets'],
                              environment={k: v.replace(str(old), str(dest))
                                           for k, v in recipe['environment'].items()}))
    return fields, payload, native, old, record


def check(arm, row, committed=True):
    if committed:
        require(bank.basis.validation.committed(bank.RESULT, (key(arm),)) == builder.compact(row),
                'commit the previous reproduced build stage')
    fields, _, native, old, record = inputs(arm, row['source_commit'])
    dest = root(arm)
    tree = dest / 'source'
    require(all(row[k] == value for k, value in fields.items())
            and {p.relative_to(tree).as_posix() for p in tree.rglob('*') if p.is_file()} == row['source_files'].keys()
            and all(bank.sha(tree / p) == h for p, h in row['source_files'].items())
            and all(bank.sha(p) == h for p, h in row.get('configured_files', {}).items()),
            'the reproduced recipe, source or configuration changed')
    if row['stage'] in ('configured', 'built'):
        database = dest / 'build' / 'compile_commands.json'
        restored = database.read_bytes().replace(str(dest).encode(), str(old).encode())
        require(bank.stage.hashed({'commands': restored})['commands']
                == record['configured_files'][str(old / 'build' / database.name)],
                'the relocated compile commands differ from the measured arm')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        expected = record['actual_inputs']
        relocate = lambda p: p.replace(str(old), str(dest))
        require(actual['uncovered'] == 0 and not actual['partial_archive_reuse']
                and actual['fresh_objects'] == expected['fresh_objects']
                and actual['objects'].keys() == {relocate(p) for p in expected['objects']}
                and all(actual[group] == {relocate(p): h for p, h in expected[group].items()}
                        for group in ('compiled', 'generated', 'links'))
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
                and row['binaries'] == {name: dict(b, path=relocate(b['path']))
                                        for name, b in record['binaries'].items()}
                and all(bank.sha(b['path']) == b['sha256'] and Path(b['path']).stat().st_size == b['bytes']
                        for b in row['binaries'].values()),
                'the compiler inputs or final executables differ from their measured arm')
    return native


def prepare(arm):
    dest = root(arm)
    require(not dest.exists() and key(arm) not in bank.basis.validation.committed(bank.RESULT),
            'review the existing reproduced build before preparing another')
    revision = source.git(bank.P, 'rev-parse', 'HEAD').decode().strip()
    fields, payload, _, _, _ = inputs(arm, revision)
    dest.mkdir(mode=0o700)
    for name in ('owned', 'tmp', 'cache'):
        (dest / name).mkdir(mode=0o700)
    for name, raw in payload.items():
        target = dest / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    row = dict(fields, stage='prepared', active=False, complete=False, passed=False,
               ownership_closed=True, commands=[], arm=arm,
               scope='Reproduce one of the two original seeded prefill images for matched long generation.',
               retention='Keep the qualified primary fallback and both exact reconstructed arms through the '
                         'imminent matched DFlash2 comparison. Retire comparison arms at its failed gate or closure.')
    check(arm, row, committed=False)
    ordered.legacy.save(row)


def main(action, arm):
    require(sys.executable == bank.basis.reference.model.PYTHON
            and action in ('prepare', 'configure', 'compile') and arm in ARMS,
            'select one reproduced build arm and stage with the pinned interpreter')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        legacy, dest = ordered.legacy, root(arm)
        legacy.ROOT = builder.ROOT = dest
        legacy.KEY = builder.KEY = key(arm)
        builder.TARGETS = archive(arm)[1]['recipe']['targets']
        builder.check = lambda row, committed=True: check(arm, row, committed)
        builder.save = legacy.save
        if action == 'prepare':
            prepare(arm)
        else:
            builder.execute(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
