"""Build an isolated DFlash2 candidate for the smaller streamed KV pool."""

import fcntl
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_prefix_retained as retained
import dflash2_primary_checks as checks

bank, builder, require = retained.bank, retained.builder, retained.require
primary, source = retained.v3.prefix.early.base_build.primary, retained.v3.source
validation = bank.basis.validation
KEY = 'dflash2_decode_small_kv_build_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
THIS = str(Path(__file__).resolve().relative_to(bank.P))
NATIVE = '2fb2f3efa545e3e8cf108e3a02cd4e93ac1ed610'
PATCH_PARENT = '6f7aeee9745f55659636539b15c5646bbfb0fe65'
PATCH = '4fd9693618949554930ce30b9cf81556e816befe'
PATCH_SHA = '96f8c2b721c27b3b8f19bd3218dd9860a389097da3727fd995889abfe34f35c0'
GENERATOR = 'src/program/generate.cpp'
GENERATOR_SHA = 'c09b69166ecb7f2a158d2f5a88da8517d7ddba384b41cb491839b5938c219f5b'
FILES = ('include/strata/core/layer.hpp', 'src/core/layer.cpp', GENERATOR, 'tests/sycl/kv.cpp')
TARGET = 'sycl_kv_test'
TARGETS = [*primary.TARGETS, TARGET]
FIXTURE = dict(target=TARGET, args=['--dflash2-kv-resident'],
               expected='DFlash2 width4 resident KV: 3072 slots, 2056 distinct pages, payload and eviction passed',
               limits=checks.device.SMALL)


def inputs(revision):
    base, original = retained.verified_v3()
    paths = base['source_files']
    parent = source.git(bank.P, 'rev-parse', NATIVE + '^').decode().strip()
    payload = dict(source.blobs(bank.P, NATIVE, paths))
    hashes = bank.stage.hashed(payload)
    patch = validation.git('diff', '--binary', PATCH_PARENT, PATCH, '--', *FILES)
    reviewed = dict(source.blobs(bank.P, PATCH, set(FILES) - {GENERATOR}))
    require(parent == base['native_source_commit'] and hashes.keys() == paths.keys()
            and {p for p in paths if hashes[p] != paths[p]} == set(FILES)
            and sha256(patch).hexdigest() == PATCH_SHA and hashes[GENERATOR] == GENERATOR_SHA
            and all(payload[p] == content for p, content in reviewed.items()),
            'require the unchanged reviewed smaller-KV delta on measured V3')
    controls = source.pin(bank.P, (*base['controller_sources'], THIS, retained.THIS,
                                    checks.THIS, *bank.basis.POLICIES))['source_sha256']
    require(bank.stage.hashed(dict(source.blobs(bank.P, revision, controls))) == controls,
            'commit the exact smaller-KV controller and prerequisite readers')
    old, new = str(retained.v3.ROOT), str(ROOT)
    recipe = base['recipe']
    configure = [arg.replace(old, new) for arg in recipe['configure']]
    require(recipe['targets'] == primary.TARGETS and configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')],
            'relocate the exact V3 recipe and add the KV fixture target')
    fields = dict(source_commit=revision, native_source_commit=NATIVE, patch_commit=PATCH,
                  native_base_commit=parent, source_files=hashes,
                  overlays={p: hashes[p] for p in FILES}, controller_sources=controls, fixture_plan=FIXTURE,
                  recipe=dict(configure=configure, targets=TARGETS,
                              environment={k: v.replace(old, new) for k, v in recipe['environment'].items()}),
                  foundation=base['foundation'], external_inputs=base['external_inputs'], driver=base['driver'],
                  build_tools=base['build_tools'], base_binary=base['binaries']['strata'],
                  base_build_sha256=bank.signature(builder.compact(base)))
    return fields, payload, original, base


def check(row, committed=True):
    if committed:
        require(validation.committed(bank.RESULT, (KEY,)) == builder.compact(row), 'commit the previous build stage')
    expected, _, original, base = inputs(row['source_commit'])
    require(all(row[k] == v for k, v in expected.items())
            and {p.relative_to(TREE).as_posix() for p in TREE.rglob('*') if p.is_file()} == row['source_files'].keys()
            and all(bank.sha(TREE / p) == h for p, h in row['source_files'].items())
            and all(bank.sha(p) == h for p, h in row.get('configured_files', {}).items()),
            'the materialized smaller-KV source or recipe changed')
    if row['stage'] == 'built':
        census = row['actual_inputs']
        require(not census['partial_archive_reuse'] and census['uncovered'] == 0
                and census['fresh_objects'] == base['actual_inputs']['fresh_objects'] + 1
                and all(census['compiled'].get(str(TREE / p)) == row['source_files'][p]
                        for p in set(primary.REQUIRED_SOURCES) | set(FILES))
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in census[group].items())
                and set(row['binaries']) == set(TARGETS)
                and all(Path(b['path']).stat().st_size == b['bytes'] and bank.sha(b['path']) == b['sha256']
                        for b in row['binaries'].values()), 'require a coherent larger/smaller KV build and fixture')
    return original


def save(row):
    if row['stage'] == 'configured':
        build = ROOT / 'build'
        paths = [build / name for name in ('CMakeCache.txt', 'build.ninja', 'compile_commands.json')]
        paths.extend(sorted((build / 'CMakeFiles').glob('*.ninja')))
        row['configured_files'] = {str(p): bank.sha(p) for p in paths}
    primary.publish(row)


def prepare():
    require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'one fresh smaller-KV generation')
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    fields, payload, _, _ = inputs(revision)
    ROOT.mkdir(mode=0o700)
    for name in ('owned', 'tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    for name, raw in payload.items():
        path = TREE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    row = dict(fields, stage='prepared', commands=[], active=False, passed=False, complete=False,
               ownership_closed=True, scope='Same retained DFlash2 source with the 12288-cell KV trial and fixture.',
               retention='Keep through the bounded KV check and its subsequent native model gate.')
    check(row, committed=False)
    save(row)


def validate():
    row = bank.previous.read(ROOT / 'record.json')
    original = check(row)
    case = ROOT / 'device'
    require(retained.timing.wait.retained.closed(row, 'built') and 'fixture' not in row and not case.exists(),
            'require a fresh closed build and committed component plan')
    ref = checks.parameters(row, original['native_validation_probe'])
    env = dict(ref['environment'], TMPDIR=str(case / 'tmp'), XDG_CACHE_HOME=str(case / 'cache'),
               UR_LOG_VALIDATION='level:warning;flush:warning;output:file,' + str(case / 'validation.log'))
    plan = row['fixture_plan']
    binary = row['binaries'][plan['target']]
    command = [binary['path'], *plan['args']]
    cursor, = [line.removeprefix('-- cursor: ') for line in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True,
        timeout=15).splitlines() if line.startswith('-- cursor: ')]
    for name in ('tmp', 'cache'):
        (case / name).mkdir(mode=0o700, parents=True)
    owner = builder.ownership.Owner(case / 'owned', lambda: bank.stage.write(
        case / 'ownership.json', dict(active=owner.active is not None, commands=owner.commands)))
    outcome = dict(binary=binary, command=command, environment_sha256=bank.signature(env),
                   boot=ref['boot'], runtime_manifest=ref['runtime_manifest'], host_probe_accepted=False)
    try:
        entry, out, err = owner.run('resident-kv', command, env, case, **plan['limits'])
        outcome['native_exit_code'] = entry['exit_code']
        require(builder.ownership.closed(entry) and entry['exit_code'] == 0
                and out.read_text().strip() == plan['expected'], 'incomplete resident KV fixture')
        trace = err.read_text()
        probe = validation.preload_evidence(trace, entry['pid'])
        warnings = case / 'validation.log'
        require(probe['loader'] == ref['native_validation_probe']['loader']['path']
                and 'urEnqueueKernelLaunch' in trace and (not warnings.exists() or warnings.stat().st_size == 0)
                and bank.sha(binary['path']) == binary['sha256'], 'invalid Arc trace, fixture or runtime')
        outcome.update(validation=probe, providers=checks.device.loaded_providers(trace, dict(ref, environment=env)),
                       summary=plan['expected'], host_probe_accepted=True)
    except Exception as exc:
        outcome['error'] = repr(exc)
    finally:
        validation.finish(outcome, owner, cursor, ref['boot'])
        outcome['passed'] &= outcome.get('driver_after') == row['driver']
        row.update(fixture=outcome, active=owner.active is not None, ownership_closed=outcome['ownership_closed'])
        save(row)
    require(outcome['passed'], outcome.get('error', 'Arc validation or owner closure failed'))


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON
            and action in ('prepare', 'configure', 'compile', 'validate'),
            'use the pinned Python and one smaller-KV build stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        builder.ROOT, builder.KEY, builder.TARGETS = ROOT, KEY, TARGETS
        builder.check, builder.save = check, save
        if action == 'prepare':
            prepare()
        elif action == 'validate':
            validate()
        else:
            builder.execute(action)
