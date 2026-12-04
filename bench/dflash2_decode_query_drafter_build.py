"""Build independent query packing and drafter candidates on one DFlash2 image."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_primary_retained as retained
from official_model_sources import merge_delta


primary = retained.PRIMARY
bank, builder, require = primary.bank, primary.builder, primary.require
validation, source = bank.basis.validation, bank.stage.source
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_query_drafter_native_v3'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
BASE = '968e71988953dca3d98037d3b3fec9f903bdfd6f'
QSA_BEFORE = 'b9f4680c9d05a8b7036554629e464df531c71a23'
QSA_PATCH = '1328227650422b85ccc449319fabc80435069604'
QSA_PROJECTED = {
    'include/strata/core/verify.hpp': 'ee499a87fa9a7de9c73b56bc231553fad30c2fcab3ff73f68f4a8391933b03fa',
    'include/strata/core/verify_window_policy.hpp': 'a6728133334153640130e18d8704f16bd7cd83e55a5fecbd582cd054fb3fa993',
    'include/strata/kernels/native_qsa.hpp': '79f184806c19e2d2650189faf48f2c784e2ac0f1deeba4bd5481db464967c6fd',
    'src/core/verify.cpp': '00cbf3fafcebe22a37d8c15293e888d003f706117a8fcb2ffdbb89863c1f9ce7',
    'src/kernels/sycl/attention.cpp': '4ef51c240d44622123f3cac4179deeae27cdd5b24125d84cbeb48db969afc28e',
    'tests/sycl/attention.cpp': '15bc966f414a3e683d2934175d9c11ebcad5a052b55d2b7d43146d0c3630674b',
}
DRAFT_BEFORE = '19ec8bd3e570116f7205b3d468944b42399d7e9a'
DRAFT_PATCH = 'f399e8d7827f79ed68f000098e82a03efd4d98fe'
DRAFT_PROJECTED = {
    'src/core/dflash2.cpp': '02299c8903ef79efb6574745058a44442716a35dae68c1d25593c80bb88091d0',
    'tests/sycl/dflash2_ring.cpp': '32a45211780a0e0678360a24ff3e997a062ae945cc53f7eb2cf4e07c354b940e',
}
PROJECTED = QSA_PROJECTED | DRAFT_PROJECTED
QUERY_FIXTURE_SOURCE = 'tests/sycl/attention.cpp'
LICENSE_HASH = '949b9b0aada7476006469e58ee4ffb0e0f68c2d9137e90a356757b61a09d37f0'
TRIM_FLAG = 'STRATA_SYCL_DFLASH2_TRIM_FINAL_BLOCK'
QSA_FIXTURE = 'sycl_attention_test'
DRAFT_FIXTURE = 'sycl_dflash2_ring_test'
TARGETS = list(dict.fromkeys([*primary.TARGETS, QSA_FIXTURE, DRAFT_FIXTURE]))
CONTROLLERS = (THIS, retained.THIS, primary.THIS, 'LICENSE', 'bench/sycl', 'tools/sycl', *bank.basis.POLICIES)


def retained_inputs(revision, *, historical=False):
    reference = retained.baseline()
    base = bank.previous.read(primary.ROOT / 'record.json')
    require(reference['native_source_commit'] == BASE, 'the retained source image changed')
    original_path = builder.original.ROOT / 'record.json'
    foundation = base['foundation']
    require(bank.sha(original_path) == foundation['original_record_sha256'], 'the retained compiler receipt changed')
    original = bank.previous.read(original_path)
    require(original['external_inputs'] == base['external_inputs']
            and all(bank.sha(path) == digest for path, digest in (original['toolchain'] | base['build_tools']).items()),
            'the retained toolchain changed')
    for dependency in original['dependencies']:
        root = Path(dependency['root'])
        files = dependency['source_sha256']
        require(bank.stage.hashed(dict(source.blobs(root, dependency['revision'], files))) == files
                and all(bank.sha(root / name) == digest for name, digest in files.items()),
                'a pinned build dependency changed')

    names = source.git(bank.P, 'ls-tree', '-r', '--name-only', '-z', revision, '--', *CONTROLLERS)
    paths = names.decode().rstrip('\0').split('\0')
    require(THIS in paths, 'commit the build controller before preparing the candidate')
    controls = bank.stage.hashed(dict(source.blobs(bank.P, revision, paths)))
    if not historical:
        require(all(bank.sha(bank.P / name) == digest for name, digest in controls.items()),
                'the candidate build controllers differ from the committed plan')

    payload = dict(source.blobs(bank.P, BASE, base['source_files']))
    require(bank.stage.hashed(payload) == base['source_files'], 'cannot recover the verified DFlash2 source image')
    old, new = str(primary.ROOT), str(ROOT)
    base_recipe = base['recipe']
    configure = [arg.replace(old, new) for arg in base_recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')]
            and base_recipe['targets'] == primary.TARGETS, 'the retained configure recipe changed')
    recipe = dict(configure=configure, targets=TARGETS,
                  environment={key: value.replace(old, new) for key, value in base_recipe['environment'].items()})
    fields = dict(source_commit=revision, native_base_commit=BASE, controller_sources=controls,
                  recipe=recipe, foundation=foundation, external_inputs=base['external_inputs'],
                  build_tools=base['build_tools'], driver=reference['driver'],
                  base_binary=reference['binary'], base_build_sha256=reference['native_build_sha256'])
    return fields, payload, original


def inputs(revision, *, historical=False):
    fields, payload, original = retained_inputs(revision, historical=historical)
    changed = {}
    for before, patch, files in ((QSA_BEFORE, QSA_PATCH, QSA_PROJECTED),
                                (DRAFT_BEFORE, DRAFT_PATCH, DRAFT_PROJECTED)):
        for name in files:
            old = payload[name]
            new = merge_delta(old, name, before, patch)
            require(name not in changed and new != old and merge_delta(new, name, patch, before) == old,
                    'cannot isolate the decode source change: ' + name)
            changed[name] = new
    require(bank.stage.hashed(changed) == PROJECTED, 'the committed projection changed')
    require(fields['controller_sources']['LICENSE'] == LICENSE_HASH,
            'the comparison uses the original repository license')
    fixture = dict(source.blobs(bank.P, revision, (QUERY_FIXTURE_SOURCE,)))
    require(fixture[QUERY_FIXTURE_SOURCE] != changed[QUERY_FIXTURE_SOURCE]
            and (historical or (bank.P / QUERY_FIXTURE_SOURCE).read_bytes() == fixture[QUERY_FIXTURE_SOURCE]),
            'commit the exact graph-cost fixture separately from the kernel projection')
    changed.update(fixture)
    payload.update(changed)

    fields.update(native_source_commit=DRAFT_PATCH,
                  candidate_origins=dict(query_pack=[QSA_BEFORE, QSA_PATCH], drafter_trim=[DRAFT_BEFORE, DRAFT_PATCH]),
                  overlays=bank.stage.hashed(changed), source_files=bank.stage.hashed(payload))
    return fields, payload, original


def check(row, committed=True, *, historical=False):
    if historical:
        require(committed and retained.closed(row, 'built'), 'a closed build is required to verify historical inputs')
    if committed:
        require(validation.committed(bank.RESULT, (KEY,)) == builder.compact(row), 'commit the preceding build stage')
    fields, _, original = inputs(row['source_commit'], historical=historical)
    require(all(row[key] == value for key, value in fields.items())
            and {p.relative_to(TREE).as_posix() for p in TREE.rglob('*') if p.is_file()} == row['source_files'].keys()
            and all(bank.sha(TREE / name) == digest for name, digest in row['source_files'].items())
            and all(bank.sha(path) == digest for path, digest in row.get('configured_files', {}).items()),
            'the materialized decode candidate build or recipe changed')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        require(not actual['partial_archive_reuse'] and actual['uncovered'] == 0
                and all(actual['compiled'].get(str(TREE / name)) == digest for name, digest in row['overlays'].items())
                and all(actual['compiled'].get(str(TREE / name)) == row['source_files'][name]
                        for name in primary.REQUIRED_SOURCES)
                and all(bank.sha(path) == digest for group in bank.previous.ACTUAL for path, digest in actual[group].items())
                and set(row['binaries']) == set(TARGETS)
                and all(Path(b['path']).stat().st_size == b['bytes'] and bank.sha(b['path']) == b['sha256']
                        for b in row['binaries'].values()), 'require fresh targets and their exact compiler inputs')
    return original


def save(row):
    if row['stage'] == 'configured':
        build = ROOT / 'build'
        paths = [build / name for name in ('CMakeCache.txt', 'build.ninja', 'compile_commands.json')]
        paths.extend(sorted((build / 'CMakeFiles').glob('*.ninja')))
        row['configured_files'] = {str(p): bank.sha(p) for p in paths}
    primary.publish(row)


def prepare(scope='Exact retained engine with default-off query packing and drafter row trimming.',
            retention='Keep the validated primary image and this coherent candidate through the independent screens.'):
    require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'one fresh decode candidate build')
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    fields, payload, _ = inputs(revision)
    ROOT.mkdir(mode=0o700)
    for name in ('owned', 'tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    for name, raw in payload.items():
        target = TREE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    row = dict(fields, stage='prepared', commands=[], active=False, passed=False, complete=False,
               ownership_closed=True, scope=scope, retention=retention)
    check(row, committed=False)
    save(row)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'configure', 'compile'),
            'use the pinned Python and one decode candidate build stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        builder.ROOT, builder.KEY, builder.TARGETS = ROOT, KEY, TARGETS
        builder.check, builder.save = check, save
        prepare() if action == 'prepare' else builder.execute(action)
