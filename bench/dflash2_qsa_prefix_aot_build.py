"""Build the measured primary engine with a single QSA prefill AOT unit."""

import fcntl
import shlex
import sys
from pathlib import Path

import dflash2_prefill_module_identity as measured
import dflash2_primary_retained as retained
from dflash2_primary_foundation_proof import historical_foundation

primary = retained.PRIMARY
bank, require, builder = primary.bank, primary.require, primary.builder
source = bank.stage.source
KEY = 'dflash2_qsa_prefix_aot_native_v2'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
THIS = str(Path(__file__).resolve().relative_to(bank.P))
BACKEND = 'cmake/sycl_backend.cmake'
RULES = 'cmake/sycl_qsa_prefill_prefix_aot.cmake'
UNIT = 'src/kernels/sycl/qsa_bf16_prefix.cpp'
OBJECT = 'CMakeFiles/strata_qsa_prefill_prefix_aot.dir/' + UNIT + '.o'
PREIMAGE = f'target_sources(strata_kernels PRIVATE src/kernels/sycl/qsa_bf16_packed.cpp {UNIT})\n'.encode()
TARGETS = [*primary.TARGETS, 'sycl_qsa_bf16_prefix_ordered_exp_test']
FINALIZATION = ('strata_qsa_prefill_prefix_image', OBJECT,
                'strata_qsa_prefill_prefix_image.o', 'strata_qsa_prefill_prefix_host.o')
CONTROLLERS = (THIS, retained.THIS, measured.THIS, measured.model.THIS,
               'bench/sycl', 'tools/sycl', *bank.basis.POLICIES)


def evidence(reference):
    row = bank.basis.validation.committed(bank.RESULT, (measured.KEY,))
    require(retained.closed(row, 'closed') and row['decision']['descriptor_attribution_eligible']
            and row['binary'] == reference['binary'] and row['native_build_sha256'] == reference['native_build_sha256'],
            'require eligible first-request attribution on the retained engine')
    longest = row['processes'][0]['module_timeline']['metadata']['requests'][0]['largest_modules'][0]
    require(longest['format'] == 'spirv' and longest['duration_ns'] >= 2_000_000_000
            and any('prefix_batch_impl' in name['name'] for name in longest['kernel_names']),
            'require the measured long-prefill prefix module before advancing')
    return {'sha256': bank.signature(row), 'first_longest_module': longest}


def projection(base, revision):
    original = base['source_files']
    payload = dict(source.blobs(bank.P, base['native_source_commit'], original))
    require(bank.stage.hashed(payload) == original and RULES not in payload,
            'recover the exact primary native source')
    updated = dict(source.blobs(bank.P, revision, (BACKEND, RULES)))
    before = payload[BACKEND]
    start, end = before.split(PREIMAGE)
    change = updated[BACKEND]
    require(change.startswith(start) and change.endswith(end) and b'STRATA_SYCL_QSA_PREFILL_PREFIX_AOT' in change
            and b'include(cmake/sycl_qsa_prefill_prefix_aot.cmake)' in change,
            'limit the historical projection to the QSA prefix build rule')
    recipe = base['recipe']
    old, new = str(primary.ROOT), str(ROOT)
    configure = [arg.replace(old, new) for arg in recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')] and recipe['targets'] == primary.TARGETS,
            'unexpected primary build recipe')
    configure.append('-DSTRATA_SYCL_QSA_PREFILL_PREFIX_AOT:BOOL=ON')
    return payload | updated, {'configure': configure, 'targets': TARGETS,
                                  'environment': {k: v.replace(old, new) for k, v in recipe['environment'].items()}}


def inputs(revision):
    reference = retained.baseline()
    observed = evidence(reference)
    base = bank.previous.read(primary.ROOT / 'record.json')
    native, foundation = historical_foundation(expected=base['foundation'])
    require(native['external_inputs'] == base['external_inputs']
            and all(bank.sha(path) == h for path, h in base['build_tools'].items()),
            'the baseline compiler inputs changed')
    controls = source.pin(bank.P, CONTROLLERS)['source_sha256']
    require(bank.stage.hashed(dict(source.blobs(bank.P, revision, controls))) == controls
            and all((bank.P / p).read_bytes() == raw for p, raw in source.blobs(bank.P, revision, (BACKEND, RULES))),
            'commit the exact build controls and QSA prefix CMake changes first')
    payload, recipe = projection(base, revision)
    hashes = bank.stage.hashed(payload)
    fields = {'source_commit': revision, 'native_source_commit': revision,
                  'native_base_commit': base['native_source_commit'], 'controller_sources': controls,
                  'source_files': hashes, 'recipe': recipe, 'driver': reference['driver'],
                  'foundation': foundation, 'external_inputs': base['external_inputs'], 'build_tools': base['build_tools'],
                  'projection': {'overlays': {p: hashes[p] for p in (BACKEND, RULES)},
                                  'extra_aot_finalizations': [list(FINALIZATION)], 'attribution': observed},
                  'base_build_sha256': reference['native_build_sha256'], 'base_binary': reference['binary']}
    return fields, payload, native, base


def check(row, committed=True):
    if committed:
        require(bank.basis.validation.committed(bank.RESULT, (KEY,)) == builder.compact(row),
                'commit exact QSA prefix AOT build stage')
    fields, _, native, base = inputs(row['source_commit'])
    require(all(row[k] == v for k, v in fields.items())
            and {p.relative_to(TREE).as_posix() for p in TREE.rglob('*') if p.is_file()} == row['source_files'].keys()
            and all(bank.sha(TREE / p) == h for p, h in row['source_files'].items())
            and all(bank.sha(p) == h for p, h in row.get('configured_files', {}).items()),
            'AOT recipe or materialized source changed')
    if row['stage'] in ('configured', 'built'):
        units = bank.previous.read(ROOT / 'build' / 'compile_commands.json')
        prefix, = [item for item in units if item['file'] == str(TREE / UNIT)]
        compile_flags = {'-fsycl-targets=spir64_gen', '-fno-fast-math', '-ffp-contract=off'}
        arguments = set(shlex.split(prefix['command']))
        require(prefix['output'] == OBJECT and compile_flags <= arguments and '-device bmg-g21-a0' in arguments,
                'require one BMG prefix compile with the original FP contract')
        previous_units = bank.previous.read(primary.ROOT / 'build' / 'compile_commands.json')
        prior_commands = {item['output']: item['command'].replace(str(primary.ROOT), str(ROOT))
                          for item in previous_units
                          if item['file'] != str(primary.ROOT / 'source' / UNIT)}
        candidate_commands = {item['output']: item['command'] for item in units if item != prefix}
        require(candidate_commands == prior_commands, 'non-prefix translation commands changed')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        require(not actual['partial_archive_reuse'] and actual['uncovered'] == 0
                and actual['fresh_objects'] == base['actual_inputs']['fresh_objects'] + 1
                and all(actual['compiled'].get(str(TREE / p)) == row['source_files'][p]
                        for p in (*primary.REQUIRED_SOURCES, UNIT))
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
                and set(row['binaries']) == set(TARGETS)
                and all(bank.sha(item['path']) == item['sha256'] for item in row['binaries'].values()),
                'require a coherent engine and same-build prefix fixture')
    return native


def save(row):
    if row['stage'] == 'configured':
        build = ROOT / 'build'
        paths = [build / name for name in ('CMakeCache.txt', 'build.ninja', 'compile_commands.json')]
        paths.extend(sorted((build / 'CMakeFiles').glob('*.ninja')))
        row['configured_files'] = {str(p): bank.sha(p) for p in paths}
    primary.publish(row)


def prepare(*, scope='The exact primary engine with only QSA BF16 prefix precompiled.',
            retention='Keep the primary fallback and this candidate through prefix numerical and '
                      'matched first-prefill checks. Review at the first failed gate or comparison closure.'):
    require(not ROOT.exists() and KEY not in bank.basis.validation.committed(bank.RESULT),
            'fresh QSA prefix AOT build only')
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
               ownership_closed=True, scope=scope, retention=retention)
    check(row, committed=False)
    save(row)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'configure', 'compile'),
            'select a pinned prefix AOT build stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        builder.ROOT, builder.KEY, builder.TARGETS = ROOT, KEY, TARGETS
        builder.check, builder.save = check, save
        if action == 'prepare':
            prepare()
        else:
            builder.execute(action)
