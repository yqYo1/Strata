"""Build the two BMG ordered-exp prefill entrypoints on the seeded reference."""

import fcntl
import shlex
import sys
from pathlib import Path

import dflash2_qsa_prefix_aot_build as legacy
import dflash2_seeded_prefill_reference_build as reference

bank, builder, require, source = legacy.bank, legacy.builder, legacy.require, legacy.source
KEY = 'dflash2_seeded_qsa_ordered_aot_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
THIS = str(Path(__file__).resolve().relative_to(bank.P))
TRACE_COMMIT = 'd4ad1e4bb3b5464e01fa72428620745bb00ff34e'
TRACE_KEY = 'dflash2_seeded_prefill_module_v2'
PATHS = (legacy.BACKEND, legacy.RULES, legacy.UNIT)
JIT_OBJECT = 'CMakeFiles/strata_kernels.dir/' + legacy.UNIT + '.o'
EXTERNAL = '-DSTRATA_QSA_ORDERED_EXP_EXTERNAL'
ONLY = '-DSTRATA_QSA_ORDERED_EXP_ONLY'
CONTROLLERS = (*legacy.CONTROLLERS, THIS, reference.THIS, reference.early.THIS)


def attributed(base):
    full = bank.previous.historic(TRACE_COMMIT, TRACE_KEY)
    current = bank.basis.validation.committed(bank.RESULT, (TRACE_KEY,))
    decision = full['decision']
    require(legacy.retained.closed(full, 'closed') and current['archived_evidence_commit'] == TRACE_COMMIT
            and current['decision'] == decision and full['binary'] == base['binaries']['strata']
            and full['native_build_sha256'] == bank.signature(builder.compact(base))
            and decision['first_overhead_qualified'] and decision['warm_observer_gate']
            and decision['first_qsa_ms'] > 0,
            'require the qualified seeded first-request attribution on this exact binary')
    return dict(commit=TRACE_COMMIT, sha256=bank.signature(full), first_qsa_ms=decision['first_qsa_ms'])


def projected(base, revision):
    files = base['source_files']
    payload = dict(source.blobs(bank.P, base['native_source_commit'], files))
    require(bank.stage.hashed(payload) == files and legacy.RULES not in payload, 'recover the exact seeded engine source')
    overlays = dict(source.blobs(bank.P, revision, PATHS))
    start, end = payload[legacy.BACKEND].split(legacy.PREIMAGE)
    backend = overlays[legacy.BACKEND]
    require(backend.startswith(start + legacy.PREIMAGE) and backend.endswith(end)
            and backend[len(start + legacy.PREIMAGE):-len(end)].splitlines() == [
                b'option(STRATA_SYCL_QSA_PREFILL_PREFIX_AOT "Precompile ordered-exp QSA prefill kernels for Arc B570" OFF)',
                b'if(STRATA_SYCL_QSA_PREFILL_PREFIX_AOT)',
                b'  include(cmake/sycl_qsa_prefill_prefix_aot.cmake)', b'endif()'],
            'limit the backend change to the optional BMG prefix rule')
    guards = {b'#ifndef STRATA_QSA_ORDERED_EXP_ONLY', b'#ifndef STRATA_QSA_ORDERED_EXP_EXTERNAL', b'#endif'}
    before = [line for line in payload[legacy.UNIT].splitlines() if line.strip()]
    after = [line for line in overlays[legacy.UNIT].splitlines() if line.strip() and line not in guards]
    require(before == after, 'only divide the existing entrypoints between the two compiles')
    return payload | overlays


def inputs(revision):
    base = bank.previous.read(reference.ROOT / 'record.json')
    require(legacy.retained.closed(base, 'built'), 'the byte-identical seeded reference must be available')
    native = reference.context().check(base)
    proof = attributed(base)
    controls = source.pin(bank.P, (*CONTROLLERS, *PATHS))['source_sha256']
    require(bank.stage.hashed(dict(source.blobs(bank.P, revision, controls))) == controls,
            'commit the exact ordered-exp specialization, CMake and controls first')
    payload = projected(base, revision)
    hashes = bank.stage.hashed(payload)
    old, new = str(reference.ROOT), str(ROOT)
    original = base['recipe']
    configure = [arg.replace(old, new) for arg in original['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')] and original['targets'] == legacy.primary.TARGETS,
            'relocate the exact seeded recipe')
    configure.append('-DSTRATA_SYCL_QSA_PREFILL_PREFIX_AOT:BOOL=ON')
    fields = {k: base[k] for k in ('driver', 'foundation', 'external_inputs', 'build_tools')}
    fields.update(source_commit=revision, native_source_commit=revision, native_base_commit=base['native_source_commit'],
                  controller_sources=controls, source_files=hashes, base_binary=base['binaries']['strata'],
                  base_build_sha256=bank.signature(builder.compact(base)),
                  recipe=dict(configure=configure, targets=legacy.TARGETS,
                              environment={k: v.replace(old, new) for k, v in original['environment'].items()}),
                  projection=dict(overlays={p: hashes[p] for p in PATHS}, attribution=proof,
                                  extra_aot_finalizations=[list(legacy.FINALIZATION)]))
    return fields, payload, native, base


def check_compiles():
    def commands(root):
        return {r['output']: shlex.split(r['command'].replace(str(root), str(ROOT)))
                for r in bank.previous.read(root / 'build' / 'compile_commands.json')}

    prior, observed = commands(reference.ROOT), commands(ROOT)
    aot, jit = observed.pop(legacy.OBJECT), observed.pop(JIT_OBJECT)
    require(jit.count(EXTERNAL) == 1 and ONLY not in jit
            and [arg for arg in jit if arg != EXTERNAL] == prior.pop(JIT_OBJECT)
            and ONLY in aot and EXTERNAL not in aot
            and {'-fsycl-targets=spir64_gen', '-device bmg-g21-a0', '-fno-fast-math', '-ffp-contract=off',
                 '-fsycl-id-queries-range=size_t', str(TREE / legacy.UNIT)} <= set(aot)
            and observed == prior,
            'only the two prefix compiles may differ from the pinned recipe')


def check(row, committed=True):
    if committed:
        require(bank.basis.validation.committed(bank.RESULT, (KEY,)) == builder.compact(row),
                'commit the exact ordered-exp build stage')
    fields, _, native, base = inputs(row['source_commit'])
    require(all(row[k] == v for k, v in fields.items())
            and {p.relative_to(TREE).as_posix() for p in TREE.rglob('*') if p.is_file()} == row['source_files'].keys()
            and all(bank.sha(TREE / p) == h for p, h in row['source_files'].items())
            and all(bank.sha(p) == h for p, h in row.get('configured_files', {}).items()),
            'ordered-exp build inputs changed')
    if row['stage'] in ('configured', 'built'):
        check_compiles()
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        old = reference.ROOT / 'build'
        expected = {str(Path(p).relative_to(old)) for p in base['actual_inputs']['objects']}
        expected.update((legacy.OBJECT, 'CMakeFiles/sycl_qsa_bf16_prefix_ordered_exp_test.dir/tests/sycl/qsa_bf16_prefix.cpp.o'))
        require({str(Path(p).relative_to(ROOT / 'build')) for p in actual['objects']} == expected
                and not actual['partial_archive_reuse'] and actual['uncovered'] == 0
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
                and set(row['binaries']) == set(legacy.TARGETS)
                and all(bank.sha(p['path']) == p['sha256'] for p in row['binaries'].values()),
                'require both prefix objects, the numerical fixture and the exact engine closure')
    return native


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'configure', 'compile'),
            'use the pinned interpreter and one ordered build phase')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        legacy.ROOT, legacy.TREE, legacy.KEY = ROOT, TREE, KEY
        legacy.inputs, legacy.check = inputs, check
        builder.ROOT, builder.KEY, builder.TARGETS = ROOT, KEY, legacy.TARGETS
        builder.check, builder.save = check, legacy.save
        if action == 'prepare':
            legacy.prepare(scope='Precompile the ordered-exp full-prefix and retained-page suffix only.',
                           retention='The seeded JIT build is the matched first-prefill reference. '
                                     'The primary build remains the validated decode/fallback reference. '
                                     'Review the candidate and comparison build at the first failed gate '
                                     'or model comparison closure.')
        else:
            builder.execute(action)


if __name__ == '__main__':
    (action,) = sys.argv[1:]
    main(action)
