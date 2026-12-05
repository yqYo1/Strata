"""Project grouped QSA IDs onto the measured two-pass JIT engine."""

import fcntl
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
import dflash2_prefill_owned_kv_stage_build as repaired
import dflash2_prefill_owned_kv_stage_speed as speed
from official_model_sources import merge_delta, once


bank, basis, require = repaired.bank, repaired.basis, repaired.require
builder, source = bank.builder, bank.stage.source
publish = builder.save
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_qsa_groups_native_v2'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
PATCH = 'a190f0f6822fd34b2c5f5634614c316e644d173d'
FIXTURE_PATCH = '09d636fb22614f9a4fdc51cd8e5a48a9da0db334'
ATTENTION = 'src/kernels/sycl/qsa_bf16_prefix.cpp'
SELECTOR = 'src/kernels/sycl/qsa_select.cpp'
FIXTURE = 'tests/sycl/qsa_bf16_prefix.cpp'
HEADER = 'include/strata/kernels/qsa_prefill_groups.hpp'
UNITS = (repaired.UNIT, SELECTOR, ATTENTION, FIXTURE)
BASE_TARGETS = repaired.observer.parent.overlay.build.primary.TARGETS
TARGETS = [*BASE_TARGETS, 'sycl_qsa_bf16_prefix_ordered_exp_test']


def between(raw, first, end):
    start = raw.index(first)
    return raw[start:raw.index(end, start)]


def reversible(raw, changes):
    projected = raw
    for old, new in changes:
        projected = once(projected, old, new)
    restored = projected
    for old, new in reversed(changes):
        restored = once(restored, new, old)
    require(restored == raw, 'source projection does not reverse')
    return projected


def attention_projection(raw, candidate):
    # The measured parent predates both optional image branches. Carry the
    # grouped template specialization and its JIT entry without either branch.
    include = b'#include "strata/kernels/f16_bits.hpp"\n'
    grouped_include = f'#include "{Path(HEADER).relative_to("include").as_posix()}"\n'.encode()
    require(candidate.count(grouped_include) == 1, 'grouped include differs from the owned source')
    last_parameter = b'bool OrderedExp = false, bool CaptureState = false>'
    assert_contract = b'  static_assert(!OrderedExp || (VectorV4 && !SubgroupSoftmax && !TilePacked));\n'
    cell = b'            const int64_t cell = ids[batch * cap + first + tid];\n'
    load = between(candidate, b'            int64_t cell;\n', b'            const int64_t logical =')
    entry = between(candidate, b'bool prefill_qsa_attend_grouped_ids(', b'\n#endif\n\n#ifndef')
    aot = between(entry, b'#ifdef STRATA_QSA_ORDERED_EXP_EXTERNAL\n', b'  return prefix_batch_impl')
    entry = once(entry, aot, b'')
    anchor = b'bool qsa_bf16_prefix_state_probe_batch('
    return reversible(raw, (
        (include, include + grouped_include),
        (last_parameter, last_parameter[:-1] + b', bool GroupedIds = false>'),
        (assert_contract, assert_contract + b'  static_assert(!GroupedIds || (OrderedExp && !CaptureState));\n'),
        (cell, load), (anchor, entry + b'\n\n' + anchor),
    ))


def fixture_projection(raw, original, candidate):
    # Preserve the older fixture's entry and gate protocol. Merge the fixture
    # body separately, ahead of the unrelated startup-preparation changes.
    anchor = b'int main(int argc,char **argv) {\n'
    body, entry = raw.split(anchor, 1)
    before, after = (data.split(anchor, 1)[0] for data in (original, candidate))
    with TemporaryDirectory(prefix='strata-grouped-fixture-') as directory:
        def merge(local, old, new):
            paths = [Path(directory) / name for name in ('local', 'before', 'after')]
            for path, data in zip(paths, (local, old, new), strict=True):
                path.write_bytes(data)
            return subprocess.check_output(['/usr/bin/git', 'merge-file', '-p', *paths], timeout=30)

        projected = merge(body, before, after)
        require(merge(projected, after, before) == body, 'fixture body projection does not reverse')
    option = b'std::string(argv[1])=="--packed-suffix"),"--smoke|--component|--packed-suffix required");'
    dispatch = b'    if (std::string(argv[1])=="--packed-suffix") {'
    trial = between(candidate, b'    if (mode == "--grouped-suffix") {\n',
                    b' else if (mode == "--packed-suffix"')
    require(trial.count(b'if (mode ==') == 2, 'expected the separate small and boundary fixture entries')
    trial = trial.replace(b'if (mode ==', b'if (std::string(argv[1])==')
    entry = reversible(entry, (
        (option, b'std::string(argv[1])=="--packed-suffix" || std::string(argv[1])=="--grouped-suffix" ||\n'
                 b'                         std::string(argv[1])=="--grouped-boundary"),'
                 b'"expected a QSA prefix fixture mode");'),
        (dispatch, trial + b' else if (std::string(argv[1])=="--packed-suffix") {'),
    ))
    return projected + anchor + entry


def inputs(revision):
    validation = basis.validation
    base = bank.previous.read(repaired.ROOT / 'record.json')
    compact = builder.compact(base)
    timing = validation.committed(bank.RESULT, (speed.KEY,))
    require(repaired.observer.parent.overlay.reference.closed(base, 'built')
            and compact == validation.committed(bank.RESULT, (repaired.KEY,))
            and timing['stage'] == 'closed' and timing['passed'] and timing['ownership_closed']
            and timing['decision']['prefill_screen_passed']
            and timing['binary'] == base['binaries']['strata']
            and timing['native_build_sha256'] == bank.signature(compact), 'recover the exact measured two-pass build')
    fields, payload, toolchain, _ = repaired.inputs(base['source_commit'])
    require(bank.stage.hashed(payload) == base['source_files'] and fields['recipe'] == base['recipe'],
            'recovered two-pass source or compiler recipe differs')
    candidate = dict(source.blobs(bank.P, PATCH, (repaired.UNIT, SELECTOR, ATTENTION, HEADER)))
    updated = {HEADER: candidate[HEADER], ATTENTION: attention_projection(payload[ATTENTION], candidate[ATTENTION]),
               FIXTURE: fixture_projection(payload[FIXTURE], validation.git('show', PATCH + '^:' + FIXTURE),
                                           validation.git('show', FIXTURE_PATCH + ':' + FIXTURE))}
    for path in (repaired.UNIT, SELECTOR):
        updated[path] = merge_delta(payload[path], path, PATCH + '^', PATCH)
        require(merge_delta(updated[path], path, PATCH, PATCH + '^') == payload[path],
                'projection does not reverse: ' + path)
    require(HEADER not in payload and all(updated[p] != payload[p] for p in UNITS),
            'unexpected grouped-ID source preimage')

    helpers = (THIS, repaired.THIS, repaired.observer.THIS, repaired.observer.parent.THIS,
               repaired.observer.parent.overlay.THIS, speed.THIS, 'tools/sycl/official_model_sources.py')
    controls = dict(source.blobs(bank.P, revision, helpers))
    require(all(raw == (bank.P / path).read_bytes() for path, raw in controls.items()),
            'commit the exact grouped-ID build controllers')
    recipe = base['recipe']
    old, new = str(repaired.ROOT), str(ROOT)
    configure = [arg.replace(old, new) for arg in recipe['configure']]
    require(recipe['targets'] == BASE_TARGETS and configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')]
            and not any('QSA_PREFILL_PREFIX_AOT' in arg or 'QSA_PREFILL_JIT_PREPARE' in arg for arg in configure),
            'the historical JIT build recipe differs')
    fields.update(source_commit=revision, native_base_commit=base['native_source_commit'], native_source_commit=PATCH,
                  overlay_commit=PATCH, native_deltas=[*base['native_deltas'], PATCH, FIXTURE_PATCH],
                  grouped_overlays=bank.stage.hashed(updated), source_files=base['source_files'] | bank.stage.hashed(updated),
                  controller_sources=fields['controller_sources'] | bank.stage.hashed(controls),
                  paired_baseline_sha256=bank.signature(timing), base_build_sha256=bank.signature(compact),
                  base_binary=base['binaries']['strata'],
                  recipe=dict(configure=configure, targets=TARGETS,
                              environment={k: v.replace(old, new) for k, v in recipe['environment'].items()}))
    return fields, payload | updated, toolchain


def check(row, committed=True):
    if committed:
        require(builder.compact(row) == basis.validation.committed(bank.RESULT, (KEY,)),
                'commit the preceding grouped-ID build stage')
    fields, _, toolchain = inputs(row['source_commit'])
    require(all(row[k] == v for k, v in fields.items()) and row['driver'] == builder.guards.driver_guard()
            and {p.relative_to(TREE).as_posix() for p in TREE.rglob('*') if p.is_file()} == row['source_files'].keys()
            and all(bank.sha(TREE / p) == h for p, h in row['source_files'].items())
            and all(bank.sha(p) == h for p, h in row.get('configured_files', {}).items()),
            'grouped-ID source, configuration or runtime changed')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        require(not actual['partial_archive_reuse'] and actual['uncovered'] == 0
                and all(actual['compiled'].get(str(TREE / p)) == row['source_files'][p] for p in (*UNITS, HEADER))
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
                and set(row['binaries']) == set(TARGETS)
                and all(Path(b['path']).stat().st_size == b['bytes'] and bank.sha(b['path']) == b['sha256']
                        for b in row['binaries'].values()), 'require the coherent serving and suffix fixture build')
    return toolchain


def save(row):
    if row['stage'] == 'configured':
        build = ROOT / 'build'
        paths = [build / name for name in ('CMakeCache.txt', 'build.ninja', 'compile_commands.json')]
        paths.extend(sorted((build / 'CMakeFiles').glob('*.ninja')))
        row['configured_files'] = {str(p): bank.sha(p) for p in paths}
    publish(row)


def prepare(revision):
    require(not ROOT.exists() and KEY not in basis.validation.committed(bank.RESULT), 'inspect prior grouped-ID state')
    require(not (bank.B / 'dflash2-prefill-full-bank-source-native-v1' / 'build').exists(),
            'close and review the full-bank comparison generation first')
    fields, payload, _ = inputs(revision)
    ROOT.mkdir(mode=0o700)
    for name in ('owned', 'tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    for name, raw in payload.items():
        path = TREE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    row = dict(fields, stage='prepared', commands=[], active=False, passed=False, complete=False, ownership_closed=True,
               scope='Compare only the grouped QSA IDs on the measured two-pass JIT engine.',
               retention='Retain for grouped suffix safety, model admission and same-binary timing. Review at closure.')
    check(row, committed=False)
    save(row)


def main(action):
    require(sys.executable == basis.reference.model.PYTHON
            and action in ('source-check', 'prepare', 'configure', 'compile'), 'use the pinned interpreter and stage')
    revision = basis.validation.git('rev-parse', 'HEAD').decode().strip()
    if action == 'source-check':
        fields, payload, _ = inputs(revision)
        print(f'Recovered {len(payload)} native inputs with grouped overlays {fields["grouped_overlays"]}.')
        return
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        builder.ROOT, builder.KEY, builder.TARGETS = ROOT, KEY, TARGETS
        builder.check, builder.save = check, save
        if action == 'prepare':
            prepare(revision)
        else:
            builder.execute(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
