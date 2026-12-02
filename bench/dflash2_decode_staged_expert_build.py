"""Build the retained Arc image with single-expert staging and its parity fixture."""

import fcntl
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_build as parent


bank, builder, source, validation, require = (
    parent.bank, parent.builder, parent.source, parent.validation, parent.require)
legacy = parent.legacy
KEY = 'dflash2_decode_staged_expert_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE, BUILD = ROOT / 'source', ROOT / 'build'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
BEFORE = '4e91a72e4f6efe8b5ef8031604d0f624b5fcdf4c'
AFTER = '1d0cedda53872bf78d63105ee8210f4b95877c79'
OVERLAYS = {
    'include/strata/core/expert_source.hpp': 'd308694f622c0000e1b0c2f80b9610cb9bda8c2f6b164c65618eeb7edb7cc599',
    'include/strata/core/verify.hpp': '6cce8af7ed8ccf68f73c55ed8714608380ee4cd27643d1a56036df2d8c536d07',
    'include/strata/sycl/decode_segment_clocks.hpp': 'ceefacd30eea89dfd889f7dce465fe67ab728fb1a8fa33f0625f602fca69762d',
    'src/core/expert_source.cpp': '6655ef3cddfc9b0ba9467a4aa89103c5a5d0c84eca9dc03c29d34dab88044dbe',
    'src/core/verify.cpp': 'f878f2ec9acfcc203980adc5ee9309ec321ee62b3940344070a7ff8a5bfa9a2d',
    'tests/sycl/mmvq.cpp': '1e7cb014c1863a3c15737ce9a24b9ef4cba0812b5c50bac6f543f14b6ca0f63c',
}
FIXTURE = 'sycl_mmvq_test'
FIXTURE_OBJECT = Path(f'CMakeFiles/{FIXTURE}.dir/tests/sycl/mmvq.cpp.o')
GRAPH_READER = 'bench/sycl/decode_segment_envelopes.py'
GDN_COMPARISON = bank.B / 'dflash2-decode-gdn-model-speed-v1' / 'record.json'


def archived(module):
    row = bank.previous.read(module.ROOT / 'record.json')
    compact = builder.compact(row)
    require(legacy.retained.closed(row, 'built') and compact == validation.committed(bank.RESULT, (module.KEY,)),
            'require the committed build receipt: ' + module.KEY)
    return row, bank.signature(compact)


def original_source(measured):
    previous = parent.previous
    repaired, repaired_sha = archived(previous.repaired)
    aot, aot_sha = archived(previous)
    require(aot['base_binary'] == repaired['binaries']['strata']
            and aot['base_build_sha256'] == repaired_sha
            and measured['projection']['measured_aot_build_sha256'] == aot_sha,
            'the dual-image ancestry differs')
    fields, payload, native, _ = previous.repaired.inputs(repaired['source_commit'])
    require(fields['source_files'] == bank.stage.hashed(payload) == repaired['source_files']
            and fields['recipe'] == repaired['recipe'], 'recover the measured repaired source and recipe')
    aot_source = previous.projected_source(payload)
    require(bank.stage.hashed(aot_source) == aot['source_files'], 'recover the measured AOT input')
    merge = previous.repaired.observer.parent.overlay.merge_delta
    projected = {name: merge(aot_source[name], name, parent.PATCH + '^', parent.PATCH) for name in parent.OVERLAYS}
    require(bank.stage.hashed(projected) == parent.OVERLAYS
            and bank.stage.hashed(aot_source | projected) == measured['source_files']
            and bank.stage.hashed(dict(source.blobs(bank.P, measured['source_commit'],
                                                   measured['controller_sources']))) == measured['controller_sources'],
            'recover the exact dual-image source')
    return aot_source | projected, native, merge


def compile_commands(root):
    return json.loads((root / 'build' / 'compile_commands.json').read_text().replace(str(root), '<build-root>'))


def inputs(revision):
    measured, identity = archived(parent)
    payload, native, merge = original_source(measured)
    changed = {name: merge(payload[name], name, BEFORE, AFTER) for name in OVERLAYS}
    require(bank.stage.hashed(changed) == OVERLAYS
            and all(merge(changed[name], name, AFTER, BEFORE) == payload[name] for name in changed),
            'the six-file staging delta must reverse on the measured engine')
    controls = source.pin(bank.P, (THIS, GRAPH_READER, 'bench/sycl', 'tools/sycl', *bank.basis.POLICIES,
                                  *measured['controller_sources']))['source_sha256']
    require(bank.stage.hashed(dict(source.blobs(bank.P, revision, controls))) == controls,
            'commit the exact staging build controller and readers')
    recipe, old = measured['recipe'], str(parent.ROOT)
    command = [arg.replace(old, str(ROOT)) for arg in recipe['configure']]
    require(command[2:5] == [str(TREE), '-B', str(BUILD)] and FIXTURE not in recipe['targets'],
            'relocate the measured build recipe and add only the staged expert fixture')
    paths = {name: measured[name] for name in ('driver', 'foundation', 'external_inputs', 'build_tools')}
    fields = dict(paths, source_commit=revision, native_source_commit=AFTER, native_base_commit=parent.PATCH,
                  base_binary=measured['binaries']['strata'], base_build_sha256=identity,
                  source_files=measured['source_files'] | OVERLAYS, controller_sources=controls,
                  recipe=dict(configure=command, targets=[*recipe['targets'], FIXTURE],
                              environment={k: v.replace(old, str(ROOT)) for k, v in recipe['environment'].items()}),
                  projection=dict(measured['projection'], staging_overlays=OVERLAYS))
    return fields, payload | changed, native, measured


def check(row, committed=True):
    if committed:
        require(validation.committed(bank.RESULT, (KEY,)) == builder.compact(row), 'commit the previous build stage')
    fields, _, native, measured = inputs(row['source_commit'])
    require(all(row[key] == value for key, value in fields.items())
            and {p.relative_to(TREE).as_posix() for p in TREE.rglob('*') if p.is_file()} == row['source_files'].keys()
            and all(bank.sha(TREE / p) == h for p, h in row['source_files'].items())
            and all(bank.sha(p) == h for group in ('build_tools', 'configured_files') for p, h in row.get(group, {}).items())
            and bank.sha(row['base_binary']['path']) == row['base_binary']['sha256']
            and row['driver'] == builder.guards.driver_guard(), 'frozen source, tools or measured fallback changed')
    if row['stage'] in ('configured', 'built'):
        baseline = str(parent.ROOT / 'build' / 'compile_commands.json')
        require(bank.sha(baseline) == measured['configured_files'][baseline]
                and compile_commands(ROOT) == compile_commands(parent.ROOT), 'configured compiler commands differ')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        originals = {Path(p).relative_to(parent.ROOT / 'build') for p in measured['actual_inputs']['objects']}
        require({Path(p).relative_to(BUILD) for p in actual['objects']} == originals | {FIXTURE_OBJECT}
                and not actual['partial_archive_reuse'] and actual['uncovered'] == 0
                and all(actual['compiled'].get(str(TREE / p)) == h for p, h in OVERLAYS.items())
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
                and set(row['binaries']) == set(row['recipe']['targets'])
                and all(Path(b['path']).stat().st_size == b['bytes'] and bank.sha(b['path']) == b['sha256']
                        for b in row['binaries'].values()), 'missing fresh engine, dependency or fixture evidence')
    return native


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'configure', 'compile'),
            'use the pinned interpreter and one build stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        legacy.KEY, legacy.ROOT, legacy.TREE = KEY, ROOT, TREE
        legacy.inputs, legacy.check = inputs, check
        builder.KEY, builder.ROOT, builder.TARGETS = KEY, ROOT, (*legacy.TARGETS, FIXTURE)
        builder.check, builder.save = check, legacy.save
        if action == 'prepare':
            gdn = bank.previous.read(GDN_COMPARISON)
            require(gdn['stage'] in ('closed', 'failed') and gdn['ownership_closed'] and not gdn['active'],
                    'finish the existing GDN comparison before preparing another generation')
            legacy.prepare(scope='Compare single-expert staging on the measured retained JIT prefill route.',
                           retention='Keep through the sparse-tail safety check and the matched layer decision.')
        else:
            builder.TARGETS = bank.previous.read(ROOT / 'record.json')['recipe']['targets']
            builder.execute(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
