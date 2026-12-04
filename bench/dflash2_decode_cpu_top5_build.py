"""Build the original and delayed DFlash2 CPU top-five trials."""

import fcntl
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_rank_build as recovery
from dflash2_prefill_rank_build import OverlayBuild, RANK, bank, main, require, validation
from official_model_sources import merge_delta, once


THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
HOST = 'tests/core/expert_dispatch_bounds.cpp'
CAPTURE = 'c623bcc557dc80a87452a13e1cf77fcf75219977'
REPLAY = 'dflash2_decode_fixed_topk_replay_v1'


def qualified_replay(_base_binary, _base_sha256):
    row = validation.committed(bank.RESULT, (REPLAY,))
    require(row['source_commit'] == CAPTURE and row['workloads'].keys() == {'regular-code', 'varied-prose'} and all(
        w['matched_work'] and w['eligible'] and w['points']['5']['modeled_cpu_ms_per_output'] <= 6000 / 70
        for w in row['workloads'].values()), 'require the completed two-workload CPU top-five replay')
    return dict(cpu_top5_replay_sha256=bank.signature(row))


TOP5 = OverlayBuild(
    'dflash2_decode_cpu_top5_native_v1',
    '8d4dc9ddfc514e74371f5ccb63af7aac660402a3',
    'ca77fa71328dcd60da3c254010255c07407f734f',
    {'include/strata/core/expert_source.hpp': '29849f927c37652b1d9c1939bd6d11cda6cb600d7af36c957a117934340d7a89',
     'src/core/expert_source.cpp': '495e5b35014a71aa1fe09ddab43cff1e8132bdff91876187c6c74716dcd97a9e',
     'src/program/generate.cpp': 'da8ea3cc0fadd971dc100b8064275e3baad9d55888456daff63e024ea0560a45',
     HOST: 'c36e54a0985de8207f72a3e4f2ec1ac6ce7427547d9dc6dadcb6e676e6de9e15'},
    HOST, 'sycl_expert_dispatch_bounds_test', 'decode_cpu_top5_bounds',
    'expert-dispatch-bounds: passed cases=10 phase=2 GPU_executed=0\n', 'decode_cpu_top5_overlays',
    'Check the DFlash2 CPU tail omission against the same-binary stock verifier.',
    'Retire the completed rank-observer generation before building. Preserve both serving references through the trial.',
    (THIS,), qualified_replay)


DELAYED_KEY = 'dflash2_decode_cpu_top5_delayed_native_v1'
DELAYED_ROOT = bank.B / DELAYED_KEY.replace('_', '-')
MASS_KEY = 'dflash2_decode_cpu_tail_mass_native_v1'
MASS_ROOT = bank.B / MASS_KEY.replace('_', '-')
MASS = '381aa5038f4c1fb04b49f96ab20244f398badfc2'
SPEED = 'dee9af18dc99ed0bd52664afd082c2eb70e5c690'
SPEED_KEY = 'dflash2_decode_cpu_top5_speed_v2'
DELAY = 'a95636ea9'
GENERATOR = 'src/program/generate.cpp'


def delayed_generator(original):
    # Reuse the committed delayed-window and request-state changes. Keep the
    # recovered engine's extra weighted option at the two overlapping seams.
    weighted = b'        const bool weighted_tail = cpu_top5 && std::strncmp(cpu_top5, "mass=", 5) == 0;\n'
    weighted_report = (
        b'            if (weighted_tail) {\n'
        b'                std::fprintf(stderr, "strata serve: DFLASH2_CPU_TAIL_MASS fraction=%.17g omitted_entries=%lld\\n",\n'
        b'                             drive.d.decode_cpu_tail_mass, (long long) drive.decode_top5_omitted);\n'
        b'            } else if (decode_cpu_top5) {\n')
    stock_report = b'            if (decode_cpu_top5) {\n'
    stock_selector = b'        const bool decode_cpu_top5 = cpu_top5 && std::strcmp(cpu_top5, "1") == 0;\n'
    weighted_selector = b'        const bool decode_cpu_top5 = cpu_top5 && (std::strcmp(cpu_top5, "1") == 0 || weighted_tail);\n'
    stock_help = b'accepts 0 or 1\\n'
    weighted_help = b'accepts 0, 1 or mass=<fraction>\\n'
    unweighted = once(once(once(once(original, weighted, b''), weighted_selector, stock_selector),
                           weighted_help, stock_help), weighted_report, stock_report)
    before = 'a626564d8^'
    patched = merge_delta(unweighted, GENERATOR, before, DELAY)
    require(merge_delta(patched, GENERATOR, DELAY, before) == unweighted,
            'the delayed dispatch change must reverse on the measured source')
    marker = b'            if (output_count_at_top5_start >= 0) {\n'
    limit = b'        constexpr int64_t cpu_top5_warmup_outputs = 32;\n'
    selected = b'        const bool decode_cpu_top5 = delay_cpu_top5 || (cpu_top5 && std::strcmp(cpu_top5, "1") == 0);\n'
    with_weight = once(patched, limit, weighted + limit)
    with_weight = once(with_weight, selected, selected.replace(b'= delay_cpu_top5', b'= weighted_tail || delay_cpu_top5'))
    with_weight = once(with_weight, b'accepts 0, 1 or after-32\\n', b'accepts 0, 1, after-32 or mass=<fraction>\\n')
    return once(with_weight, marker, weighted_report.replace(b'if (decode_cpu_top5)', b'if (output_count_at_top5_start >= 0)'))


def delayed_inputs(revision):
    history = json.loads(validation.git('show', SPEED + ':' + bank.RESULT.relative_to(bank.P).as_posix()))
    archived = bank.previous.read(MASS_ROOT / 'record.json')
    saved = recovery.builder.compact(archived)
    speed = history[SPEED_KEY]
    require(recovery.legacy.retained.closed(archived, 'built') and archived['native_source_commit'] == MASS
            and saved == history[MASS_KEY]
            and recovery.legacy.retained.closed(speed, 'closed') and speed['binary'] == archived['binaries']['strata']
            and speed['native_build_sha256'] == bank.signature(saved), 'require the closed fixed-five source and speed evidence')
    measured = bank.previous.read(recovery.parent.ROOT / 'record.json')
    dual = recovery.builder.compact(measured)
    require(recovery.legacy.retained.closed(measured, 'built') and dual == history[recovery.parent.KEY]
            and archived['base_build_sha256'] == bank.signature(dual), 'the measured dual image differs')
    native, foundation = recovery.foundation.historical_foundation(expected=archived['foundation'])
    require(native['external_inputs'] == archived['external_inputs']
            and all(bank.sha(p) == h for p, h in archived['build_tools'].items())
            and all(bank.sha(Path(dep['root']) / p) == h for dep in native['dependencies']
                    for p, h in dep['source_sha256'].items()), 'the pinned compiler or dependency differs')

    def receipt(root, key):
        row = bank.previous.read(root / 'record.json')
        require(recovery.legacy.retained.closed(row, 'built')
                and recovery.builder.compact(row) == history[key],
                'missing committed source donor: ' + key)
        return row

    payload = recovery.donor_source(measured, receipt)
    for path in archived['projection']['decode_cpu_tail_mass_overlays']:
        if path in payload:
            payload[path] = merge_delta(payload[path], path, TOP5.before, MASS)
        else:
            payload[path] = validation.git('show', MASS + ':' + path)
    require(bank.stage.hashed(payload) == archived['source_files'], 'recover the exact measured source inputs')
    payload[GENERATOR] = delayed_generator(payload[GENERATOR])
    source_files = bank.stage.hashed(payload)
    require([p for p in source_files if source_files[p] != archived['source_files'][p]] == [GENERATOR],
            'only the delayed serving selector may change')

    controls = (set(archived['controller_sources']) - {'bench/dflash2_decode_cpu_tail_mass_build.py'}) | {
        THIS, 'tools/sycl/official_model_sources.py'}
    pins = {name: bank.sha(bank.P / name) for name in sorted(controls)}
    require(bank.stage.hashed(dict(bank.stage.source.blobs(bank.P, revision, pins))) == pins,
            'commit the exact delayed build controllers')
    recipe = archived['recipe']
    old, new = str(MASS_ROOT), str(DELAYED_ROOT)
    configure = [arg.replace(old, new) for arg in recipe['configure']]
    require(configure[2:5] == [new + '/source', '-B', new + '/build'], 'relocate the original build recipe')
    fields = dict(source_commit=revision, native_source_commit=validation.git('rev-parse', DELAY).decode().strip(),
                  native_base_commit=MASS, base_binary=archived['binaries']['strata'],
                  base_build_sha256=bank.signature(saved), source_files=source_files, controller_sources=pins,
                  projection=dict(generator_sha256=source_files[GENERATOR], original_speed=bank.signature(speed),
                                  extra_aot_finalizations=archived['projection']['extra_aot_finalizations']),
                  driver=archived['driver'], foundation=foundation, external_inputs=native['external_inputs'],
                  build_tools=archived['build_tools'], recipe=dict(configure=configure, targets=recipe['targets'],
                      environment={k: v.replace(old, new) for k, v in recipe['environment'].items()}))
    return fields, payload, native, archived


def delayed_check(row, committed=True):
    builder = recovery.builder
    if committed:
        require(builder.compact(row) == validation.committed(bank.RESULT, (DELAYED_KEY,)),
                'commit the preceding delayed build stage')
    fields, _, native, archived = delayed_inputs(row['source_commit'])
    tree = DELAYED_ROOT / 'source'
    require(all(row[k] == v for k, v in fields.items()) and row['driver'] == builder.guards.driver_guard()
            and {p.relative_to(tree).as_posix() for p in tree.rglob('*') if p.is_file()} == fields['source_files'].keys()
            and all(bank.sha(tree / p) == h for p, h in fields['source_files'].items())
            and all(bank.sha(p) == h for p, h in row.get('configured_files', {}).items()),
            'delayed build source, configuration or driver changed')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        require(not actual['partial_archive_reuse'] and actual['uncovered'] == 0
                and actual['fresh_objects'] == archived['actual_inputs']['fresh_objects']
                and actual['compiled'].get(str(tree / GENERATOR)) == fields['source_files'][GENERATOR]
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
                and set(row['binaries']) == set(fields['recipe']['targets'])
                and all(Path(b['path']).stat().st_size == b['bytes'] and bank.sha(b['path']) == b['sha256']
                        for b in row['binaries'].values()), 'require the coherent delayed engine and every original target')
    return native


def delayed_main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'configure', 'compile'),
            'select one pinned delayed build stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder, legacy = recovery.builder, recovery.legacy
        builder.guards.no_model_owners([])
        legacy.KEY, legacy.ROOT, legacy.TREE = DELAYED_KEY, DELAYED_ROOT, DELAYED_ROOT / 'source'
        legacy.inputs, legacy.check = delayed_inputs, delayed_check
        builder.KEY, builder.ROOT, builder.check, builder.save = DELAYED_KEY, DELAYED_ROOT, delayed_check, legacy.save
        if action == 'prepare':
            require(not (MASS_ROOT / 'build').exists(), 'verify the retired source and live generation count')
            legacy.prepare(scope='Exact fixed-five build with the after-32 serving selector.',
                           retention='Compare short dispatch and clean first-long code and prose. Keep both validated fallbacks.')
        else:
            row = bank.previous.read(DELAYED_ROOT / 'record.json')
            builder.TARGETS = row['recipe']['targets']
            builder.execute(action)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--after-warmup']:
        delayed_main(*sys.argv[2:])
    else:
        require(not (RANK.root / 'build').exists(), 'retire the completed rank-observer build before the next generation')
        main(TOP5)
