"""Build the measured QSA JIT route with a selectable startup schedule."""

import fcntl
import json
from pathlib import Path
import shlex
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_build as parent
import dflash2_primary_retained as retained


bank, builder, legacy, require = parent.bank, parent.builder, parent.legacy, parent.require
source, validation = parent.source, parent.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_jit_startup_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
PATCH = 'be884e31ca5e196837c3592dba53bc91509da561'
BEFORE = 'f9814487962eb0dabcde0f5f7a2c0d2fbce66b90'
EVIDENCE = '404bec78c2a0bdb5f972f13156a21017a15ea959'
CPU_RESULT = 'bench/results/2026-10-15-pr6-recovery-audit/cpu-profiler-current.json'
OVERLAYS = {
    'cmake/sycl_backend.cmake': 'f491b6e0982a70078360acf146cea0dc5014c20877ad98ed4e1392b2946fe18c',
    'include/strata/core/expert_source.hpp': '9aad0a199b3c511969cfd60fe7c56e89b1c22ba1b7649312b7c8212b7ee18013',
    'include/strata/kernels/qsa_bf16_prefix.hpp': 'dbc9c730aa03799a5a13f99507f2c907cdb18b198ee22da5eff2665c55d475bd',
    'src/core/expert_source.cpp': 'a51cc3309b70724968635c594de08f75d67f568d3b4bc1493ab559c06d63be03',
    'src/kernels/sycl/qsa_bf16_prefix.cpp': '3fe07f8df07069a89b787ba5f88461f3f7ede6e10418816a3e6f86b95309aac4',
    'src/program/generate.cpp': 'bb5827a0ceca9ae02126d69b429a683a80c556803025f6a69071916a92d6a1f2',
    'tests/core/expert_layout_test.cpp': '12486c72458eedd31fc11141e814b6522856da5e5c447d11fcf002e6891584dd',
}
FLAG = '-DSTRATA_QSA_PREFILL_STARTUP_JIT=1'
ENABLE = '-DSTRATA_SYCL_QSA_PREFILL_STARTUP_JIT:BOOL=ON'
QSA_FIXTURE = 'sycl_qsa_bf16_prefix_ordered_exp_test'
TARGETS = [*legacy.TARGETS, 'expert_layout_test', 'file_expert_source_test']
HOST_MARKERS = (
    'private buffered GGUF admits the control arm',
    'serial preparation runs on the caller and preserves every loaded byte',
    'overlapped preparation joins and preserves every loaded byte',
    'overlapped preparation failure joins before arena publication',
    'GGUF read failure after preparation does not publish a partial arena',
    'valid GGUF reopens after startup failures',
)
HOST_LIMITS = dict(wall=60, cpu=60, rss_cap=1 << 30, text_cap=256 << 10,
                   file_cap=2 << 20, total_cap=4 << 20)


def retained_binaries():
    refs = {}
    for root, key in ((retained.PRIMARY.ROOT, retained.PRIMARY.KEY), (parent.ROOT, parent.KEY)):
        row = bank.previous.read(root / 'record.json')
        require(retained.closed(row, 'built') and builder.compact(row) == validation.committed(bank.RESULT, (key,))
                and all(Path(item['path']).stat().st_size == item['bytes'] and bank.sha(item['path']) == item['sha256']
                        for item in row['binaries'].values()), 'preserve both qualified reference generations')
        refs[key] = row['binaries']
    require(sum(map(len, refs.values())) == 23, 'unexpected retained reference scope')
    return refs


def inputs(revision):
    old = bank.previous.read(parent.PRIME_ROOT / 'record.json')
    require(retained.closed(old, 'built') and builder.compact(old) == validation.committed(bank.RESULT, (parent.PRIME_KEY,)),
            'recover the retired JIT fixture build from its sealed source and recipe')
    fields, payload, native, _ = parent.prime_inputs(old['source_commit'])
    require(fields['source_files'] == old['source_files'] and fields['recipe'] == old['recipe'],
            'the original JIT fixture source or recipe changed')
    proof = json.loads(validation.git('show', EVIDENCE + ':' + CPU_RESULT))
    cases = [proof[f'dflash2_prefill_qsa_jit_prime_{index}_v1'] for index in range(4)]
    require(all(retained.closed(case, 'closed') and case['fixture'] == old['binaries'][QSA_FIXTURE]
                and case['build_sha256'] == bank.signature(builder.compact(old))
                and case['outcomes'][0]['passed'] and not case['outcomes'][0]['fresh_faults'] for case in cases)
            and cases[-1]['outcomes'][0]['trace']['decision']['repeatable_reuse'],
            'require the same measured QSA bundle preparation and reuse')
    merge = parent.previous.repaired.observer.parent.overlay.merge_delta
    projected = {path: merge(payload[path], path, BEFORE, PATCH) for path in OVERLAYS}
    require(bank.stage.hashed(projected) == OVERLAYS and all(
        merge(projected[path], path, PATCH, BEFORE) == payload[path] for path in projected),
        'startup changes must reverse on the original JIT projection')
    payload.update(projected)
    controller_pins = fields['controller_sources'] | {THIS: bank.sha(bank.P / THIS)}
    require(bank.stage.hashed(dict(source.blobs(bank.P, revision, controller_pins))) == controller_pins,
            'commit the exact startup build controller and its dependencies')
    old_root, new_root = str(parent.PRIME_ROOT), str(ROOT)
    recipe = dict(configure=[arg.replace(old_root, new_root) for arg in old['recipe']['configure']] + [ENABLE],
                  targets=TARGETS, environment={k: v.replace(old_root, new_root)
                                                for k, v in old['recipe']['environment'].items()})
    require(recipe['configure'][2:5] == [str(TREE), '-B', str(ROOT / 'build')], 'incorrect startup build paths')
    fields.update(source_commit=revision, native_source_commit=PATCH, native_base_commit=old['native_source_commit'],
                  controller_sources=controller_pins, source_files=bank.stage.hashed(payload), recipe=recipe,
                  base_build_sha256=bank.signature(builder.compact(old)), base_binary=old['binaries']['strata'],
                  retained_references=retained_binaries(),
                  projection=dict(overlays=OVERLAYS, fixture_evidence=EVIDENCE,
                                  fixture_evidence_sha256=bank.signature(cases)),
                  host_plan=dict(limits=HOST_LIMITS, env={'STRATA_UNBUFFERED_LOAD': '0', 'STRATA_ARENA_LOCK': '0'}))
    return fields, payload, native, old


def check(row, committed=True):
    if committed:
        require(validation.committed(bank.RESULT, (KEY,)) == builder.compact(row), 'commit the exact startup build stage')
    fields, _, native, old = inputs(row['source_commit'])
    require(all(row[k] == v for k, v in fields.items())
            and {path.relative_to(TREE).as_posix() for path in TREE.rglob('*') if path.is_file()} == row['source_files'].keys()
            and all(bank.sha(TREE / p) == h for p, h in row['source_files'].items())
            and all(bank.sha(p) == h for p, h in row.get('configured_files', {}).items()),
            'the startup source, recipe or references changed')
    if row['stage'] in ('configured', 'built'):
        units = bank.previous.read(ROOT / 'build' / 'compile_commands.json')
        generated = [item for item in units if item['file'] == str(TREE / 'src/program/generate.cpp')]
        require(len(generated) == 2 and all({FLAG, parent.PRIME_DEFINE} <= set(shlex.split(item['command']))
                                            for item in generated), 'both generators must contain the opt-in selector')
        prefix, = [item for item in units if item['file'] == str(TREE / legacy.UNIT)]
        flags = set(shlex.split(prefix['command']))
        require({parent.PRIME_DEFINE, '-fno-fast-math', '-ffp-contract=off'} <= flags
                and not any('STRATA_QSA_ORDERED_EXP_EXTERNAL' in arg or 'spir64_gen' in arg for arg in flags),
                'keep the measured JIT kernels and arithmetic settings')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        required = set(legacy.primary.REQUIRED_SOURCES) | (set(OVERLAYS) - {legacy.BACKEND})
        require(not actual['partial_archive_reuse'] and actual['uncovered'] == 0
                and actual['fresh_objects'] > old['actual_inputs']['fresh_objects']
                and all(actual['compiled'].get(str(TREE / p)) == row['source_files'][p] for p in required)
                and not actual.get('additional_AOT_finalizations')
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
                and set(row['binaries']) == set(TARGETS)
                and all(Path(b['path']).stat().st_size == b['bytes'] and bank.sha(b['path']) == b['sha256']
                        for b in row['binaries'].values()), 'require a coherent startup engine and host fixture')
    return native


def host():
    row = bank.previous.read(ROOT / 'record.json')
    require(retained.closed(row, 'built') and 'host' not in row, 'require one same-build host check')
    check(row)
    owner = builder.ownership.Owner(ROOT / 'host', lambda: bank.stage.write(ROOT / 'host_ownership.json', owner.commands))
    result = dict(passed=False)
    try:
        env = dict(row['recipe']['environment'], **row['host_plan']['env'])
        for target in ('expert_layout_test', 'file_expert_source_test'):
            binary = row['binaries'][target]
            args = [binary['path']]
            if target == 'expert_layout_test':
                args.append(str(TREE / 'tests/data/native_experts'))
            item, out, err = owner.run(target, args, env, TREE, **row['host_plan']['limits'])
            require(builder.ownership.closed(item) and item['exit_code'] == 0 and bank.sha(binary['path']) == binary['sha256'],
                    'host fixture failed: ' + target)
            if target == 'expert_layout_test':
                lines = out.read_text().splitlines()
                require(all(any(line.strip().startswith(marker) and line.endswith(' ok') for line in lines)
                            for marker in HOST_MARKERS), 'the host fixture did not exercise every startup arm and failure')
            result[target] = dict(binary=binary, exit_code=0, stdout_sha256=bank.sha(out), stderr_sha256=bank.sha(err))
        result['passed'] = True
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        row['host'] = result
        row['commands'] += owner.commands
        row['active'] = owner.active is not None
        row['ownership_closed'] = not row['active'] and all(builder.ownership.closed(item) for item in row['commands'])
        legacy.save(row)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'configure', 'compile', 'host'),
            'use the pinned interpreter and one declared startup stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        legacy.KEY, legacy.ROOT, legacy.TREE = KEY, ROOT, TREE
        legacy.inputs, legacy.check = inputs, check
        builder.KEY, builder.ROOT, builder.TARGETS = KEY, ROOT, TARGETS
        builder.check, builder.save = check, legacy.save
        if action == 'prepare':
            legacy.prepare(scope='Compare no preparation, serial preparation and buffered-GGUF overlap with the same JIT kernels.',
                           retention='Keep this third generation while qualifying and comparing startup overlap. '
                                     'Retire it at the first terminal rejection or after selecting a qualified reference.')
        elif action == 'host':
            host()
        else:
            builder.execute(action)
