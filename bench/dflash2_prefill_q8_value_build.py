"""Build the current SYCL engine and Q8 V fixture with the retained B570 recipe."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_ranked_refill_build as foundation


bank, primary, builder, require = foundation.bank, foundation.primary, foundation.builder, foundation.require
source, validation = bank.stage.source, bank.basis.validation
KEY = 'dflash2_prefill_q8_value_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
FIXTURE = 'sycl_qsa_q8_value_bench'
HOST = 'prefill_layer_major_plan_test'
TARGETS = [*primary.TARGETS, FIXTURE, HOST]
COMPONENT = '327a0e767f9ffb9419d8d86fb37788ac2c557347'
DECODE_ROOT = bank.B / 'dflash2-decode-kv-compact-native-v3'
DECODE_SPEED = 'ec73f43afc7176391e5b8c3c9260b4041e0d08a9'
CONTROLLERS = (THIS, foundation.THIS, foundation.retained.THIS, 'bench.sh',
               'tools/strata_bench.py', 'tools/prefill_scaling_bench.py', 'data/expert-profile.bin')
PREFIXES = (*primary.PREFIXES, *CONTROLLERS)
REQUIRED = (*primary.REQUIRED_SOURCES, 'src/prefill/layer_major.inc',
            'include/strata/prefill/expert_bank_plan.hpp',
            'src/prefill/layer_major_plan_test.cpp', 'src/kernels/sycl/qsa_bf16_prefix.cpp',
            'include/strata/kernels/qsa_bf16_prefix.hpp', 'tests/sycl/qsa_bf16_prefix_layout_bench.cpp')


def historical_sources(revision, prefixes):
    names = source.git(bank.P, 'ls-tree', '-r', '--name-only', '-z', revision, '--', *prefixes)
    paths = names.decode().rstrip('\0').split('\0')
    require(paths and all(paths), 'the recorded source inventory is missing')
    return dict(source.blobs(bank.P, revision, paths))


def inputs(revision, *, historical=False):
    reference, base, native, _, controls = foundation.retained_build_inputs(
        revision, CONTROLLERS, historical_controls=historical)
    component = bank.previous.historic(COMPONENT, 'prefill_qsa_q8_value_v6')
    require(component['component_performance_gate'] and not component['model_tested']
            and tuple(s['stage'] for s in component['stages']) == ('build', 'smoke', 'boundary', '0', '1', '2')
            and all(s['passed'] and s['ownership_closed'] and not s.get('fresh_faults') for s in component['stages'])
            and component['stages'][2]['compact_allocations']['262144']['payload_bytes'] == 270532608,
            'require the closed compact Q8 scratch component')
    decode = bank.previous.read(DECODE_ROOT / 'record.json')
    speed = bank.previous.historic(DECODE_SPEED, 'dflash2_decode_kv_compact_long_speed_v1')
    decode_binary = decode['binaries']['strata']
    require(foundation.retained.closed(decode, 'built')
            and foundation.retained.closed(speed, 'closed')
            and speed['decision']['eligible_for_qualification'] and speed['binary'] == decode_binary
            and speed['native_source_commit'] == decode['native_source_commit']
            and speed['native_build_sha256'] == bank.signature(builder.compact(decode))
            and bank.sha(decode_binary['path']) == decode_binary['sha256'],
            'keep the independent compact-KV reference through the prefill trial')
    if historical:
        payload = historical_sources(revision, PREFIXES)
        files = bank.stage.hashed(payload)
    else:
        files = source.pin(bank.P, PREFIXES)['source_sha256']
        payload = dict(source.blobs(bank.P, revision, files))
        require(bank.stage.hashed(payload) == files, 'commit the complete current SYCL source and fixture')
    old, new = str(primary.ROOT), str(ROOT)
    recipe = base['recipe']
    configure = [arg.replace(old, new) for arg in recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')]
            and recipe['targets'] == primary.TARGETS, 'relocate the retained compiler recipe')
    fields = dict(source_commit=revision, native_source_commit=revision, source_files=files,
                  controller_sources=controls, foundation=base['foundation'],
                  external_inputs=base['external_inputs'], build_tools=base['build_tools'],
                  driver=reference['driver'], base_build_sha256=reference['native_build_sha256'],
                  retained_references={'prefill': reference['binary'], 'decode': decode_binary},
                  component_evidence=COMPONENT, component_sha256=bank.signature(component),
                  recipe=dict(configure=configure, targets=TARGETS,
                              environment={k: v.replace(old, new) for k, v in recipe['environment'].items()}))
    return fields, payload, native


def check(row, committed=True, *, historical=False):
    require(not historical or (committed and foundation.retained.closed(row, 'built')),
            'historical verification requires a closed committed build')
    if committed:
        require(validation.committed(bank.RESULT, (KEY,)) == builder.compact(row),
                'commit the preceding whole-engine build stage')
    fields, _, native = inputs(row['source_commit'], historical=historical)
    require(all(row[k] == v for k, v in fields.items())
            and {p.relative_to(TREE).as_posix() for p in TREE.rglob('*') if p.is_file()} == row['source_files'].keys()
            and all(bank.sha(TREE / p) == h for p, h in row['source_files'].items())
            and all(bank.sha(p) == h for p, h in row.get('configured_files', {}).items()),
            'materialized source or configured recipe differs')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        require(not actual['partial_archive_reuse'] and actual['uncovered'] == 0
                and all(actual['compiled'].get(str(TREE / p)) == row['source_files'][p] for p in REQUIRED)
                and all(bank.sha(p) == h for kind in bank.previous.ACTUAL for p, h in actual[kind].items())
                and set(row['binaries']) == set(TARGETS)
                and all(Path(b['path']).stat().st_size == b['bytes'] and bank.sha(b['path']) == b['sha256']
                        for b in row['binaries'].values()), 'require a coherent engine and same-library fixtures')
    return native


def save(row):
    if row['stage'] == 'configured':
        build = ROOT / 'build'
        inputs = [build / p for p in ('CMakeCache.txt', 'compile_commands.json', 'build.ninja')]
        inputs.extend(sorted((build / 'CMakeFiles').glob('*.ninja')))
        row['configured_files'] = {str(p): bank.sha(p) for p in inputs}
    primary.publish(row)


def prepare():
    require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT),
            'inspect the prior compact model build attempt')
    revision = source.git(bank.P, 'rev-parse', 'HEAD').decode().strip()
    fields, payload, _ = inputs(revision)
    ROOT.mkdir(mode=0o700)
    for name in ('owned', 'tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    for path, raw in payload.items():
        target = TREE / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    row = dict(fields, stage='prepared', commands=[], active=False, complete=False, passed=False,
               ownership_closed=True, scope='Same-engine long prefill capacity trial at 233600 fresh tokens.',
               retention='Temporary third generation for same-library layout, whole-model and handoff gates. '
                         'Keep both measured phase references and retire this generation on trial closure.')
    check(row, committed=False)
    save(row)


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'configure', 'compile'),
            'select one build stage with the pinned interpreter')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        builder.KEY, builder.ROOT, builder.TARGETS = KEY, ROOT, TARGETS
        builder.check, builder.save = check, save
        if action == 'prepare':
            prepare()
        else:
            builder.execute(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
