"""Build both width-four KV arms with the retained B570 recipe."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_build as donor
from dflash2_primary_foundation_proof import historical_foundation

bank, builder, legacy = donor.bank, donor.builder, donor.legacy
source, require, validation = donor.source, donor.require, donor.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_kv_compact_native_v2'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
POLICY = 'sycl_verify_window_policy_test'
TARGETS = [*legacy.TARGETS, POLICY]
COMPONENT = 'decode_kv_compact_misses_v3'
COMPONENT_RESULT = 'ec02b08706cc8cd34d7dd199fd92e18dc6368e03'
COMPONENT_SOURCE = 'fdfaf0628d5e37c18bb32494015f426ab4a94ec5'
KV_UNITS = ('src/kernels/sycl/decode_kv_stream.cpp', 'include/strata/kernels/kv_stream.hpp')
REQUIRED = (*KV_UNITS, 'src/core/verify.cpp', 'src/program/generate.cpp',
            'include/strata/core/verify.hpp', 'include/strata/core/verify_window_policy.hpp',
            'tests/core/verify_window_policy_test.cpp')
CONTROLLERS = (THIS, donor.THIS, legacy.THIS, 'bench/dflash2_decode_kv_compact_trial.py')
save_stage = builder.save


def inputs(revision):
    base = bank.previous.read(donor.ROOT / 'record.json')
    receipt = builder.compact(base)
    require(legacy.retained.closed(base, 'built') and base['recipe']['targets'] == legacy.TARGETS
            and validation.committed(bank.RESULT, (donor.KEY,)) == receipt,
            'require the exact retained dual-image B570 build')
    native, foundation = historical_foundation(expected=base['foundation'])
    require(native['external_inputs'] == base['external_inputs']
            and base['driver'] == builder.guards.driver_guard()
            and all(bank.sha(p) == h for p, h in base['build_tools'].items()), 'pinned toolchain or driver changed')
    fallback = base['binaries']['strata']
    require(Path(fallback['path']).stat().st_size == fallback['bytes']
            and bank.sha(fallback['path']) == fallback['sha256'], 'retain the known-good B570 executable')
    component = validation.committed(bank.RESULT, (COMPONENT,))
    require(component == bank.previous.historic(COMPONENT_RESULT, COMPONENT)
            and component['stage'] == 'closed' and component['complete'] and component['passed']
            and component['ownership_closed']
            and component['decision']['eligible_for_model_check'] and len(component['processes']) == 11
            and all(p['passed'] and p['ownership_closed'] and not p['fresh_faults'] for p in component['processes']),
            'require the closed, eligible width-four component comparison')
    pins = source.pin(bank.P, (*legacy.primary.PREFIXES, *CONTROLLERS))['source_sha256']
    payload = dict(source.blobs(bank.P, revision, pins))
    measured = dict(source.blobs(bank.P, COMPONENT_SOURCE, KV_UNITS))
    # The serving recipe treats misleading indentation as an error. Verify the
    # exact whitespace repair against the tested implementation.
    before, after = b'\n                mark_miss(m, b, need);\n', b'\n              mark_miss(m, b, need);\n'
    require(measured[KV_UNITS[0]].count(before) == 1, 'unexpected component preimage')
    measured[KV_UNITS[0]] = measured[KV_UNITS[0]].replace(before, after, 1)
    require(bank.stage.hashed(payload) == pins and set(REQUIRED) <= pins.keys()
            and all(payload[name] == raw for name, raw in measured.items()),
            'the complete model source or measured KV implementation changed')
    old, new = str(donor.ROOT), str(ROOT)
    recipe = base['recipe']
    configure = [arg.replace(old, new) for arg in recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')] and donor.previous.ENABLE in configure,
            'relocate the pinned dual-image recipe')
    return dict(source_commit=revision, native_source_commit=revision,
                controller_sources={p: h for p, h in pins.items() if p.endswith('.py')},
                source_files=pins, foundation=foundation, driver=base['driver'],
                external_inputs=base['external_inputs'], build_tools=base['build_tools'],
                base_binary=fallback, base_build_sha256=bank.signature(receipt),
                component_sha256=bank.signature(component),
                recipe=dict(configure=configure, targets=TARGETS, environment={
                    k: v.replace(old, new) for k, v in recipe['environment'].items()}),
                projection=dict(extra_aot_finalizations=[list(legacy.FINALIZATION)],
                                previous_build_failure='7722c6460')), payload, native, base


def check(row, committed=True):
    if committed:
        require(validation.committed(bank.RESULT, (KEY,)) == builder.compact(row), 'commit the preceding build stage')
    fields, _, native, _ = inputs(row['source_commit'])
    require(all(row[k] == v for k, v in fields.items())
            and {p.relative_to(TREE).as_posix() for p in TREE.rglob('*') if p.is_file()} == row['source_files'].keys()
            and all(bank.sha(TREE / p) == h for p, h in row['source_files'].items())
            and all(bank.sha(Path(pin['root']) / p) == h for pin in native['dependencies']
                    for p, h in pin['source_sha256'].items())
            and all(bank.sha(p) == h for p, h in row.get('configured_files', {}).items()),
            'materialized source, dependencies or configured recipe changed')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        require(not actual['partial_archive_reuse'] and actual['uncovered'] == 0
                and all(actual['compiled'].get(str(TREE / p)) == row['source_files'][p] for p in REQUIRED)
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
                and set(row['binaries']) == set(TARGETS)
                and all(bank.sha(b['path']) == b['sha256'] and Path(b['path']).stat().st_size == b['bytes']
                        for b in row['binaries'].values()), 'require a complete fresh serving and policy build')
    return native


def save(row):
    if row['stage'] == 'configured':
        root = ROOT / 'build'
        paths = [root / name for name in ('CMakeCache.txt', 'build.ninja', 'compile_commands.json')]
        paths.extend(sorted((root / 'CMakeFiles').glob('*.ninja')))
        row['configured_files'] = {str(p): bank.sha(p) for p in paths}
    save_stage(row)


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'configure', 'compile'),
            'use the pinned Python and a build stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        builder.KEY, builder.ROOT, builder.TARGETS = KEY, ROOT, TARGETS
        builder.check, builder.save = check, save
        if action == 'prepare':
            legacy.KEY, legacy.ROOT, legacy.TREE = KEY, ROOT, TREE
            legacy.inputs, legacy.check, legacy.save = inputs, check, save
            legacy.prepare(scope='Current committed SYCL source with a default-off width-four KV planner.',
                           retention='Keep the known-good JIT build. Use the candidate for same-build host policy, '
                                     'short admission and matched 96K tests before wider model qualification.')
        else:
            builder.execute(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
