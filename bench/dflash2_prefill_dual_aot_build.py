"""Rebuild the measured two-pass engine with both ordered-exp prefill images."""

import fcntl
from pathlib import Path
import shlex
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_two_pass_aot_build as previous
from dflash2_primary_foundation_proof import historical_foundation


bank, legacy, require = previous.bank, previous.legacy, previous.require
builder, source, validation = legacy.builder, previous.source, bank.basis.validation
KEY = 'dflash2_prefill_dual_aot_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PATCH = '8daac5da910e72b3ecbffe01cf08ec005099fe60'
PRIME_KEY = 'dflash2_prefill_qsa_jit_prime_native_v1'
PRIME_ROOT = bank.B / PRIME_KEY.replace('_', '-')
PRIME_TREE = PRIME_ROOT / 'source'
PRIME_BEFORE = '121cb1468579b43213f9c8c536a8ce42ca8a592e^'
PRIME_CHANGE = 'bb97c67e26d9e449acca8671c0e97131c0c91932'
PRIME_DEFINE = '-DSTRATA_QSA_PREFILL_JIT_PREPARE_TEST=1'
PRIME_FIXTURE_SOURCE = 'tests/sycl/qsa_bf16_prefix.cpp'
PRIME_OVERLAYS = {
    legacy.BACKEND: '13f071c9fd1e6687f4036345d463b89a02ed1e222dbaf67f15c87b0bc61741af',
    legacy.UNIT: 'f599cd887e8cc73dbf737bfab639aa120653c4a2b1f46a83bde08a72f12ec729',
    'include/strata/kernels/qsa_bf16_prefix.hpp': '2008c6b0fc90b204ff06055553e5cae267b1f108c54fa00a1631d1eb2e569f41',
    PRIME_FIXTURE_SOURCE: 'c037dd45c497e084c18907779bd51e931dc9eaa82151bd194baa9d78339c6ab6',
}
CALLER = 'src/prefill/layer_major.inc'
HEADER = 'include/strata/kernels/qsa_bf16_prefix.hpp'
OVERLAYS = {
    legacy.RULES: '1ca402ac4e774ef690be1d2e264bbda10eae70714db2f3219683aee0ca0e6514',
    legacy.UNIT: '3013c83fce269817819cf303aa5a47dfb831b5f4a74e56fb465228ff871521e3',
    HEADER: 'eb1d88f282251126440fabaa12f7871e69b498f669537b8a38182baac3a88c1c',
    CALLER: 'e12fae79b92877fd074f9d79071eb7d6a464dc28213d1c3f41e876e469744d7f',
}
SPEED = 'dflash2_prefill_two_pass_aot_speed_v1'
SUSTAINED = 'dflash2_prefill_two_pass_aot_continuation_v1'


def inputs(revision):
    old = bank.previous.read(previous.ROOT / 'record.json')
    build = builder.compact(old)
    speed = validation.committed(bank.RESULT, (SPEED,))
    sustained = validation.committed(bank.RESULT, (SUSTAINED,))
    require(legacy.retained.closed(old, 'built') and build == validation.committed(bank.RESULT, (previous.KEY,))
            and legacy.retained.closed(speed, 'closed') and speed['decision']['first_use_gain']
            and speed['arms']['aot']['native_build_sha256'] == bank.signature(build)
            and speed['arms']['aot']['binary'] == sustained['candidate'] == old['binaries']['strata']
            and not sustained['decision']['decode_preserved'], 'recover the measured prefill gain and decode screen')
    fields, original, native, base = previous.inputs(revision)
    require(bank.stage.hashed(original) == old['source_files'] and fields['recipe'] == old['recipe'],
            'recover the original measured AOT source and recipe')
    merge = previous.repaired.observer.parent.overlay.merge_delta
    projected = {path: merge(original[path], path, PATCH + '^', PATCH) for path in OVERLAYS}
    require(bank.stage.hashed(projected) == OVERLAYS and all(
        merge(projected[path], path, PATCH, PATCH + '^') == original[path] for path in OVERLAYS),
        'the four prefill deltas must reverse against the original source')

    controller = validation.git('show', revision + ':' + THIS)
    require(controller == (bank.P / THIS).read_bytes(), 'commit the exact dual-image build controller')
    fields['controller_sources'][THIS] = bank.sha(bank.P / THIS)
    fields.update(native_source_commit=PATCH, source_files=old['source_files'] | OVERLAYS)
    fields['projection'].update(dual_image_overlays=OVERLAYS, measured_aot_build_sha256=bank.signature(build),
                                speed_sha256=bank.signature(speed), sustained_sha256=bank.signature(sustained))
    recipe = fields['recipe']
    start, end = str(previous.ROOT), str(ROOT)
    configure = [arg.replace(start, end) for arg in recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')], 'the dual-image recipe relocation differs')
    fields['recipe'] = dict(configure=configure, targets=recipe['targets'], environment={
        key: value.replace(start, end) for key, value in recipe['environment'].items()})
    return fields, original | projected, native, base


def context():
    ctx = previous.context()
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.inputs = KEY, ROOT, TREE, inputs
    check = ctx.check

    def checked(row, committed=True):
        native = check(row, committed=committed)
        if row['stage'] == 'built':
            compiled = row['actual_inputs']['compiled']
            require(all(compiled.get(str(TREE / path)) == OVERLAYS[path]
                        for path in (CALLER, HEADER, legacy.UNIT)), 'the changed prefill sources were not compiled')
        return native

    ctx.check = checked
    return ctx


def prime_inputs(revision):
    import dflash2_prefill_rank_build as recovery

    base = bank.previous.read(ROOT / 'record.json')
    require(legacy.retained.closed(base, 'built') and base['native_source_commit'] == PATCH
            and validation.committed(bank.RESULT, (KEY,)) == builder.compact(base),
            'recover the measured dual-image source and toolchain recipe')
    native, foundation = historical_foundation(expected=base['foundation'])
    require(native['external_inputs'] == base['external_inputs'] and base['driver'] == builder.guards.driver_guard()
            and all(bank.sha(p) == h for p, h in base['build_tools'].items()), 'the toolchain or platform changed')

    def receipt(root, key):
        row = bank.previous.read(root / 'record.json')
        require(legacy.retained.closed(row, 'built') and builder.compact(row) == validation.committed(bank.RESULT, (key,)),
                'require the original closed prefill source receipt: ' + key)
        return row

    payload = recovery.donor_source(base, receipt)
    repaired = previous.repaired
    observer = repaired.observer
    tap = observer.parent
    merge = tap.overlay.merge_delta
    projected = {p: merge(payload[p], p, PRIME_BEFORE, PRIME_CHANGE) for p in PRIME_OVERLAYS}
    require(bank.stage.hashed(projected) == PRIME_OVERLAYS and all(
        merge(projected[p], p, PRIME_CHANGE, PRIME_BEFORE) == payload[p] for p in PRIME_OVERLAYS),
        'the pinned JIT-preparation delta must reverse on each original source')
    payload.update(projected)
    controls = source.pin(bank.P, (THIS, recovery.THIS, recovery.timing.THIS, previous.THIS, legacy.THIS,
                                    repaired.THIS, observer.THIS, tap.THIS, tap.overlay.THIS,
                                    'bench/sycl/prefill_sweep_check.py', 'bench/sycl/dflash2_primary_foundation_proof.py',
                                    'tools/sycl', *bank.basis.POLICIES))['source_sha256']
    require(bank.stage.hashed(dict(source.blobs(bank.P, revision, controls))) == controls,
            'commit the exact JIT-preparation build controllers first')
    old, new = str(ROOT), str(PRIME_ROOT)
    command = [arg.replace(old, new) for arg in base['recipe']['configure']]
    require(command[2:5] == [str(PRIME_TREE), '-B', str(PRIME_ROOT / 'build')]
            and command.count(previous.ENABLE) == 1 and base['recipe']['targets'] == legacy.TARGETS,
            'unexpected dual-image configure recipe')
    command[command.index(previous.ENABLE)] = previous.ENABLE.removesuffix('ON') + 'OFF'
    command.append('-DSTRATA_SYCL_QSA_PREFILL_JIT_PREPARE_TEST:BOOL=ON')
    fields = dict(source_commit=revision, native_source_commit=PRIME_CHANGE, native_base_commit=PATCH,
                  controller_sources=controls, source_files=bank.stage.hashed(payload),
                  base_build_sha256=bank.signature(builder.compact(base)), base_binary=base['binaries']['strata'],
                  driver=base['driver'], foundation=foundation, external_inputs=base['external_inputs'],
                  build_tools=base['build_tools'], projection=dict(overlays=PRIME_OVERLAYS),
                  recipe=dict(configure=command, targets=legacy.TARGETS, environment={
                      k: v.replace(old, new) for k, v in base['recipe']['environment'].items()}))
    return fields, payload, native, base


def prime_check(row, committed=True):
    if committed:
        require(validation.committed(bank.RESULT, (PRIME_KEY,)) == builder.compact(row),
                'commit the exact JIT-preparation build stage')
    fields, _, native, _ = prime_inputs(row['source_commit'])
    require(all(row[k] == v for k, v in fields.items())
            and {p.relative_to(PRIME_TREE).as_posix() for p in PRIME_TREE.rglob('*') if p.is_file()} == row['source_files'].keys()
            and all(bank.sha(PRIME_TREE / p) == h for p, h in row['source_files'].items())
            and all(bank.sha(p) == h for p, h in row.get('configured_files', {}).items()),
            'the JIT-preparation source materialization or build recipe changed')
    if row['stage'] in ('configured', 'built'):
        database = bank.previous.read(PRIME_ROOT / 'build' / 'compile_commands.json')
        for name in (legacy.UNIT, PRIME_FIXTURE_SOURCE):
            unit, = [c for c in database if c['file'] == str(PRIME_TREE / name) and
                     (name == legacy.UNIT or 'sycl_qsa_bf16_prefix_ordered_exp_test.dir/' in c['command'])]
            flags = set(shlex.split(unit['command']))
            require({PRIME_DEFINE, '-fno-fast-math', '-ffp-contract=off'} <= flags
                    and not any('STRATA_QSA_ORDERED_EXP_EXTERNAL' in flag or 'spir64_gen' in flag for flag in flags),
                    'the ordered-exp probe must use the opt-in JIT build and original FP contract')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        required = (*legacy.primary.REQUIRED_SOURCES, legacy.UNIT, PRIME_FIXTURE_SOURCE)
        require(not actual['partial_archive_reuse'] and actual['uncovered'] == 0
                and all(actual['compiled'].get(str(PRIME_TREE / p)) == row['source_files'][p] for p in required)
                and not actual.get('additional_AOT_finalizations')
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
                and set(row['binaries']) == set(legacy.TARGETS)
                and all(Path(b['path']).stat().st_size == b['bytes'] and bank.sha(b['path']) == b['sha256']
                        for b in row['binaries'].values()), 'require a fresh JIT engine and packed-suffix fixture')
    return native


if __name__ == '__main__':
    prime = sys.argv[1:2] == ['--jit-prime']
    if prime:
        del sys.argv[1]
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON
            and action in ('prepare', 'configure', 'compile'), 'select a declared dual-image build stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        if prime:
            legacy.KEY, legacy.ROOT, legacy.TREE = PRIME_KEY, PRIME_ROOT, PRIME_TREE
            legacy.inputs, legacy.check = prime_inputs, prime_check
            builder.KEY, builder.ROOT, builder.TARGETS = PRIME_KEY, PRIME_ROOT, legacy.TARGETS
            builder.check, builder.save = prime_check, legacy.save
            if action == 'prepare':
                legacy.prepare(scope='Keep the measured ordered-exp arithmetic and test online JIT preparation.',
                               retention='Retain for the paired packed-suffix tests and review after module reuse is decided.')
            else:
                builder.execute(action)
            sys.exit(0)
        ctx = context()
        legacy.KEY, legacy.ROOT, legacy.TREE = KEY, ROOT, TREE
        legacy.inputs, legacy.check = inputs, ctx.check
        builder.KEY, builder.ROOT, builder.TARGETS = KEY, ROOT, legacy.TARGETS
        builder.check, builder.save = ctx.check, legacy.save
        if action == 'prepare':
            legacy.prepare(scope='Keep both B570 AOT and JIT ordered-exp prefill images on the measured two-pass source.',
                           retention='Keep through paired prefix and retained-page fixtures. Review at the first failed '
                                     'gate or when selecting the matched same-image prefill and decode comparisons.')
        else:
            builder.execute(action)
