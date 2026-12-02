"""Check the ordered-exp module identities and state on the repaired AOT build."""

import fcntl
import hashlib
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_module_only_fixture as collector
import dflash2_prefill_two_pass_aot_build as build
import dflash2_seeded_qsa_ordered_aot_fixture as reference


bank, builder, require = reference.bank, reference.builder, reference.require
legacy, probe = reference.legacy, reference.probe
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
SMOKE = 'dflash2_prefill_two_pass_aot_smoke_v1'
SUFFIX = 'dflash2_prefill_two_pass_aot_suffix_v1'


def fixture_inputs(case):
    native = bank.previous.read(build.ROOT / 'record.json')
    require(build.legacy.retained.closed(native, 'built'), 'require the exact repaired B570 AOT build')
    build.context().check(native)

    base = collector.baseline(metadata=True)
    evidence = native['projection']['attribution']
    trace = probe.validation.committed(bank.RESULT, (evidence['key'],))
    require(bank.signature(trace) == evidence['sha256']
            and base['build_sha256'] == native['base_build_sha256']
            and base['driver'] == native['driver'] == trace['driver']
            and base['tools'] == trace['collector_proof']['tools']
            and all(base[k] == trace[k] for k in ('boot', 'runtime_manifest', 'native_validation_probe')),
            'fixture, build and serving attribution must share the same runtime and collector')
    expected = reference.EXPECTED if case == 'smoke' else reference.EXPECTED_SUFFIX
    measured = {hashlib.sha256(kernel['name'].encode('ascii')).hexdigest()
                for kernel in evidence['first_longest_module']['kernel_names']
                if 'prefix_batch_impl' in kernel['name'] and not kernel['truncated']}
    require(measured and measured <= set(reference.EXPECTED_SUFFIX),
            'the fixture must exercise the prefill prefix specialization observed in the server')
    result = dict(base, fixture=native['binaries'][legacy.TARGET],
                  reference_build_sha256=native['base_build_sha256'],
                  build_sha256=bank.signature(builder.compact(native)),
                  native_source_commit=native['native_source_commit'],
                  expected_prefix_kernels=list(expected))
    if case == 'suffix':
        smoke = probe.validation.committed(probe.pti.RESULT, (SMOKE,))
        outcome, = smoke['outcomes']
        require(build.legacy.retained.closed(smoke, 'closed')
                and all(smoke[key] == result[key] for key in ('fixture', 'build_sha256', 'tools', 'boot', 'driver'))
                and outcome['coverage']['exact_FP32_state'] and not outcome['fresh_faults'],
                'pass the exact-state smoke case on this build before the retained-page suffix')
        result['smoke_evidence_sha256'] = bank.signature(smoke)
    return result


def experiment(case):
    ctx = reference.experiment(case)
    ctx.KEY = SMOKE if case == 'smoke' else SUFFIX
    ctx.ROOT = bank.B / ctx.KEY.replace('_', '-')
    ctx.THIS = THIS
    ctx.fixture_inputs = lambda: fixture_inputs(case)
    return ctx


if __name__ == '__main__':
    case, action = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and case in ('smoke', 'suffix')
            and action in ('prepare', 'run'), 'use pinned Python and one declared Arc fixture stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        ctx = experiment(case)
        if action == 'prepare':
            scope = legacy.SMOKE_SCOPE if case == 'smoke' else (
                'Verify the retained-page suffix on the repaired image, including exact output and invalid extents.')
            ctx.prepare(scope=scope)
        else:
            prefixes = legacy.SMOKE_PREFIXES if case == 'smoke' else (reference.SUFFIX_LINE,)
            ctx.execute(prefixes=prefixes)
