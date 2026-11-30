"""Qualify the isolated BMG prefill image with the existing Arc fixtures."""

import fcntl
import hashlib
import json
import sys
from pathlib import Path

import dflash2_qsa_prefix_aot_fixture as legacy
import dflash2_seeded_qsa_ordered_aot_build as build

bank, builder, probe, require = legacy.bank, legacy.builder, legacy.probe, legacy.require
THIS = str(Path(__file__).resolve().relative_to(bank.P))
SMOKE = 'dflash2_seeded_qsa_ordered_aot_smoke_v1'
SUFFIX = 'dflash2_seeded_qsa_ordered_aot_suffix_v2'
FAILED_SUFFIX = 'dflash2_seeded_qsa_ordered_aot_suffix_v1'
FAILED_COMMIT = '3aedfb65b68f8f4db8ff25853e4de3781c0838d0'
EXPECTED = (
    '9f538f5fd47cdeac9ceb6d79925aaebaa0615b60107bed23e249b8d9eb9a7ac7',
    'ad878cf15cc511fc4c0b080e61006217c61cf7c2edb5880160c07cc44d5d9f86',
)
# The ordered-exp retained-page branch submits its own packing lambda.
EXPECTED_SUFFIX = (*EXPECTED, '08c03341c4322c704eace4cd4b863f527f9f05b131b9a1b73d6fad19bedcde31')
SUFFIX_LINE = 'packed_suffix=PASS page_size=4 live_cells=71 transitions=14 invalid_extents=4'


def suffix_coverage(text):
    lines = text.splitlines()
    require(lines.count(SUFFIX_LINE) == 1 and sum(line.startswith('fixture_status=PASS ') for line in lines) == 1,
            'missing exact full/suffix equality, bounds or teardown')
    return dict(cases=1, transitions=14, rejected_extents=4)


def fixture_inputs(case):
    row = bank.previous.read(build.ROOT / 'record.json')
    require(build.legacy.retained.closed(row, 'built'), 'require the isolated BMG build')
    build.check(row)
    base = legacy.historical_collector(probe.basis())
    traced = bank.previous.historic(build.TRACE_COMMIT, build.TRACE_KEY)
    require(base['driver'] == row['driver'] == traced['driver'] and all(base[k] == traced[k] for k in (
            'boot', 'runtime_manifest', 'native_validation_probe'))
            and base['tools'] == traced['collector_proof']['tools'], 'require the previously qualified runtime and metadata collector')
    evidence = {}
    if case == 'suffix':
        smoke = probe.validation.committed(probe.pti.RESULT, (SMOKE,))
        outcome, = smoke['outcomes']
        require(build.legacy.retained.closed(smoke, 'closed') and smoke['fixture'] == row['binaries'][legacy.TARGET]
                and outcome['coverage']['exact_FP32_state'] and not outcome['fresh_faults'],
                'run the smaller exact-state Arc check before the suffix fixture')
        failed = probe.validation.committed(probe.pti.RESULT, (FAILED_SUFFIX,))
        historical = json.loads(probe.validation.git('show', FAILED_COMMIT + ':' +
                                str(probe.pti.RESULT.relative_to(bank.P))))[FAILED_SUFFIX]
        previous, = failed['outcomes']
        require(failed == historical and failed['stage'] == 'failed' and failed['ownership_closed']
                and failed['fixture'] == smoke['fixture'] and previous['native_exit_code'] == 0
                and previous['coverage'] == {'cases': 1, 'transitions': 14, 'rejected_extents': 4}
                and not previous['fresh_faults']
                and previous['error'] == "RuntimeError('the other ordered-exp probe or prefix variants must remain SPIR-V')",
                'preserve the original suffix identity failure before running the new check')
        evidence = dict(smoke_evidence_sha256=bank.signature(smoke), failed_suffix_sha256=bank.signature(failed))
    return dict(base, fixture=row['binaries'][legacy.TARGET], reference_build_sha256=row['base_build_sha256'],
                build_sha256=bank.signature(builder.compact(row)), native_source_commit=row['native_source_commit'],
                expected_prefix_kernels=list(EXPECTED if case == 'smoke' else EXPECTED_SUFFIX), **evidence)


def experiment(case):
    ctx = bank.basis.core.source.device.load_module('seeded_ordered_exp_' + case, legacy.__file__)
    ctx.KEY = SMOKE if case == 'smoke' else SUFFIX
    ctx.ROOT = bank.B / ctx.KEY.replace('_', '-')
    ctx.fixture_inputs = lambda: fixture_inputs(case)
    if case == 'suffix':
        ctx.coverage = suffix_coverage
    original_command, original_modules = ctx.command, ctx.modules

    def command(row):
        argv, env = original_command(row)
        if case == 'suffix':
            argv[-1] = '--packed-suffix'
        return argv, env

    def modules(root, pid, begin, end, errors, expected):
        row = original_modules(root, pid, begin, end, errors, expected,
                               identity=lambda name: hashlib.sha256(name.encode('ascii')).hexdigest())
        extras = row['other_prefix_formats']
        require(extras == ['spirv'] if case == 'smoke' else set(extras) <= {'spirv'},
                'the other ordered-exp probe or prefix variants must remain SPIR-V')
        return row

    ctx.command, ctx.modules = command, modules
    return ctx


if __name__ == '__main__':
    case, action = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and case in ('smoke', 'suffix')
            and action in ('prepare', 'run'), 'use pinned Python and prepare/run each bounded Arc case')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        ctx = experiment(case)
        prefixes = legacy.SMOKE_PREFIXES if case == 'smoke' else (SUFFIX_LINE,)
        if action == 'prepare':
            ctx.prepare(scope=('Isolated ordered-exp prefill image, exact FP32 and output bits with native kernel proof.'
                               if case == 'smoke' else 'Exact packed suffix, 14 transitions, 4 rejected extents and native kernel proof.'))
        else:
            ctx.execute(prefixes=prefixes)
