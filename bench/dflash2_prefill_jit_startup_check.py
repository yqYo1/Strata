"""Validate QSA preparation and packed-suffix output on the startup build."""

import fcntl
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_fixture as measured
import dflash2_prefill_jit_startup_build as build


bank, probe, require = build.bank, measured.probe, build.require
KEY = 'dflash2_prefill_jit_startup_fixture_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()


def experiment():
    prior = json.loads(build.validation.git('show', build.EVIDENCE + ':' + build.CPU_RESULT))[measured.prime_key(1)]
    original, = prior['outcomes']
    ctx, observe_suffix = measured.prime_experiment(1)
    ctx.KEY, ctx.ROOT, ctx.THIS = KEY, ROOT, THIS
    observe_modules = ctx.modules

    def inputs():
        row = bank.previous.read(build.ROOT / 'record.json')
        require(build.retained.closed(row, 'built') and row.get('host', {}).get('passed') is True,
                'pass the same-build buffered-read and failure checks first')
        build.check(row)
        base = probe.basis()
        dossier = probe.pti.committed_json(probe.pti.RESULT, bank.P)
        tools = measured.closed_filtered_collector(dossier)
        runtime = row['foundation']['runtime_manifest']
        live = base['runtime_manifest']
        require(build.retained.closed(prior, 'closed') and original['passed'] and not original['fresh_faults']
                and original['trace']['preparation_reused'] and tools['artifacts'] == prior['tools']
                and bank.signature(tools) == prior['metadata_build_sha256']
                and all(base[field] == prior[field] for field in
                        ('boot', 'driver', 'level_zero_driver', 'runtime_manifest', 'native_validation_probe'))
                and row['driver'] == base['driver'] and runtime['files'] == live['files']
                and bank.sha(runtime['path']) == runtime['sha256'] == live['sha256'] == bank.sha(live['path']),
                'preserve the qualified Arc runtime and traced module inputs')
        return dict(base, fixture=row['binaries'][build.QSA_FIXTURE], fixture_case='suffix',
                    native_source_commit=row['native_source_commit'], build_sha256=bank.signature(build.builder.compact(row)),
                    host_evidence_sha256=bank.signature(row['host']), tools=tools['artifacts'],
                    metadata_build_sha256=bank.signature(tools), prior_sha256=bank.signature(prior),
                    expected_prefix_kernels=list(measured.PRIME_TAGS))

    def modules(*args):
        outcome = observe_modules(*args)
        require(outcome['preparation_reused'] and outcome['launches'] == original['trace']['launches'],
                'the startup build must reuse both prepared modules for the same suffix work')
        return outcome

    ctx.fixture_inputs, ctx.modules = inputs, modules
    return ctx, observe_suffix


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'run'),
            'select one bounded startup check stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build.builder.guards.no_model_owners([])
        ctx, phase = experiment()
        if action == 'prepare':
            ctx.prepare(scope='Verify the startup build’s JIT bundle, exact suffix output and rejected extents on Arc. '
                              'Model launch overlap and performance require separate evidence.')
        else:
            ctx.execute(prefixes=(), module_format='spirv', before_cases=phase)
