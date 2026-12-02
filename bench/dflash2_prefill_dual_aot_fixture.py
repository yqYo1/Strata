"""Check each ordered-exp image from the same Arc prefill build."""

import fcntl
import hashlib
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_build as build
import dflash2_prefill_two_pass_aot_fixture as previous


bank, builder, require = build.bank, build.builder, build.require
legacy, probe, reference = previous.legacy, previous.probe, previous.reference
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
TRACE_READER = 'tools/sycl/kernel_trace.py'
SELECTOR = 'STRATA_SYCL_PREFILL_QSA_AOT'


def key(image, case):
    return f'dflash2_prefill_dual_aot_{image}_{case}_v1'


def fixture_inputs(image, case):
    native = bank.previous.read(build.ROOT / 'record.json')
    require(build.legacy.retained.closed(native, 'built'), 'build both prefix images first')
    build.context().check(native)
    base = previous.collector.baseline(metadata=True)
    attribution = native['projection']['attribution']
    measured = probe.validation.committed(bank.RESULT, (attribution['key'],))
    require(bank.signature(measured) == attribution['sha256']
            and base['build_sha256'] == native['base_build_sha256']
            and base['driver'] == native['driver'] == measured['driver']
            and base['tools'] == measured['collector_proof']['tools']
            and all(base[k] == measured[k] for k in ('boot', 'runtime_manifest', 'native_validation_probe')),
            'require the measured reference, runtime and module collector')
    expected = reference.EXPECTED if case == 'smoke' else reference.EXPECTED_SUFFIX
    fields = dict(base, fixture=native['binaries'][legacy.TARGET], selected_image=image, fixture_case=case,
                  reference_build_sha256=native['base_build_sha256'], build_sha256=bank.signature(builder.compact(native)),
                  native_source_commit=native['native_source_commit'], expected_prefix_kernels=list(expected))
    if case == 'suffix':
        smoke = probe.validation.committed(probe.pti.RESULT, (key(image, 'smoke'),))
        outcome, = smoke['outcomes']
        require(build.legacy.retained.closed(smoke, 'closed')
                and all(fields[k] == smoke[k] for k in ('fixture', 'build_sha256', 'selected_image', 'tools', 'boot', 'driver'))
                and outcome['coverage']['exact_FP32_state'] and not outcome['fresh_faults'],
                'pass the exact-state check on this image before checking the retained-page path')
        fields['smoke_evidence_sha256'] = bank.signature(smoke)
    return fields


def experiment(image, case):
    ctx = reference.experiment(case)
    ctx.KEY, ctx.THIS = key(image, case), THIS
    ctx.ROOT = bank.B / ctx.KEY.replace('_', '-')
    ctx.fixture_inputs = lambda: fixture_inputs(image, case)
    command = ctx.command
    census = bank.basis.core.source.device.load_module('dual_prefix_kernel_trace', bank.P / TRACE_READER)

    def launch(row):
        argv, env = command(row)
        require(SELECTOR not in env, 'unexpected inherited prefill image selection')
        env[SELECTOR] = str(int(image == 'aot'))
        return argv, env

    def modules(root, pid, begin, end, errors, expected):
        launched = census.launch_census(errors)['per_kernel'].values()
        prefix = {entry['name']: entry['launches'] for entry in launched if entry['name']
                  and 'prefix_batch_impl' in entry['name']}
        aot = {name for name in prefix if 'prefill_aot_image' in name}
        jit = {name for name in prefix if hashlib.sha256(name.encode('ascii')).hexdigest() in expected}
        selected, other = (aot, jit) if image == 'aot' else (jit, aot)
        require(len(selected) == len(expected) and not other, 'the actual full-prefix or suffix launches use another image')
        result = legacy.modules(root, pid, begin, end, errors, sorted(prefix))
        formats = result['formats']
        require(all(origin == ['native' if name in aot else 'spirv'] for name, origin in formats.items()),
                'the chosen packed-prefix kernels or independent probes use another module format')
        return dict(result, formats={name: formats[name] for name in sorted(selected)}, selected_image=image,
                    selected_launches={name: prefix[name] for name in sorted(selected)},
                    independent_prefix_kernels=len(set(prefix) - selected))

    ctx.command, ctx.modules = launch, modules
    return ctx


if __name__ == '__main__':
    image, case, action = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and image in ('jit', 'aot')
            and case in ('smoke', 'suffix') and action in ('prepare', 'run'), 'select one paired Arc fixture stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        ctx = experiment(image, case)
        if action == 'prepare':
            ctx.prepare(scope=f'Bounded {case} on {image} in the dual-image prefill fixture. '
                              'Join successful UR launches with Level Zero module identities.')
        else:
            prefixes = legacy.SMOKE_PREFIXES if case == 'smoke' else (reference.SUFFIX_LINE,)
            ctx.execute(prefixes=prefixes, module_format='native' if image == 'aot' else 'spirv')
