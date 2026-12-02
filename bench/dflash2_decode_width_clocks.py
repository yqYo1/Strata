"""Attribute request-wide DFlash2 verification cost by executed width."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_width_build as build
import dflash2_primary_decode_clocks as clocks


bank, basis, require = build.bank, build.basis, build.require
KEY = 'dflash2_decode_width_clocks_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
REFERENCE_ROOT = bank.B / build.CONTINUATION.replace('_', '-')
RUNTIME = ('configuration', 'environment_template', 'ordinary_control', 'model_assets', 'dflash2_assets',
           'validated_dflash2_args', 'python_contract', 'python_selected', 'boot', 'driver',
           'runtime_manifest', 'native_validation_probe', 'template', 'selected_arm')
WORKLOADS = clocks.primary.WORKLOADS


def jit_workload_reference():
    reference = bank.previous.historic(build.EVIDENCE, build.CONTINUATION)
    local = bank.previous.read(REFERENCE_ROOT / 'record.json')
    require(all(local[k] == reference[k] for k in RUNTIME if k not in ('environment_template', 'model_assets'))
            and all(bank.signature(local[k]) == reference[k + '_sha256']
                    for k in ('environment_template', 'model_assets'))
            and local['plans'][0] == reference['plans'][0]
            and local['processes'][0] == reference['processes'][0],
            'recover the exact closed 96K JIT workloads and runtime settings')
    runtime = {k: local[k] for k in RUNTIME}
    plan = reference['plans'][0]
    require(bank.signature(clocks.primary.curve.environment(runtime, plan)) == plan['environment_sha256']
            and clocks.primary.continuation.command(plan) == plan['command'],
            'the clean launch would change the original workload or settings')
    return reference, runtime


def baseline():
    reference, runtime = jit_workload_reference()
    native = bank.previous.read(build.ROOT / 'record.json')
    require(build.parent.observer.parent.overlay.reference.closed(native, 'built')
            and native['observer_parent_build_sha256'] == reference['native_build_sha256']
            and all(native[k] == reference[k] for k in ('driver', 'native_validation_probe')),
            'the attribution image must derive from the measured 96K JIT build')
    build.context().check(native)
    args = runtime['validated_dflash2_args']
    manifest = Path(args[args.index('--pack') + 1]) / 'native_experts.txt'
    expected = bank.P / clocks.EXPERT_LAYOUT
    require(manifest.read_bytes() == expected.read_bytes(), 'the model expert layout changed')
    requests = {sample['workload']: [sample['request_sha256'], sample['read_tokens']]
                for sample in reference['processes'][0]['evidence']['samples'] if 'workload' in sample}
    require(tuple(requests) == WORKLOADS, 'require both original thinking-on workloads')
    return dict(runtime, binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                native_build_sha256=bank.signature(bank.builder.compact(native)),
                workload_reference=dict(commit=build.EVIDENCE, requests=requests),
                expert_manifest_sha256=bank.sha(expected))


def routes(text, samples, arm):
    require('strata decode segment:' not in text and 'strata decode sample:' not in text,
            'request-wide clocks require graph sampling to stay disabled')
    checked = clocks.routes(text, samples, arm)
    if arm == 'clocks':
        require(all(row['decode_clocks'].get('verify_by_width') for row in checked.values()),
                'the measured verifier must emit width clocks for both long requests')
    return checked


def check_reference_workloads(evidence, root):
    requests = {sample['workload']: [sample['request_sha256'], sample['read_tokens']]
                for sample in evidence['samples'] if 'workload' in sample}
    saved = bank.previous.read(root / 'record.json')['workload_reference']
    require(saved['commit'] == build.EVIDENCE and requests == saved['requests'],
            'the 96K code or prose body differs from the original JIT request')
    return evidence


def decision(processes):
    result = clocks.decision(processes)
    observed = processes[1]['routes']
    for name, data in result['workloads'].items():
        if data['eligible']:
            measured = observed[name]['decode_clocks']
            bins = measured['verify_by_width']
            total = sum(row['verify_ms'] for row in bins.values())
            require(total > 0, 'attribution needs a positive verifier interval')
            data['verification_time_by_width'] = {
                width: dict(**row, mean_ms=row['verify_ms'] / row['windows'], share=row['verify_ms'] / total)
                for width, row in bins.items()}
            narrow = sum(row['verify_ms'] for width, row in bins.items() if width in ('1', '2'))
            data['width_1_2_verification_share'] = narrow / total
            data['remaining_70_gap_ms_per_window_without_width_1_2_verification'] = max(
                0., measured['wall_ms_per_window']['total'] - data['target_ms_per_window']
                - narrow / measured['windows'])
    return result


def experiment():
    ctx = clocks.experiment()
    ctx.ROOT, ctx.KEY, ctx.THIS = ROOT, KEY, THIS
    ctx.baseline, ctx.routes = baseline, routes
    ctx.evidence_reader.decide = decision
    ctx.protocol = dict(ctx.protocol,
        scope='Use the exact repaired JIT 96K code and prose workloads on the coherent width-clock image. '
              'Run clean, request clocks, clean in fresh processes. Keep graph event sampling disabled.',
        widths='Require verifier width counts, target rows and rounded verifier time to reconcile. '
               'Compute width shares only for matched work with both timing ratios within the inherited 1.10 bound.')
    previous_pins = ctx.pins
    previous_reader = ctx.evidence_reader.read_complete_suite

    def pins(revision):
        values = previous_pins(revision)
        for name in (THIS, build.THIS):
            path = bank.P / name
            require(path.read_bytes() == basis.validation.git('show', revision + ':' + name),
                    'commit the exact width clock input: ' + name)
            values[name] = bank.sha(path)
        return values

    def read_complete_suite(root, workload_id):
        return check_reference_workloads(previous_reader(root, workload_id), ROOT)

    ctx.pins = pins
    ctx.evidence_reader.read_complete_suite = read_complete_suite
    return ctx


if __name__ == '__main__':
    clocks.clock.main(experiment())
