"""Locate the expensive primary DFlash2 module using Level Zero descriptors."""

from pathlib import Path
import sys

import dflash2_prefill_module_model as model
import module_metadata

bank, require = model.bank, model.require
PREVIOUS = 'dflash2_prefill_module_identity_model_v1'
KEY = 'dflash2_prefill_module_identity_model_v2'
ROOT = bank.B / KEY.replace('_', '-')
THIS = str(Path(__file__).resolve().relative_to(bank.P))
REFERENCE = '8d477a43e'
ORDER = ('host-trace',)
PLAN = dict(model.PLAN, order=list(ORDER),
    purpose='Identify the format and associated kernel entry names of the most expensive module '
            'inside the first long request. Repeat the original workload on the exact same ELF.',
    capture='One owned host-only timeline with the bounded descriptor callbacks, qualified on '
            'the original small Arc fixture. Join every module interval to the host timeline.',
    acceptance='Verify matched work and ownership. Compare both request clocks to the two closed '
               'historical controls on the same route. Keep the 10% warmed screen and descriptive '
               'first-use ratios. This diagnostic does not select or qualify an optimization.')


def reference():
    row = bank.previous.historic(REFERENCE, model.KEY)
    require(row == model.basis.validation.committed(bank.RESULT, (model.KEY,))
            and model.wait.retained.closed(row, 'closed') and row['decision'] == model.decision(row['processes'])
            and row['decision']['warm_observer_gate'], 'require the original closed matching bracket')
    return row


def baseline():
    row = model.baseline()
    before = reference()
    refused = model.basis.validation.committed(bank.RESULT, (PREVIOUS,))
    require(refused['stage'] == 'failed' and refused['ownership_closed'] and not refused['processes']
            and refused['host_refusal'] == dict(missing_input=THIS, preflight_launched=False, native_launched=False),
            'preserve the prior refusal and confirm it never launched a process')
    require(all(row[k] == before[k] for k in ('binary', 'native_source_commit', 'native_build_sha256',
                                              'runtime_manifest', 'request_hashes', 'frozen_prefill_work')),
            'historical control source, runtime or workload differs')
    p = model.probe
    dossier = p.pti.committed_json(p.pti.RESULT, bank.P)
    fixture = dossier[p.METADATA_KEY]
    tools, build_sha = p.metadata_assets(dossier, row['collector_proof']['tools'])
    test, = fixture['outcomes']
    require(model.wait.retained.closed(fixture, 'closed') and test['coverage'] == {'cases': 16}
            and test['passed'] and not test['fresh_faults']
            and test['trace']['metadata']['matched_kernel_families'] == ['df2_q4_tile', 'df2_tap_rows']
            and fixture['tools'] == tools and fixture['metadata_build_sha256'] == build_sha
            and fixture['build_sha256'] == row['native_build_sha256']
            and all(fixture[k] == row[k] for k in ('native_source_commit', 'runtime_manifest', 'driver', 'boot')),
            'require the closed matching descriptor fixture')
    return dict(row, collector_proof=dict(sha256=bank.signature(fixture), source_commit=fixture['source_commit'],
                build_sha256=build_sha, tools=tools),
                bracket_proof=dict(revision=REFERENCE, sha256=bank.signature(before)),
                previous_host_refusal_sha256=bank.signature(refused))


def describe(text, pid, begin, end, spans, bounds, *, require_first=True, report_qsa_prefix=False):
    modules = module_metadata.read(text, pid, begin, end)
    module_metadata.match(modules, spans['zeModuleCreate'])
    stats = module_metadata.summarize(modules)
    require(stats['kernels'] == len(spans['zeKernelCreate']), 'descriptor kernel count differs')
    requests = []
    for lower, upper, uncertainty in bounds:
        inside = [m for m in modules if lower + uncertainty <= m['start'] <= m['stop'] <= upper - uncertainty]
        largest = []
        for module in sorted(inside, key=lambda v: v['stop'] - v['start'], reverse=True)[:4]:
            names = {kernel['name']: kernel['truncated'] for kernel in module['kernels']}
            largest.append(dict(duration_ns=module['stop'] - module['start'],
                start_from_request_ns=module['start'] - lower, format=module['format'], input_bytes=module['size'],
                kernel_names=[dict(name=name, truncated=names[name]) for name in list(names)[:8]],
                distinct_kernel_names=len(names)))
        requests.append(dict(summary=module_metadata.summarize(inside), largest_modules=largest))
    require(not require_first or requests[0]['largest_modules'], 'missing module creation in the first long request')
    result = dict(total=stats, requests=requests)
    if report_qsa_prefix:
        qsa = [(m['start'], m['stop']) for m in modules
               if any('prefix_batch_impl' in kernel['name'] for kernel in m['kernels'])]
        result['qsa_prefix'] = model.module_timeline.partition({'qsa_prefix': qsa}, begin, end, bounds)
    return result


def observation(root, pid, samples, clocks):
    return model.observation(root, pid, samples, clocks, detail=describe)


def decision(processes):
    observed, = processes
    require(observed['arm'] == ORDER[0] and not observed['clean_speed'] and observed['passed']
            and observed['ownership_closed'] and not observed['fresh_faults'],
            'require one closed model descriptor capture')
    before = reference()
    result = model.decision([before['processes'][0], observed, before['processes'][2]])
    return dict(result, historical_controls=True,
                descriptor_attribution_eligible=result['warm_observer_gate'],
                fresh_matched_speedup_qualified=False)


if __name__ == '__main__':
    model.clock.main(model.experiment(variant=sys.modules[__name__]))
