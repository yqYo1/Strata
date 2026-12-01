"""Repeat the repaired two-pass model bracket with four Level Zero callbacks."""

import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_owned_kv_stage_module_model as bracket
import dflash2_prefill_module_only_fixture as fixture


bank, basis, require = bracket.bank, bracket.basis, bracket.require
KEY = 'dflash2_prefill_module_only_model_v2'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER, VARIED = bracket.ORDER, bracket.VARIED
FIXTURE = 'bf0c9e457f9aa6345ac00c0338d67b7b0b036f9e'
FAILED = 'a580085f0'
CLOCK_REFUSAL = '3cc66525dc17bbf9fcbbe004968362fb39e4771d'
CLOCK_REFUSAL_KEY = 'dflash2_prefill_module_only_model_v1'
LOCAL_REQUEST_CLOCKS = True
TRACE_LIMIT = 4 << 20
BUDGET = dict(bracket.model.BUDGET, file_cap=64 << 20, total_cap=128 << 20)
PLAN = dict(bracket.PLAN,
    capture='Only Level Zero module create, destroy, dynamic link and kernel create in the middle '
            'process. Require a complete trace of at most 4 MiB. The original full-API bracket '
            'stopped before the second request finished. Take two real clock pairs at each request gate. '
            'Apply the original 5 ms envelope per request across its own four pairs. The process lifetime '
            'still bounds the overall Level Zero trace. Keep all workloads, runtime settings and clocks fixed.',
    stop='Stop on the first input, route, ownership, fault, output-budget or clock failure. '
         'Keep the original all-API refusal and report the current observations separately.')
EXTRA_SOURCES = (fixture.THIS, 'tools/sycl/build_module_only_collector.py')
environment, request_route, decision = bracket.environment, bracket.request_route, bracket.decision


def collector_reference(row, legacy):
    pti = fixture.pti
    dossier = pti.committed_json(pti.RESULT, bank.P)
    historical = json.loads(pti.blob(bank.P, FIXTURE, str(pti.RESULT.relative_to(bank.P))))[fixture.KEY]
    proof = dossier[fixture.KEY]
    tool = fixture.collector.built(dossier)
    outcome, = proof['outcomes']
    require(proof == historical and legacy.closed(proof) and proof['build_sha256'] == row['native_build_sha256']
            and all(proof[k] == row[k] for k in ('native_source_commit', 'runtime_manifest', 'driver', 'boot',
                                                'native_validation_probe'))
            and outcome['coverage'] == {'cases': 16} and not outcome['fresh_faults']
            and outcome['passed'] and outcome['ownership_closed'] and proof['tools'] == tool['artifacts']
            and proof['metadata_build_sha256'] == bank.signature(tool)
            and set(outcome['trace']['selected_apis']) == {'zeModuleCreate', 'zeKernelCreate'},
            'require the same-build filtered collector fixture and provider proof')
    return dict(tools=tool['artifacts'], revision=FIXTURE, sha256=bank.signature(proof),
                metadata_build_sha256=proof['metadata_build_sha256'])


def baseline(legacy):
    row = bracket.baseline(legacy, collector_reference)
    previous = bank.previous.historic(FAILED, bracket.KEY)
    require(previous == basis.validation.committed(bank.RESULT, (bracket.KEY,))
            and previous['stage'] == 'failed' and not previous['active'] and not previous['passed']
            and previous['processes'][1]['budget_stop']['physical_executors_gone']
            and all(previous[k] == row[k] for k in ('binary', 'native_build_sha256', 'request_hashes',
                                                   'frozen_work', 'frozen_warmup')),
            'preserve the original all-API stop, exact work and independently verified owner closure')
    clock = bank.previous.historic(CLOCK_REFUSAL, CLOCK_REFUSAL_KEY)
    require(clock == basis.validation.committed(bank.RESULT, (CLOCK_REFUSAL_KEY,))
            and clock['stage'] == 'failed' and clock['ownership_closed'] and not clock['active']
            and all(clock[k] == row[k] for k in ('binary', 'native_build_sha256', 'frozen_work', 'frozen_warmup',
                                                'collector_proof', 'request_hashes')),
            'preserve the original filtered capture plan and failed clock conversion')
    refusal = clock['processes'][0]['clock_refusal']
    require(refusal['request_intervals_inside_gate_pairs']
            and max(refusal['request_gate_spans_ns']) < refusal['original_limit_ns'] < refusal['process_span_ns'],
            'require evidence that the original uncertainty bound fits the request intervals')
    return dict(row, failed_all_api_proof=dict(revision=FAILED, sha256=bank.signature(previous)),
                clock_refusal_proof=dict(revision=CLOCK_REFUSAL, sha256=bank.signature(clock)))


def observation(root, pid, samples, clocks):
    path, = (root / 'trace').glob('*.json')
    require(0 < path.stat().st_size <= TRACE_LIMIT, 'module-only trace exceeds the committed limit')
    events = bracket.model.probe.reader.load_json(path)['traceEvents']
    allowed = {'ze' + name for name in fixture.collector.APIS}
    names = {event['name'] for event in events if event.get('cat') == 'cpu_op'}
    require({'zeModuleCreate', 'zeKernelCreate'} <= names <= allowed,
            'actual host trace is missing module evidence or contains unrelated calls')
    result = bracket.model.observation(root, pid, samples, clocks, detail=bracket.describe, runs=bracket.RUNS,
                                       local_request_clocks=LOCAL_REQUEST_CLOCKS)
    return dict(result, selected_apis=sorted(names))


if __name__ == '__main__':
    bracket.speed.control.clock.main(bracket.experiment(sys.modules[__name__]))
