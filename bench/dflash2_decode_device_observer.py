"""Measure device-only collector overhead on a matched long DFlash2 decode."""

import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_continuation as reference
import profile_compat_device as fixture
import profile_compat_exec as active
import profile_split as profile
from profile_cache_map_decode import client_decode_window


bank, basis, require = reference.bank, reference.basis, reference.require
primary = reference.primary
KEY = 'dflash2_decode_device_observer_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
WORKLOAD = 'regular-code'
ORDER = ('clean-before', 'device-only', 'clean-after')
LIMIT = 1.10
WORK = (*primary.continuation.WORK_FIELDS, 'phase', 'request_sha256', 'output_sha256', 'reasoning_sha256')
BUDGET = dict(wall=1600, cpu=7200, rss_cap=104 << 30, text_cap=32 << 20,
              file_cap=768 << 20, total_cap=896 << 20)
PLAN = dict(order=list(ORDER), input_case=primary.continuation.INPUT_CASE,
            workload=WORKLOAD, read=96204, thinking=True,
            scope='One thinking-enabled 96K code request after four standard warmups per independent process. '
                  'Use the retained dual-image executable with the original JIT and stock expert routing.',
            capture='Only the middle process loads the pinned device-only Level Zero collector from exec. '
                    'No host, call or kernel-activity log and no collection toggle. Keep the finite trace for reduction.',
            acceptance='Require same requests, outputs, reasoning, draft decisions, measured native routing and work. '
                       'Require both observed/clean decode time ratios within a factor of 1.10 '
                       'before using the guarded interior client window for attribution.',
            limits='Prefill and TTFT ratios are descriptive. The fixture only qualifies the collector mode. '
                   'This bracket does not show full model GPU coverage, physical traffic, saturation or a speedup.',
            stop='Preserve the first input, route, fault, trace loss, budget or ownership failure. No retry within this plan.')


def baseline():
    row = reference.closed_jit_baseline()
    proof = basis.validation.committed(bank.RESULT, (fixture.KEY,))
    actual = bank.previous.read(fixture.ROOT / 'record.json')
    trace = proof['outcome']['trace']
    require(active.compact(actual) == proof and proof['stage'] == 'closed' and proof['passed']
            and proof['complete'] and proof['ownership_closed'] and not proof['active']
            and proof['outcome']['fresh_faults'] == [] and trace['collection_active_from_exec']
            and (trace['kernels'], trace['copies'], trace['host_calls']) == (8, 5, 0)
            and all(proof[k] == row[k] for k in ('boot', 'driver', 'native_validation_probe')),
            'require the closed device-only control on the current runtime')
    assets = profile.collector_assets(basis.validation.committed(bank.RESULT))
    require(proof['assets'] == assets and row['request_identities'][WORKLOAD][1] == PLAN['read'],
            'collector or original 96K input differs')
    return dict(row, request_identities={WORKLOAD: row['request_identities'][WORKLOAD]},
                device_observer_control=dict(source=proof['source']['revision'], pti_revision=proof['pti_revision'],
                    fixture_binary=proof['binary']['sha256'], trace_sha256=trace['sha256'], assets=assets))


def native_profile(row, plan):
    if plan['arm'] != 'device-only':
        return None
    return dict(mode='whole_request', session=None, **row['device_observer_control']['assets'],
                environment=dict(UNITRACE_SystemTime='1', UNITRACE_FollowChildProcess='1',
                                 UNITRACE_TraceOutputDir=str(Path(plan['root']) / 'trace')))


def compare_work(route):
    return {k: v for k, v in route.items() if k != 'gpu_headroom_bytes'}


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(p['passed'] and p['complete']
            and p['ownership_closed'] and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER),
            'three independent, normally closed bracket cases required')
    work = [[tuple(s[k] for k in WORK) for s in p['evidence']['samples']] for p in processes]
    routes = [compare_work(p['routes'][WORKLOAD]) for p in processes]
    matched = work[0] == work[1] == work[2] and routes[0] == routes[1] == routes[2]
    samples = [next(s for s in p['evidence']['samples'] if s.get('workload') == WORKLOAD) for p in processes]
    ratios = {}
    for key in ('decode_ms', 'prompt_ms', 'ttft_s'):
        values = [s[key] for s in samples]
        require(all(math.isfinite(v) and v > 0 for v in values), 'positive finite benchmark clocks required')
        ratios[key] = [values[1] / values[0], values[1] / values[2]]
    traced = processes[1]
    require('device_trace' in traced and all('device_trace' not in processes[i] for i in (0, 2)),
            'collector mode must correspond to the bracket arm')
    window = client_decode_window(samples[1]['client_interval'], traced['profile_clocks'])
    eligible = matched and all(1 / LIMIT <= value <= LIMIT for value in ratios['decode_ms'])
    return dict(work_matched=matched, observed_over_clean=ratios, device_window=window,
                observer_overhead_passed=eligible, trace_reduction_eligible=eligible,
                phase_attribution_qualified=False, adopted=False)


def experiment():
    ctx = reference.jit_experiment()
    original_command, original_save = ctx.command, ctx.save
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.protocol, ctx.budgets, ctx.native_profile = baseline, PLAN, BUDGET, native_profile
    ctx.command = lambda plan: [*original_command(plan), '--long-generation-workload', WORKLOAD]

    def save(row):
        if row['stage'] == 'prepared':
            for plan in row['plans']:
                if native_profile(row, plan):
                    (Path(plan['root']) / 'trace').mkdir(mode=0o700)
        original_save(row)

    def routes(text, samples, _arm):
        frozen = bank.previous.read(ROOT / 'record.json')
        return reference.jit_routes(text, samples, (WORKLOAD,), frozen['expert_ranking'])

    def read(root, workload_id):
        evidence = primary.continuation.read_complete_suite(root, workload_id, workloads=(WORKLOAD,))
        frozen = bank.previous.read(ROOT / 'record.json')['request_identities']
        require(reference.request_identities(evidence['samples']) == frozen, 'exact 96K request changed')
        return evidence

    ctx.routes, ctx.save = routes, save
    ctx.pins = reference.previous.context.pin_reader(ctx.pins, (THIS, reference.THIS,
                   'tools/sycl/profile_compat_device.py', 'tools/sycl/profile_compat_exec.py',
                   'tools/sycl/profile_cache_map_decode.py', 'tools/sycl/profile_split.py'))
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read, decision
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
