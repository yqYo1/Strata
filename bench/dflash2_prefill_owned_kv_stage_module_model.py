"""Measure Level Zero module creation on the repaired two-pass prefill route."""

import json
import os
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_module_identity as descriptors
import dflash2_prefill_owned_kv_stage_module_probe as probe
import dflash2_prefill_owned_kv_stage_speed as speed


bank, basis, require = speed.bank, speed.basis, speed.require
model = descriptors.model
KEY = 'dflash2_prefill_owned_kv_stage_module_model_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = model.ORDER
VARIED = ()
RUNS = model.RUNS
TIMING = '3bf06bd3b81a0183ed2c72c5a928454b835d5eb3'
FIXTURE = 'd4e94f3ef6843d1c6e1cac395f4194660c8d4dcb'
PLAN = dict(model.PLAN, read=speed.sweep.READ, requests_per_process=RUNS,
    purpose='Measure first-use Level Zero module intervals on the repaired 253919-token route.',
    work='Use the exact first two borrowed-input workloads and all four standard warmups in '
         'each fresh process. Keep residual, KV, expert, and DFlash2 work fixed.',
    acceptance='Require the same native build, host trace and module identities, request and '
               'warmup work, and closure without a fresh Xe fault. Screen both PP and client TTFT '
               'at each position within [0.90, 1.10] of each clean arm. Record clean spread.',
    limits='The pre-first-long region includes startup and the standard warmups. A module API '
           'interval can overlap device or host work. The comparison estimates an upper bound '
           'on exposed module time before first output and makes no speedup or adoption claim.')


def comparable_route(route):
    return dict(route, passes=[{k: v for k, v in part.items() if k != 'available_bytes'}
                               for part in route['passes']])


def collector_reference(row, legacy):
    fixture = basis.validation.committed(probe.pti.RESULT, (probe.KEY,))
    historical_fixture = probe.pti.blob(bank.P, FIXTURE, str(probe.pti.RESULT.relative_to(bank.P)))
    require(fixture == json.loads(historical_fixture)[probe.KEY]
            and legacy.closed(fixture) and fixture['build_sha256'] == row['native_build_sha256']
            and all(fixture[k] == row[k] for k in ('native_source_commit', 'runtime_manifest',
                                                  'driver', 'boot', 'native_validation_probe')),
            'require the exact closed repaired collector fixture')
    observed, = fixture['outcomes']
    require(observed['coverage'] == {'cases': 16} and observed['passed']
            and observed['ownership_closed'] and not observed['fresh_faults']
            and observed['trace']['metadata']['matched_kernel_families'] == ['df2_q4_tile', 'df2_tap_rows'],
            'descriptor coverage is incomplete')
    dossier = probe.pti.committed_json(probe.pti.RESULT, bank.P)
    original_tools = probe.pti.verify_tools(dossier)['artifacts']
    collector = probe.historical_collector({'tools': original_tools})
    require(all(collector[k] == fixture[k] for k in ('tools', 'metadata_build_sha256')),
            'collector artifacts differ from the repaired fixture')
    return dict(collector, revision=FIXTURE, sha256=bank.signature(fixture))


def baseline(legacy, read_collector=collector_reference):
    row = speed.baseline(legacy)
    collector = read_collector(row, legacy)
    timing = bank.previous.historic(TIMING, speed.KEY)
    require(timing == basis.validation.committed(bank.RESULT, (speed.KEY,))
            and legacy.closed(timing) and timing['decision']['prefill_screen_passed']
            and all(timing[k] == row[k] for k in ('binary', 'native_build_sha256', 'runtime_manifest', 'request_hashes')),
            'require the original closed ordinary-warmup timing')
    left, right = [p for p in timing['processes'] if p['arm'] == 'borrow']
    work = [comparable_route(route) for route in left['routes'][:RUNS]]
    require(len(work) == RUNS and work == [comparable_route(route) for route in right['routes'][:RUNS]]
            and left['warmup_history'] == right['warmup_history'] == timing['decision']['warmup_history'],
            'borrowed route or regular warmup reference differs')
    return dict(row, request_hashes={str(legacy.READ): list(legacy.WIRES[:RUNS])},
                frozen_work=work, frozen_warmup=left['warmup_history'],
                collector_proof=collector,
                timing_proof=dict(revision=TIMING, sha256=bank.signature(timing)))


def environment(legacy, row, plan):
    return speed.environment(legacy, row, dict(plan, arm='borrow'))


def request_route(legacy, text, plan):
    return speed.request_route(legacy, text, dict(plan, arm='borrow'))


def describe(text, pid, begin, end, spans, bounds):
    return descriptors.describe(text, pid, begin, end, spans, bounds,
                                require_first=False, report_qsa_prefix=True)


def observation(root, pid, samples, clocks):
    return model.observation(root, pid, samples, clocks, detail=describe, runs=RUNS)


def decision(processes):
    result = model.decision(processes)
    timeline = processes[1]['module_timeline']
    first = timeline['intervals']['request_0']['zeModuleCreate']['interval_union_ns']
    qsa = timeline['metadata']['qsa_prefix']['request_0']['qsa_prefix']['interval_union_ns']
    clean = [p['samples'][0] for p in (processes[0], processes[2])]
    gap = [max(0, sample['prompt_ms'] - PLAN['read']) for sample in clean]
    first_gate = all(.90 <= v <= 1.10 for pair in result['observed_over_clean'][0].values() for v in pair)
    return dict(result, first_overhead_qualified=result['warm_observer_gate'] and first_gate,
                clean_first_pp_spread_ms=abs(clean[0]['prompt_ms'] - clean[1]['prompt_ms']),
                clean_first_ttft_spread_s=abs(clean[0]['ttft_s'] - clean[1]['ttft_s']),
                clean_first_gap_ms=gap, first_module_union_ms=first / 1e6, first_qsa_union_ms=qsa / 1e6,
                all_clean_gaps_within_qsa_upper_bound=(
                    result['warm_observer_gate'] and first_gate and qsa > 0 and qsa / 1e6 >= max(gap)))


def experiment(variant=None):
    variant = variant or sys.modules[__name__]
    ctx = speed.experiment(variant)
    ctx.budgets = getattr(variant, 'BUDGET', model.BUDGET)
    ctx.native_profile = model.native_profile
    local_request_clocks = getattr(variant, 'LOCAL_REQUEST_CLOCKS', False)
    ctx.pins = speed.sweep.sweep.adapters.pin_reader(ctx.pins, (
        probe.THIS, probe.original.THIS, model.THIS, descriptors.THIS,
        'bench/dflash2_qsa_prefix_aot_fixture.py', 'tools/sycl/build_module_metadata_collector.py',
        'tools/sycl/current_pti_admission.py', 'tools/sycl/module_timeline.py',
        'tools/sycl/module_metadata.py', 'tools/sycl/request_profile_reader.py',
        'tools/sycl/qsa16_stream_bench.py', 'tools/sycl/profile_split.py', THIS,
        *getattr(variant, 'EXTRA_SOURCES', ())))
    original_command, original_save = ctx.command, ctx.save
    clocks = []

    def command(plan):
        argv = original_command(plan)
        argv[argv.index('--runs') + 1] = str(RUNS)
        return argv

    def save(row):
        if row['stage'] == 'prepared':
            for plan in row['plans']:
                if ctx.native_profile(row, plan):
                    (Path(plan['root']) / 'trace').mkdir(mode=0o700)
        original_save(row)

    def observe_gate(outcome, row, plan, request, stage, _raw):
        pid = outcome['native_identity']['pid']
        require(os.readlink(f'/proc/{pid}/ns/time') == os.readlink('/proc/self/ns/time'),
                'native and controller time namespaces differ')
        clocks.extend(model.profile.clock_pair() for _ in range(2 if local_request_clocks else 1))
        outcome['module_clock_samples'] = clocks.copy()
        if stage == 'begin' and request == 0:
            require(outcome['warmup_history'] == row['frozen_warmup'],
                    'actual four warmups differ from the closed speed comparison')

    def observe_lifetime(outcome, stage, _raw):
        if stage == 'begin':
            clocks.clear()
        clocks.append(model.profile.clock_pair())
        outcome['module_clock_samples'] = clocks.copy()

    def after_execution(outcome, row, plan):
        require(outcome['request_bodies_checked_before_submit'] == RUNS
                and outcome['request_routes_checked_before_continue'] == RUNS
                and [comparable_route(route) for route in outcome['routes']] == row['frozen_work']
                and outcome['clean_speed'] == (plan['arm'] != 'host-trace'),
                'actual two-pass work or observation arm changed')
        root = Path(plan['root'])
        result, = (root / 'bench').glob('*/results.json')
        samples = bank.previous.read(result)['results']['prefill_only']['requests']
        require(len(samples) == RUNS, 'missing benchmark request')
        outcome.update(arm=plan['arm'], module_clock_samples=clocks.copy())
        if plan['arm'] == 'host-trace':
            outcome['module_timeline'] = variant.observation(root, outcome['native_identity']['pid'], samples, clocks)
        else:
            outcome['client_clock_windows'] = model.client_windows(
                samples, clocks, local_request_clocks=local_request_clocks)

    ctx.command, ctx.save = command, save
    ctx.observe_gate, ctx.observe_lifetime, ctx.after_execution = observe_gate, observe_lifetime, after_execution
    ctx.check_native_environment = model.native_environment
    require(shutil.disk_usage(ctx.ROOT.parent).free >= len(ctx.ORDER) * ctx.budgets['total_cap'],
            'insufficient free space for the bounded host trace bracket')
    return ctx


if __name__ == '__main__':
    speed.control.clock.main(experiment())
