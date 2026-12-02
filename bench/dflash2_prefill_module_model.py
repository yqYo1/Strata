"""Bracket host-only Level Zero module attribution at 118,785 fresh tokens."""

import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import dflash2_prefill_module_probe as probe
import dflash2_primary_prefill_cpu_wait as wait
import module_timeline
import profile_split as profile
from qsa16_stream_bench import profile_window

bank, basis, require = wait.bank, wait.basis, wait.require
clock = wait.speed.clock
READ, RUNS = wait.READ, 2
ORDER = ('clean-before', 'host-trace', 'clean-after')
KEY = 'dflash2_prefill_module_model_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = str(Path(__file__).resolve().relative_to(bank.P))
FIXTURE = '0ca587a62'
BUDGET = dict(wall=1600, cpu=7200, rss_cap=104 << 30, text_cap=24 << 20,
              file_cap=768 << 20, total_cap=896 << 20)
PLAN = dict(order=list(ORDER), read=READ, requests_per_process=RUNS,
    purpose='Locate module creation inside the first and subsequent long request-to-first-output '
            'windows on the retained primary mode16 path. Keep startup and edge calls separate.',
    capture='One active-from-exec Level Zero host-only Chrome timeline. The prior combined '
            'two-request trace was 790346612 bytes including 683582 GPU events. '
            'No GPU event recording or metric collection in this run.',
    acceptance='Verify exact workload, native route, validation, owner and providers. Compare '
               'the observed prompt and client TTFT at each request position against both clean controls. '
               'Require warmed ratios in [0.90,1.10] for attribution; keep first-use ratios descriptive.',
    stop='Preserve the first work, ownership, fault, clock, trace-loss or output-budget failure. '
         'A complete diagnostic or a module API interval does not qualify a speedup.')


def baseline():
    row = wait.baseline()
    fixture = basis.validation.committed(probe.pti.RESULT, (probe.HOST_KEY,))
    path = probe.pti.RESULT.relative_to(bank.P)
    original = json.loads(basis.validation.git('show', f'{FIXTURE}:{path}'))[probe.HOST_KEY]
    proof, = fixture['outcomes']
    require(fixture == original and wait.retained.closed(fixture, 'closed')
            and proof['coverage'] == {'cases': 16} and proof['passed'] and not proof['fresh_faults']
            and proof['trace']['host_calls'] > 0 and proof['trace']['module_apis']['zeModuleCreate']['calls'] > 0
            and fixture['build_sha256'] == row['native_build_sha256']
            and all(fixture[k] == row[k] for k in ('native_source_commit', 'runtime_manifest', 'driver', 'boot')),
            'require the original same-build host-only fixture')
    tools = probe.pti.verify_tools(probe.pti.committed_json(probe.pti.RESULT, bank.P))['artifacts']
    require(fixture['tools'] == tools, 'the host-only fixture collector differs')
    return dict(row, request_hashes={str(READ): row['request_hashes'][str(READ)][:RUNS]},
                frozen_prefill_work=row['frozen_prefill_work'][:RUNS],
                collector_proof=dict(revision=FIXTURE, sha256=bank.signature(fixture), tools=tools))


def command(plan):
    argv = wait.command(plan)
    argv[argv.index('--runs') + 1] = str(RUNS)
    return argv


def native_profile(row, plan):
    if plan['arm'] != 'host-trace':
        return None
    tools = row['collector_proof']['tools']
    return dict(mode='module_timeline', launcher=tools['unitrace'], collector=tools['libunitrace_tool.so'],
                session=None, environment=dict(UNITRACE_SystemTime='1', UNITRACE_FollowChildProcess='1',
                                               UNITRACE_TraceOutputDir=str(Path(plan['root']) / 'trace')))


def native_environment(observed, expected, profiling):
    if profiling:
        validation = expected['LD_PRELOAD']
        expected = dict(expected, **profiling['environment'])
        expected.update(LD_PRELOAD=profiling['collector']['path'] + ':' + validation,
                        STRATA_UNITRACE_TARGET_PRELOAD=validation, UNITRACE_LD_PRELOAD_OLD=validation,
                        ZE_ENABLE_TRACING_LAYER='1', INTEL_LIBITTNOTIFY64='libunitrace_tool.so',
                        UNITRACE_VERSION=profile.UNITRACE_VERSION, UNITRACE_ChromeCallLogging='1',
                        UNITRACE_ChromeEventBufferSize='128')
    profile.same_environment({k.decode(): v.decode() for k, v in observed.items()}, expected)


def client_windows(samples, clocks, *, local_request_clocks=False):
    per_request = 4 if local_request_clocks else 2
    require(len(clocks) == 2 + per_request * len(samples), 'complete request clock brackets required')
    if not local_request_clocks:
        return [profile_window(sample['client_interval'], clocks) for sample in samples]
    require(all(a['monotonic_ns'] < b['monotonic_ns'] and a['raw_after_ns'] < b['raw_before_ns']
                for a, b in zip(clocks, clocks[1:])), 'request clock brackets are out of order')
    return [profile_window(sample['client_interval'], clocks[1 + per_request*i:1 + per_request*(i+1)])
            for i, sample in enumerate(samples)]


def observation(root, pid, samples, clocks, *, detail=None, runs=RUNS, local_request_clocks=False):
    trace, = (root / 'trace').glob('*.json')
    require(0 < trace.stat().st_size <= BUDGET['file_cap'] and len(samples) == runs,
            'complete bounded host trace and request set required')
    windows = client_windows(samples, clocks, local_request_clocks=local_request_clocks)
    errors = (root / 'engine.stderr').read_text()
    require(not re.search(r'(?i)\[error\]|\[warning\]|lost events|dropped events|trace.{0,16}overflow', errors),
            'collector diagnostic reports a warning, error or loss')
    begin, end = clocks[0]['raw_before_ns'], clocks[-1]['raw_after_ns']
    spans, host_calls = module_timeline.read_intervals(probe.reader.load_json(trace), pid, begin, end)
    bounds = [(w['begin_raw_ns'], w['end_raw_ns'], (w['sampled_offset_span_ns'] + 1) // 2) for w in windows]
    observation = dict(trace_bytes=trace.stat().st_size, trace_sha256=bank.sha(trace), host_calls=host_calls,
                       windows=windows, module_apis=module_timeline.totals(spans),
                       intervals=module_timeline.partition(spans, begin, end, bounds))
    if detail is not None:
        observation['metadata'] = detail(errors, pid, begin, end, spans, bounds)
    return observation


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER)
            and all(p['passed'] and p['ownership_closed'] and not p['fresh_faults'] for p in processes)
            and [p['clean_speed'] for p in processes] == [True, False, True],
            'require three independently owned bracket processes')
    ratios = [{name: [processes[1]['samples'][i][name] / p['samples'][i][name]
                      for p in (processes[0], processes[2])] for name in ('prompt_ms', 'ttft_s')}
              for i in range(RUNS)]
    return dict(observed_over_clean=ratios, warm_observer_gate=all(
        .90 <= v <= 1.10 for entry in ratios[1:] for pair in entry.values() for v in pair),
        first_overhead_qualified=False, adopted=False)


def experiment(variant=None):
    variant = variant or sys.modules[__name__]
    ctx = wait.experiment()
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.ORDER = variant.KEY, variant.ROOT, variant.THIS, variant.ORDER
    ctx.protocol, ctx.budgets, ctx.baseline, ctx.command = variant.PLAN, BUDGET, variant.baseline, command
    ctx.native_profile = native_profile
    ctx.extra_sources = tuple(dict.fromkeys((*ctx.extra_sources, THIS, variant.THIS,
                                             'tools/sycl/module_metadata.py')))
    ctx.environment = getattr(variant, 'environment', wait.curve.environment)
    request_route = getattr(variant, 'route', wait.curve.route)
    initialize = getattr(variant, 'initialize', None)
    close = getattr(variant, 'check_completion', None)
    original_save = ctx.save

    def save(row):
        if row['stage'] == 'prepared':
            for plan in row['plans']:
                if native_profile(row, plan):
                    (Path(plan['root']) / 'trace').mkdir(mode=0o700)
        original_save(row)

    def run(index):
        row = bank.previous.read(ctx.ROOT / 'record.json')
        test = row['plans'][index]
        tracing = native_profile(row, test)
        runner = basis.core.source.device.load_module('primary_mode16_host_module_timeline', basis.comparison.__file__)
        original_model_pins = runner.shared.models.model_pins
        runner.shared = SimpleNamespace(**vars(runner.shared))
        runner.fingerprint = bank.signature
        clocks = []

        def model_pins(config, assets, full=False):
            original_model_pins(row['configuration'], assets, full=full)
            for flag in ('--draft-model', '--mtp-draft-vocab'):
                path = config['args'][config['args'].index(flag) + 1]
                require(bank.sha(path) == row['dflash2_assets'][path], 'actual DFlash2 asset changed')

        def validate_text(text, _):
            require(text.count('strata native head DPAS: ready=1 columns=4 layout=canonical') == 1
                    and not re.search(r'(?m)^strata mtp: .*loaded|strata loan audit:|strata DFlash2 tap payload:', text),
                    'unexpected head, MTP layer or observer')

        def gate(outcome, _request, _stage, _raw):
            pid = outcome['native_identity']['pid']
            require(os.readlink(f'/proc/{pid}/ns/time') == os.readlink('/proc/self/ns/time'),
                    'native time namespace differs')
            if tracing:
                clocks.append(profile.clock_pair())

        def observe_lifetime(outcome, stage, _raw):
            if initialize is not None and stage == 'begin':
                initialize(outcome, row, test)
            if tracing:
                clocks.append(profile.clock_pair())

        def after_execution(outcome, data, plan):
            require(outcome['request_routes_checked_before_continue'] == RUNS
                    and [wait.comparable_work(f) for f in outcome['routes']] == data['frozen_prefill_work']
                    and outcome['clean_speed'] == (tracing is None), 'actual prefill work or observer differs')
            outcome['arm'] = plan['arm']
            if close is not None:
                close(outcome, data, plan)
            if tracing:
                root = Path(plan['root'])
                result, = (root / 'bench').glob('*/results.json')
                samples = bank.previous.read(result)['results']['prefill_only']['requests']
                outcome['module_clock_samples'] = clocks.copy()
                outcome['module_timeline'] = variant.observation(root, outcome['native_identity']['pid'], samples, clocks)

        runner.shared.models = SimpleNamespace(model_pins=model_pins)
        native = dict(row, native_profile=tracing) if tracing else row
        policy = SimpleNamespace(ROOT=ctx.ROOT, ORDER=[(READ, wait.speed.HEADS)] * len(ctx.ORDER), RUNS=RUNS,
            current=ctx.current, native_context=lambda _data, _plan: native, environment=ctx.environment, save=save,
            request_route=request_route, validate_model_text=validate_text, after_execution=after_execution,
            check_native_environment=lambda actual, expected, _plan: native_environment(actual, expected, tracing),
            native_extra_maps=lambda _plan: {tracing['collector']['path']} if tracing else set(),
            observe_lifetime=observe_lifetime,
            observe_gate=gate, decision=variant.decision)
        runner.run(index, policy)

    ctx.save, ctx.run = save, run
    return ctx


if __name__ == '__main__':
    clock.main(experiment())
