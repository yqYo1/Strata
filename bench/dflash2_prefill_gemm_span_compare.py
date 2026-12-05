"""Isolate device-span checks in the existing resident Xe2 prefill GEMM fixture."""

import fcntl
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import dflash2_prefill_gemm_span_build as build
import dflash2_prefill_q8_value_speed as q8


bank, require = build.bank, build.require
validation, device, owner = q8.basis.validation, build.bank.device, build.builder.ownership
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORIGINAL = 'dflash2_prefill_gemm_span_component_v1'
KEY = 'dflash2_prefill_gemm_span_component_v2'
ROOT = bank.B / KEY.replace('_', '-')
FLAG = 'STRATA_SYCL_PREFILL_GEMM_BATCH_SPAN_CHECKS'
MARKER = 'strata prefill: Xe2 beta0 device span checks='
GEMM = 'sycl_native16_paired_gemm_bench'
ROUTES = ('vllm_compact16x64_bf16_output', 'vllm_wide128x128_bf16_output')
SHAPES = {0: (160, 1280, 2560), 1: (160, 2560, 640), 4: (64, 1280, 2560), 5: (64, 2560, 640)}
STAGES = ('guards', '0', '1', '2')
CPU_FLOOR_S = 50e-6
CLOCK_RATIO = 100
DEVICE_TICKS = 300
CLOCKS = ('thread_cpu_submit_seconds', 'submit_to_completion_wall_seconds', 'kernel_total_seconds')
BUDGET = dict(wall=180, cpu=360, rss_cap=4 << 30, text_cap=24 << 20, file_cap=32 << 20, total_cap=64 << 20)
WHOLE_BYTES = 192 << 20
PLAN = dict(stages=list(STAGES), shapes={str(k): list(v) for k, v in SHAPES.items()},
            selector=FLAG, process_order=[['individual', 'batch'], ['batch', 'individual'], ['individual', 'batch']],
            shape_order=[[0, 1, 4, 5], [5, 4, 1, 0], [0, 1, 4, 5]],
            guards='With validation and tracing, require 26 rejected inputs and all 32 dyadic cases in each mode.',
            providers='For quiet timings, require the pinned SYCL and Level Zero libraries and the configured UR '
                      'Level Zero V2 adapter in the post-drain maps. Keep every mapped library in the pinned manifest.',
            floor=dict(submit_cpu_s=CPU_FLOOR_S, clock_multiplier=CLOCK_RATIO, device_timer_ticks=DEVICE_TICKS),
            total_bytes=WHOLE_BYTES,
            decision='Compare the median of three eligible eight-submit bursts per route and process. Require a '
                     'lower submit CPU median in all three pairs and preserved completion wall geometric mean '
                     'for the production-selected route on every shape. Retain alternate-route observations.',
            limits='FP16 resident operands with BF16 output and matched output hashes. Component evidence does '
                   'not establish model throughput or memory bandwidth. Retire raw owner logs after closure.')


def inputs(revision):
    native = bank.previous.read(build.ROOT / 'record.json')
    build.experiment().check(native, historical=True)
    ref = bank.previous.read(q8.ROOT / 'record.json')
    committed = validation.committed(bank.RESULT, (q8.KEY,))
    require(build.startup.closed(ref, 'closed') and q8.basis.compact(ref) == committed
            and ref['driver'] == native['driver'] and ref['boot'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'require the closed compact Q8 reference and unchanged Arc runtime')
    probe = ref['native_validation_probe']
    require(all(bank.sha(v['path']) == v['sha256'] for v in probe.values()), 'validation providers changed')
    sources = native['controller_sources']
    old_source = dict(build.source.blobs(bank.P, native['source_commit'], (THIS,)))
    revised_source = dict(build.source.blobs(bank.P, revision, (THIS,)))
    controller_sha = bank.sha(bank.P / THIS)
    require(sources.get(THIS) == bank.stage.hashed(old_source)[THIS]
            and bank.stage.hashed(revised_source)[THIS] == controller_sha
            and all(bank.sha(bank.P / p) == sha for p, sha in sources.items() if p != THIS),
            'pin the exact revised reader and preserve the original build controls')
    reference = validation.committed(bank.RESULT, (ORIGINAL,))
    native_hash = bank.signature(build.builder.compact(native))
    binaries = {t: native['binaries'][t] for t in (build.GUARD_FIXTURE, GEMM)}
    failed = reference['stages'][-1]
    require(reference['native_build_sha256'] == native_hash and reference['binaries'] == binaries
            and reference['source_commit'] == native['source_commit'] and reference['controller_sha256'] == sources[THIS]
            and not reference['passed'] and failed['name'] == '0' and not failed['passed']
            and failed['error'] == "RuntimeError('unexpected GEMM fixture providers')"
            and len(failed['cases']) == 1 and failed['cases'][0]['ownership_closed']
            and failed['cases'][0]['fresh_faults'] == [], 'close and retain the original component refusal')
    adapter = Path(ref['environment_template']['UR_ADAPTERS_FORCE_LOAD']).resolve()
    require('libur_adapter_level_zero_v2.so' in adapter.name, 'require the configured Level Zero V2 adapter')
    return dict(native_source_commit=native['native_source_commit'], native_build_sha256=native_hash,
                binaries=binaries, driver=native['driver'], selected_adapter=str(adapter),
                boot=ref['boot'], native_validation_probe=probe, runtime_manifest=native['foundation']['runtime_manifest'],
                environment_template=ref['environment_template'], controller_sha256=controller_sha,
                original_refusal_sha256=bank.signature(reference))


def launch(row, case, directory):
    seed = row['environment_template']
    env = {k: v.replace(seed['STRATA_MEASUREMENT_ROOT'], str(directory)) for k, v in seed.items()}
    for key in ('STRATA_TRACE', 'LD_PRELOAD', 'LD_DEBUG', 'STRATA_UR_PROBE_EXPECTED_LOADER',
                'UR_ENABLE_LAYERS', 'UR_LOG_TRACING', 'UR_LOG_VALIDATION'):
        env.pop(key, None)
    env.update(device.FIXTURE_ENV, STRATA_TEST_MAIN_GATES='0', **{FLAG: str(int(case['mode'] == 'batch'))})
    if case['suite']:
        probe = row['native_validation_probe']
        env.update(LD_DEBUG='libs', LD_PRELOAD=probe['library']['path'],
                   STRATA_UR_PROBE_EXPECTED_LOADER=probe['loader']['path'],
                   UR_ENABLE_LAYERS='UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION',
                   UR_LOG_TRACING='level:info;flush:info;output:stderr',
                   UR_LOG_VALIDATION='level:warning;flush:warning;output:file,' + str(directory / 'validation.log'))
        target, args = build.GUARD_FIXTURE, ['--device', '0', '--suite', case['suite']]
    else:
        target, args = GEMM, ['--resident', str(case['shape']), 'fp16', '--process', str(case['repeat'])]
    binary = row['binaries'][target]
    return [binary['path'], *args], env, binary


def cases(stage):
    if stage == 'guards':
        return [dict(mode=mode, suite=suite) for suite in ('guards', 'smoke') for mode in PLAN['process_order'][0]]
    repeat = int(stage)
    return [dict(mode=mode, suite=None, shape=shape, repeat=repeat)
            for shape in PLAN['shape_order'][repeat] for mode in PLAN['process_order'][repeat]]


def case_plan(row, stage, index, case):
    directory = ROOT / f'{stage}-{index}'
    argv, env, binary = launch(row, case, directory)
    pin = dict(case, argv=argv, environment_sha256=bank.signature(env), binary=binary)
    return pin, directory, env


def clocks_from_fixture(stdout, pid, case, provider_manifest, selected_adapter, cpu_floor):
    events = [json.loads(line) for line in stdout.splitlines() if line.startswith('{')]
    device_info, = (e for e in events if e['kind'] == 'device')
    plan, = (e for e in events if e['kind'] == 'plan')
    result, = (e for e in events if e['kind'] == 'result')
    maps = [e for e in events if e['kind'] == 'libraries']
    require([e['phase'] for e in maps] == ['before_runtime', 'after_checked_drain']
            and all(e['pid'] == pid for e in maps), 'unexpected GEMM fixture provider capture')
    initial, completed = ({str(Path(name).resolve()) for name in entry['paths']} for entry in maps)
    mapped = initial | completed
    require(mapped <= provider_manifest.keys() and selected_adapter in completed
            and all(any(prefix in Path(p).name for p in completed)
                    for prefix in ('libsycl.so', 'libze_loader.so', 'libze_intel_gpu.so')),
            'unexpected GEMM fixture providers')
    require('B570' in device_info['name'] and device_info['in_order'] and device_info['one_runtime_one_compute_queue']
            and device_info['profiling_timer_resolution_ns'] > 0
            and plan['pid'] == pid and plan['resident_only'] and plan['input_type'] == 'fp16' and plan['shape'] == case['shape']
            and tuple(plan[k] for k in ('T', 'N', 'K')) == SHAPES[case['shape']]
            and plan['process_index'] == result['process_index'] == case['repeat'] and result['status'] == 'PASS',
            'wrong device, command, geometry or fixture completion')
    samples = [e for e in events if e['kind'] == 'sample']
    checked = [e for e in events if e['kind'] == 'validation']
    require(len(samples) == len(checked) == result['validated_invocations'] == 12
            and result['samples_per_route'] == result['warmups_per_route'] == 3,
            'expected three warmups and three timing bursts for each route')
    actual = {route: [] for route in ROUTES}
    fingerprints = {route: set() for route in ROUTES}
    floor_gpu = DEVICE_TICKS * device_info['profiling_timer_resolution_ns'] * 1e-9
    for i, (sample, proof) in enumerate(zip(samples, checked, strict=True)):
        route = sample['route']
        require(sample['ordinal'] == proof['ordinal'] == i and proof['route'] == route
                and proof['status'] == 'PASS' and all(proof[k] for k in ('closed_form_oracle', 'guards', 'inputs_immutable'))
                and proof['outputs_checked'] == plan['T'] * plan['N'] and sample['submits'] == 8
                and sample['profiling_service_valid'], 'GEMM burst or validation differs')
        fingerprints[route].add(proof['output_fnv1a64'])
        if not sample['warmup']:
            measured = {key: sample[key] for key in CLOCKS}
            require(all(math.isfinite(value) and value > 0 for value in measured.values())
                    and measured[CLOCKS[0]] >= cpu_floor and measured[CLOCKS[2]] >= floor_gpu,
                    'GEMM burst is below the frozen host or GPU timer floor')
            actual[route].append(measured)
    require(all(len(actual[r]) == 3 and len(fingerprints[r]) == 1 for r in ROUTES), 'unmatched outputs or bursts')
    return dict(samples=actual, work={k: plan[k] for k in ('T', 'N', 'K', 'input_fnv1a64', 'weight_fnv1a64')},
                output_fingerprints={r: next(iter(fingerprints[r])) for r in ROUTES},
                provider_sha256=bank.signature({p: provider_manifest[p] for p in sorted(mapped)}),
                device_timer_resolution_ns=device_info['profiling_timer_resolution_ns'])


def decision(stages):
    require(tuple(stage['name'] for stage in stages) == STAGES and all(s['passed'] for s in stages),
            'require all ordered compact GEMM trials')
    trials = [case for stage in stages[1:] for case in stage['cases']]
    require(len(trials) == 24 and len({(case['pid'], case['start_ticks']) for case in trials}) == len(trials),
            'require independently owned timed GEMM processes')
    results = {}
    for shape, geometry in SHAPES.items():
        for route in ROUTES:
            ratios = []
            for repeat in range(3):
                matched = {r['mode']: r for r in trials if (r['shape'], r['repeat']) == (shape, repeat)}
                old, new = matched['individual'], matched['batch']
                require(all(old[k] == new[k] for k in ('work', 'output_fingerprints', 'provider_sha256')),
                        'unmatched GEMM work or providers across modes')
                def med(proc, key):
                    return statistics.median(s[key] for s in proc['samples'][route])
                ratios.append({key: med(new, key) / med(old, key) for key in CLOCKS})
            geom = {key: statistics.geometric_mean(r[key] for r in ratios) for key in CLOCKS}
            selected = route == ROUTES[int(geometry[0] >= 128)]
            results[f'{shape}:{route}'] = dict(pairs=ratios, geomeans=geom, production_selected=selected,
                passed=all(p[CLOCKS[0]] < 1 for p in ratios) and geom[CLOCKS[1]] <= 1)
    return dict(routes=results, component_speed_gate=all(v['passed'] for v in results.values() if v['production_selected']),
                model_speed_qualified=False)


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    data = bank.previous.read(bank.RESULT)
    data[KEY] = row
    bank.stage.write(bank.RESULT, data)


def execute(stage):
    if stage == 'prepare':
        require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'fresh span comparison required')
        revision = build.source.git(bank.P, 'rev-parse', 'HEAD').decode().strip()
        row = dict(inputs(revision), source_commit=revision, plan=PLAN, budgets=BUDGET, stages=[], passed=False)
        row['commands'] = {stage: [case_plan(row, stage, i, case)[0] for i, case in enumerate(cases(stage))]
                           for stage in STAGES}
        ROOT.mkdir(mode=0o700)
        save(row)
        return
    row = bank.previous.read(ROOT / 'record.json')
    require(validation.committed(bank.RESULT, (KEY,)) == row and row['plan'] == PLAN and row['budgets'] == BUDGET
            and all(row[k] == v for k, v in inputs(row['source_commit']).items())
            and tuple(s['name'] for s in row['stages']) == STAGES[:STAGES.index(stage)]
            and all(s['passed'] for s in row['stages']), 'resume only the next frozen, committed span stage')
    runtime = row['runtime_manifest']
    require(bank.sha(runtime['path']) == runtime['sha256'], 'pinned provider list changed')
    providers = {str(Path(p).resolve()): h for p, h in bank.previous.read(Path(runtime['path'])).items()}
    thread_clock = time.CLOCK_THREAD_CPUTIME_ID
    samples = [time.clock_gettime_ns(thread_clock) for _ in range(2049)]
    p99_ns = sorted(b - a for a, b in zip(samples[:-1], samples[1:], strict=True))[2027]
    cpu_floor = max(CPU_FLOOR_S, CLOCK_RATIO * p99_ns * 1e-9)
    outcome = dict(name=stage, cases=[], passed=False, controller_thread_clock_spacing_p99_ns=p99_ns, submit_floor_s=cpu_floor)
    try:
        for i, case in enumerate(cases(stage)):
            pin, directory, env = case_plan(row, stage, i, case)
            binary = pin['binary']
            require(pin == row['commands'][stage][i] and Path(binary['path']).stat().st_size == binary['bytes']
                    and bank.sha(binary['path']) == binary['sha256'], 'fixture image or frozen command changed')
            directory.mkdir(mode=0o700)
            for name in ('tmp', 'cache'):
                (directory / name).mkdir(mode=0o700)
            bytes_left = WHOLE_BYTES - owner.artifact_bytes(ROOT)
            require(bytes_left > 0, 'whole span comparison output budget exhausted')
            limits = dict(BUDGET, total_cap=min(BUDGET['total_cap'], bytes_left))
            result = dict(case, passed=False)
            owned = owner.Owner(directory / 'owned', lambda: bank.stage.write(directory / 'execution.json', owned.commands))
            cursor, = [line.removeprefix('-- cursor: ') for line in subprocess.check_output(
                ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15).splitlines()
                if line.startswith('-- cursor: ')]
            try:
                command, stdout, stderr = owned.run('fixture', pin['argv'], env, bank.P, **limits)
                text, log = stdout.read_text(), stderr.read_text()
                require(owner.closed(command) and command['exit_code'] == 0
                        and [line for line in log.splitlines() if line.startswith(MARKER)] == [MARKER + case['mode']]
                        and not re.search(r'CHECKED_DRAIN_FAILED|terminate called', log)
                        and owner.artifact_bytes(ROOT) <= WHOLE_BYTES,
                        'fixture exit, selected beta-zero route or runtime error differs')
                if case['suite']:
                    check = 'guards PASS rejected=26 output/inputs immutable'
                    require(text.splitlines().count(check) == 1 if case['suite'] == 'guards'
                            else text.count('dyadic PASS ') == 32 and 'urEnqueueKernelLaunch' in log,
                            'fixture guard or numerical coverage differs')
                    proof = validation.preload_evidence(log, command['pid'])
                    log_path = directory / 'validation.log'
                    require(proof['loader'] == row['native_validation_probe']['loader']['path']
                            and (not log_path.exists() or not log_path.stat().st_size), 'parameter validation failed')
                    result['validation'] = proof
                    if case['suite'] == 'smoke':
                        result['providers'] = device.loaded_providers(log, dict(row, environment=env))
                else:
                    require(not re.search(r'UR_RESULT_ERROR_|ZE_RESULT_ERROR_|strata UR validation:', log),
                            'unexpected validation or runtime error in clean timing')
                    result.update(clocks_from_fixture(text, command['pid'], case, providers, row['selected_adapter'], cpu_floor))
                result.update(pid=command['pid'], start_ticks=command['direct_identity']['start_ticks'], host_probe_accepted=True)
            finally:
                validation.finish(result, owned, cursor, row['boot'])
                result['passed'] = result['passed'] and result.get('driver_after') == row['driver']
                outcome['cases'].append(result)
            require(result['passed'], 'fixture owner, driver or admission did not close')
        outcome['passed'] = True
        if stage == STAGES[-1]:
            row['decision'] = decision([*row['stages'], outcome])
            row['passed'] = True
    except BaseException as error:
        outcome.update(passed=False, error=repr(error))
        raise
    finally:
        row['stages'].append(outcome)
        save(row)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', *STAGES),
            'use the pinned interpreter and one planned stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build.builder.guards.no_model_owners([])
        execute(action)
