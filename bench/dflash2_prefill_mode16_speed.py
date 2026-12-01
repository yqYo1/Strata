"""Compare near-capacity residual schedules and the attention writer on one build."""

import json
from pathlib import Path
import re
from statistics import median
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_prefill_mode16_context as physical

bank, basis, require = physical.bank, physical.basis, physical.require
overlay, speed = physical.overlay, physical.speed
clock = speed.clock
KEY = 'dflash2_prefill_mode16_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('three-copy', 'two-copy', 'two-direct', 'two-direct', 'two-copy', 'three-copy')
DIRECT = 'STRATA_SYCL_PREFILL_DIRECT_ATTENTION_STORE'
WINDOW = 'STRATA_SYCL_PREFILL_MOE_WINDOW'
SLOTS = 'STRATA_SYCL_PREFILL_EXPERT_BANK_SLOTS'
SWEEP = 'STRATA_SYCL_PREFILL_SPLIT_HOST_RESIDUAL'
VARIED = (DIRECT, WINDOW, SLOTS, SWEEP, overlay.SELECTOR)
PLAN = dict(order=list(ORDER), read=253919, requests_per_process=3,
    scope='Independent ABC and CBA processes on one native build. Compare three versus two passes with '
          'copied attention output, then compare copied versus direct output within the two-pass schedule.',
    gates='Require the closed three-pass comparison and the same-build physical context, RESTORE and STOP checks. '
          'Pin the three original thinking-on bodies before inference and verify allocation, actual pass ranges, '
          'phase work, checked drains and the native request and decode footer.',
    statistic='Compare the two warm requests per process. Require improvement in both matched blocks for each '
              'component screen and matched expert/KV work for the writer screen. Record first prefill and TTFT '
              'separately, plus the composed change and 1000 tok/s.',
    limits='Speed screen only. Sustained decode, agent and task evidence govern adoption.',
    stop='Stop after a changed source, executable, workload, route, owner, validation error or fresh Xe fault.')


def baseline(legacy):
    previous = basis.validation.committed(bank.RESULT, (legacy.KEY,))
    require(legacy.closed(previous) and previous['decision']['prefill_screen_passed']
            and previous['native_source_commit'] == overlay.THREE_PASS_PATCH
            and previous['request_hashes'] == {str(legacy.READ): list(legacy.WIRES)},
            'close and preserve the original near-capacity comparison')
    native, donor, identity = physical.runtime()
    context = basis.validation.committed(bank.RESULT, (physical.KEY,))
    require(overlay.reference.closed(context, 'closed') and context['build_sha256'] == identity
            and context['binary'] == native['binaries']['strata']
            and context['diagnostic'] == native['binaries']['strata_full_context_diagnostic']
            and context['native_source_commit'] == native['native_source_commit']
            and context['order'] == list(physical.ORDER)
            and all(context['outcomes'][arm]['passed'] for arm in physical.ORDER)
            and context['outcomes']['stop']['cancelled']['retry_from_zero']
            and context['outcomes']['parked']['requests']['restore-full']['snapshot']['result'] == 'PASS'
            and [(p['start'], p['rows']) for p in context['outcomes']['fresh']['requests']['fill']['passes']]
                == [(0, physical.CUT), (physical.CUT, physical.CAPACITY - 1 - physical.CUT)],
            'close physical fill, RESTORE and cancellation on the exact comparison build')
    require(overlay.THREE_PASS_PATCH in native['native_deltas']
            and all(donor[k] == previous[k] for k in ('driver', 'boot', 'runtime_manifest',
                    'dflash2_assets', 'native_validation_probe', 'python_selected', 'template', 'ordinary_control'))
            and bank.signature(donor['model_assets']) == previous['model_assets_sha256']
            and bank.signature(donor['environment_template']) == previous['environment_template_sha256'],
            'the three-pass control, runtime or model inputs changed')
    return dict(donor, binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                native_build_sha256=identity, request_hashes={str(legacy.READ): list(legacy.WIRES)},
                context_evidence_sha256=bank.signature(context), three_pass_evidence_sha256=bank.signature(previous))


def environment(legacy, row, plan):
    env = legacy.environment(row, dict(plan, arm='split'))
    two = plan['arm'] != 'three-copy'
    env.update({DIRECT: str(int(plan['arm'] == 'two-direct')), WINDOW: '16' if two else '10',
                SLOTS: str(speed.SLOTS if two else 384), SWEEP: '2' if two else '1',
                overlay.SELECTOR: str(int(two)), 'STRATA_SYCL_PREFILL_SPLIT_EXPERT_UPLOAD': 'demand',
                'STRATA_SYCL_PREFILL_SPLIT_SCRATCH_CHECK_ONCE': '0'})
    require(not any(k in env for k in ('STRATA_TRACE', overlay.LOGITS, 'STRATA_DFLASH2_TAP_PAYLOAD_AUDIT'))
            and env.get('STRATA_SYCL_PREFILL_READ_ATTENTION_BANK', '0') == '0', 'unexpected timed observer or reader')
    return env


def route(legacy, text, plan):
    require(text.count('strata prefill heads: target detached ') == 1,
            'the request did not detach its target head exactly once')
    if plan['arm'] == 'three-copy':
        return legacy.request_route(text, dict(plan, arm='split'))
    read, first = legacy.READ, physical.CUT
    second = read - 1 - first
    lead = physical.one(text, 'strata prefill two-pass: ')
    require(lead == dict(active='1', start='0', first=str(first), second=str(second)),
            'two-pass timing used fallback or the wrong extent')
    prefix, *frames = re.split(r'(?m)(?=^strata MoE split admission:)', text)
    require(len(frames) == 2 and 'strata prefill: layer-major candidate,' not in prefix,
            'unexpected number of executed mode16 passes')
    passes = []
    for frame, (start, rows) in zip(frames, ((0, first), (first, second)), strict=True):
        p = physical.resident_pass(frame, start, rows, direct=plan['arm'] == 'two-direct')
        uploads = physical.one(frame, 'strata MoE expert bank complete: ')
        work = physical.one(frame, 'strata MoE accumulator window: ')
        require(uploads['final_drain'] == 'checked' and int(uploads['total_slots']) == speed.SLOTS
                and int(uploads['requested_H2D_bytes']) > 0 and work['windows'] == '48'
                and work['GPU_resident_windows_only'] == '1' and int(uploads['uploads']) > 0
                and int(uploads['uploads']) + int(uploads['permanent_hits']) == int(work['dequants']),
                'unexpected expert upload or residency work')
        p.update(kv=legacy.clean_kv(frame, start, rows),
                 requested_H2D_bytes=int(uploads['requested_H2D_bytes']), expert_uploads=int(uploads['uploads']))
        passes.append(p)
    request = list(map(int, legacy.capacity.one(text, clock.footer.HEADER, 'native request footer')))
    copies = list(map(int, legacy.capacity.one(text, clock.footer.COPY, 'decode expert footer')))
    taps, = re.findall(r'^strata DFlash2: eager, prompt_tail_rows=2046 cold_prefix=0 vram_bytes=([1-9]\d*)$', text, re.M)
    require(request[:3] == [read, 0, read] and copies[:6] == [0] * 6 and 0 < copies[6] <= copies[7],
            'native request or decode placement changed')
    return dict(passes=passes, native_request=request, decode_cpu=copies[6:], dflash2_vram_bytes=int(taps))


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(p['passed'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER),
            'expected six independent completed processes')
    values = []
    for p in processes:
        first, *warm = p['samples']
        values.append(dict(prefill=median(s['prompt_ms'] for s in warm), ttft=median(s['ttft_s'] for s in warm),
                           first_prefill=first['prompt_ms'], first_ttft=first['ttft_s']))
    comparisons = {}
    for label, control, candidate in (('schedule', 0, 1), ('writer', 1, 2), ('combined', 0, 2)):
        pairs = [{k: block[candidate][k] / block[control][k] for k in values[0]}
                 for block in (values[:3], values[3:][::-1])]
        comparisons[label] = dict(pairs=pairs, prefill_screen_passed=all(p['prefill'] < 1 for p in pairs))
    def work(process):
        return [[{k: v for k, v in p.items() if k not in ('available_bytes', 'store_D2D_bytes')}
                 for p in request['passes']] for request in process['routes']]

    writer_work = [work(processes[a]) == work(processes[b]) for a, b in ((1, 2), (4, 3))]
    comparisons['writer']['matched_expert_and_kv_work'] = writer_work
    comparisons['writer']['prefill_screen_passed'] &= all(writer_work)
    warm_tps = [1000 * PLAN['read'] / v['prefill'] for v in values]
    return dict(comparisons=comparisons, process_warm_pp_tps=warm_tps,
                two_direct_both_processes_1000=all(warm_tps[i] >= 1000 for i in (2, 3)), adopted=False)


def experiment():
    # Reuse the original frozen body and route readers after the measured
    # three-pass branch and its compact result are integrated.
    import dflash2_prefill_sweep_speed as legacy

    require(legacy.READ == PLAN['read'] and 2 <= PLAN['requests_per_process'] <= legacy.RUNS,
            'original workload or planned request count changed')
    ctx = clock.experiment()
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.runs = PLAN['requests_per_process']
    ctx.protocol, ctx.configuration, ctx.command = PLAN, legacy.configuration, legacy.command
    ctx.baseline = lambda: baseline(legacy)
    ctx.environment = lambda row, plan: environment(legacy, row, plan)
    ctx.pins = legacy.sweep.adapters.pin_reader(legacy.experiment().pins, (THIS, legacy.THIS,
                   physical.THIS, overlay.THIS, 'bench.sh', 'tools/strata_bench.py', 'tools/prefill_scaling_bench.py'))
    original_save, original_current = ctx.save, ctx.current

    def save(row):
        if row['stage'] == 'prepared':
            for plan in row['plans']:
                plan.update(read=legacy.READ, heads=speed.HEADS)
        original_save(row)

    def current(row):
        common = []
        for p in row['plans']:
            require((p['read'], p['heads']) == (legacy.READ, speed.HEADS), 'frozen timing shape changed')
            env = {k: v for k, v in ctx.environment(row, p).items() if k not in VARIED}
            launch = json.dumps(dict(environment=env, configuration=ctx.configuration(row, p)), sort_keys=True)
            common.append(launch.replace(p['root'], '<process>'))
        require(len(common) == len(ORDER) and common.count(common[0]) == len(common),
                'another launch setting differs between arms')
        return original_current(row)

    def run(index):
        runner = basis.core.source.device.load_module('mode16_prefill_timing', basis.comparison.__file__)
        row = bank.previous.read(ROOT / 'record.json')
        plan = row['plans'][index]
        root = Path(plan['root'])
        native_log = root / 'engine.stderr'
        request_start = None
        models = runner.shared.models
        runner.shared = SimpleNamespace(**vars(runner.shared))
        runner.fingerprint = bank.signature

        def model_pins(config, assets, full=False):
            models.model_pins(row['configuration'], assets, full=full)
            for flag in ('--draft-model', '--mtp-draft-vocab'):
                path = config['args'][config['args'].index(flag) + 1]
                require(bank.sha(path) == row['dflash2_assets'][path], 'actual DFlash2 asset changed')

        def observe(outcome, request, stage, timestamp):
            nonlocal request_start
            if stage == 'begin':
                legacy.check_pending_wire(root, request, legacy.WIRES[request])
                if request == 0 and hasattr(ctx, 'before_timing'):
                    ctx.before_timing(outcome, row, plan)
                request_start = native_log.stat().st_size
                outcome['request_bodies_checked_before_submit'] = request + 1
            else:
                require(request_start is not None, 'missing native request log boundary')
                legacy.wait_copy_footer(native_log, request_start)
                request_start = None
            if hasattr(ctx, 'observe_gate'):
                ctx.observe_gate(outcome, row, plan, request, stage, timestamp)

        def validate(text, _plan):
            require(text.count('strata native head DPAS: ready=1 columns=4 layout=canonical') == 1
                    and not re.search(r'(?m)^strata mtp: .*loaded|strata loan audit:|strata DFlash2 tap payload:', text),
                    'unexpected head, MTP layer or observer')

        runner.shared.models = SimpleNamespace(model_pins=model_pins)
        profiling = ctx.native_profile(row, plan) if hasattr(ctx, 'native_profile') else None
        native = dict(row, native_profile=profiling) if profiling else row
        policy = SimpleNamespace(ROOT=ROOT, ORDER=[(legacy.READ, speed.HEADS)] * len(ORDER), RUNS=ctx.runs,
            current=current, native_context=lambda _data, _plan: native, environment=ctx.environment, save=save,
            request_route=lambda text, plan: route(legacy, text, plan), observe_gate=observe,
            after_execution=getattr(ctx, 'after_execution', legacy.after_execution),
            validate_model_text=validate, decision=decision)
        if hasattr(ctx, 'observe_lifetime'):
            policy.observe_lifetime = ctx.observe_lifetime
        if hasattr(ctx, 'check_native_environment'):
            policy.check_native_environment = lambda actual, expected, _: ctx.check_native_environment(
                actual, expected, profiling)
        if profiling:
            policy.native_extra_maps = lambda _: {profiling['collector']['path']}
        runner.run(index, policy)

    ctx.current, ctx.save, ctx.run = current, save, run
    return ctx


if __name__ == '__main__':
    clock.main(experiment())
