"""Measure QSA JIT startup schedules on the same 126,977-token prefill route."""

import fcntl
import re
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_prefill_jit_startup_build as build
import dflash2_prefill_jit_startup_check as checked
import dflash2_prefill_jit_startup_host as host
import dflash2_seeded_qsa_127k as workload


startup = workload.startup
reference = startup.speed.legacy
bank, basis, require = workload.bank, workload.basis, workload.require
KEY = 'dflash2_prefill_jit_startup_speed_v2'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
SELECTOR = 'STRATA_SYCL_PREFILL_QSA_JIT_STARTUP'
WORKLOAD = 'cfcfd400e5b774f63fb354e9e691be28c9e62aa6'
STOPPED = '43afe120132366f6f98678da840fbafb57f9d207'
STOPPED_KEY = 'dflash2_prefill_jit_startup_speed_v1'
READ, RUNS = workload.READ, workload.RUNS
MODES = ('none', 'serial', 'overlap')
ORDER = ('none', 'serial', 'overlap',
         'serial', 'overlap', 'none',
         'overlap', 'none', 'serial')
PLAN = dict(order=list(ORDER), read=READ, requests_per_process=RUNS, original_workload=WORKLOAD,
            scope='Three cyclic blocks with one startup-only selector, equal private NEO seed contents, '
                  'the original short warm-up and two distinct exact 126977-token requests with thinking. '
                  'Hold ordinary PLE scheduling fixed in all arms. Verify work against the stock length curve.',
            gates='Require verified bundle preparation and actual arena overlap, unchanged JIT route, '
                  'matched input and output work, closed ownership and no fresh faults. Report the serial '
                  'cost transfer and overlap-versus-serial result separately. To advance, overlap must win '
                  'at least two blocks and on geometric mean in launch to first output, first PP time and '
                  'client TTFT versus no preparation. Subsequent PP and TTFT each require mean ratio <=1.0025 '
                  'and no ratio >1.005. Count 1000 tok/s crossings separately. No adoption from this screen.',
            stopped=STOPPED, stock_workload=workload.CURVE)


def stock_work(workload_hashes, binary):
    stopped = bank.previous.historic(STOPPED, STOPPED_KEY)
    sample, = stopped['processes']
    require(stopped['stage'] == 'failed' and not stopped['active'] and not stopped['passed']
            and sample['index'] == 0 and sample['error'] == "RuntimeError('model process failed')"
            and not sample['fresh_faults'] and stopped['arms']['none']['binary'] == binary,
            'preserve the stopped early-PLE timing attempt')
    previous = bank.B / STOPPED_KEY.replace('_', '-') / '0' / 'execution.json'
    lifecycle = bank.previous.read(previous)
    command, = lifecycle['commands']
    require(not lifecycle['active'] and command['direct_child_reaped'] and command['session_empty']
            and not command['survivors']
            and command['error'] == "RuntimeError('actual PLE scheduling or timing observers differ from the plan')",
            'require the exact terminal PLE observer mismatch')
    length_curve = bank.previous.historic(workload.CURVE, reference.wait.curve.KEY)
    controls = [p for p in length_curve['processes'] if p['read'] == READ]
    require(build.retained.closed(length_curve, 'closed') and len(controls) == 2
            and all(p['passed'] and p['ownership_closed'] and p['native_exit_code'] == 0 and not p['fresh_faults']
                    and [s['request_sha256'] for s in p['samples'][:RUNS]] == workload_hashes for p in controls),
            'recover the two independent stock-PLE controls and exact request bodies')
    work = [[reference.prefill_work(frame) for frame in p['routes'][:RUNS]] for p in controls]
    require(work[0] == work[1] and len(work[0]) == RUNS, 'stock PLE workload and native handoff differ')
    return dict(frozen_prefill_work=work[0], length_curve_sha256=bank.signature(length_curve),
                stopped_receipt_sha256=bank.sha(previous))


def baseline():
    candidate, digest, host_proof = host.validated()
    fixture = build.validation.committed(checked.probe.pti.RESULT, (checked.KEY,))
    result, = fixture['outcomes']
    require(build.retained.closed(fixture, 'closed') and result['passed'] and not result['fresh_faults']
            and result['trace']['preparation_reused'] and fixture['build_sha256'] == digest
            and fixture['fixture'] == candidate['binaries'][build.QSA_FIXTURE]
            and fixture['host_evidence_sha256'] == bank.signature(host_proof),
            'require the same-build QSA Arc fixture and checked host startup')
    original = bank.previous.historic(WORKLOAD, workload.KEY)
    live = build.retained.baseline()
    require(build.retained.closed(original, 'closed') and original['request_hashes'].keys() == {str(READ)}
            and all(original[k] == live[k] == fixture[k] for k in ('boot', 'driver', 'native_validation_probe', 'runtime_manifest'))
            and all(original[k] == live[k] for k in ('configuration', 'dflash2_assets', 'template',
                                                     'validated_dflash2_args', 'selected_arm'))
            and original['model_assets_sha256'] == bank.signature(live['model_assets'])
            and original['environment_template_sha256'] == bank.signature(live['environment_template']),
            'the retained 126977-token input, placement, arguments or runtime changed')
    seed = original['seed']
    require(startup.cache.inventory(Path(seed['path'])) == tuple(seed['inventory']), 'require the original NEO seed bytes')
    image = dict(binary=candidate['binaries']['strata'], native_source_commit=candidate['native_source_commit'],
                 native_build_sha256=digest)
    return dict(live, **image, seed=seed, arms={mode: image for mode in MODES},
                request_hashes=original['request_hashes'],
                **stock_work(original['request_hashes'][str(READ)], image['binary']),
                fixture_sha256=bank.signature(fixture), workload_sha256=bank.signature(original))


def environment(row, plan):
    env = startup.speed.seeded.timing.environment(row, dict(plan, arm='stock'))
    require(SELECTOR not in env and env['STRATA_SYCL_PREFILL_QSA_MATH'] == 'bf16-prefix-ordered-exp'
            and env['STRATA_SYCL_PREFILL_SAME_QUEUE'] == '1' and env['SYCL_CACHE_PERSISTENT'] == '0'
            and not any(key.startswith('NEO_CACHE_') for key in env),
            'preserve the ordered-exp prefill queue, baseline cache policy and settings')
    return dict(env, NEO_CACHE_DIR=str(Path(plan['root']) / 'neo'), NEO_CACHE_PERSISTENT='1', NEO_CACHE_STATS='0',
                **{SELECTOR: plan['arm'], 'STRATA_UNBUFFERED_LOAD': '0'})


def route(text, plan):
    found = reference.wait.route(text, dict(plan, arm='clean'))
    timing = startup.speed.seeded.timing
    require(text.count('strata prefill: QSA ordered_exp selected_image=jit') == 1,
            'the long request must execute the selected JIT prefix')
    require(timing.MARKER not in text and not any(prefix in text for prefix in timing.OBSERVED_LINES),
            'the request must use ordinary PLE scheduling with observers disabled')
    return found


def loader_intervals(log, mode):
    choices = re.findall(r'^strata prefill: QSA JIT startup mode=(none|serial|overlap)$', log, re.M)
    require(choices == [mode], 'missing or changed effective startup schedule')
    (read_begin, read_end, joined, seconds, ok), = re.findall(
        r'^strata arena startup: begin_ns=(\d+) end_ns=(\d+) joined_ns=(\d+) load_s=(\d+\.\d+) ok=([01])$',
        log, re.M)
    begin, end, done = map(int, (read_begin, read_end, joined))
    load_s = float(seconds)
    require(ok == '1' and 0 < begin < end <= done and 0 < load_s <= (end - begin) / 1e9 + 0.001,
            'invalid GGUF reader completion evidence')
    trace = re.findall(r'^strata prefill: QSA JIT prepared kernels=3 begin_ns=(\d+) end_ns=(\d+)$', log, re.M)
    if mode == 'none':
        require(not trace, 'the control compiled an executable bundle during startup')
        return dict(load_s=load_s, read_ns=[begin, end], joined_ns=done)
    (start, stop), = trace
    prep_begin, prep_end = int(start), int(stop)
    require(0 < prep_begin < prep_end <= done, 'QSA preparation completed outside the arena lifetime')
    overlap = max(0, min(end, prep_end) - max(begin, prep_begin))
    require(prep_end <= begin if mode == 'serial' else overlap > 0, 'the measured schedule did not execute')
    return dict(load_s=load_s, read_ns=[begin, end], joined_ns=done,
                preparation_ns=[prep_begin, prep_end], overlap_ns=overlap)


def after(outcome, row, plan):
    reference.after_execution(outcome, row, plan)
    config = bank.previous.read(Path(plan['root']) / 'config.json')
    timing = loader_intervals(Path(config['log']).read_text(), plan['arm'])
    launch = outcome['benchmark_launch_monotonic_ns']
    ready_upper = launch + round(outcome['startup']['launch_to_ready_s'][1] * 1e9)
    require(launch < timing['read_ns'][0] < timing['joined_ns'] <= ready_upper,
            'the arena intervals do not fit inside startup')
    outcome['arena_startup'] = timing


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(
        p['complete'] and p['passed'] and p['clean_speed'] and p['ownership_closed'] and not p['fresh_faults']
        and p['native_exit_code'] == 0 for p in processes)
        and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER),
        'require nine independently closed clean processes')

    def clocks(process):
        first, warm = process['samples']
        return dict(launch=process['launch_to_first_output_s'], pp=first['prompt_ms'], ttft=first['ttft_s'],
                    warm_pp=warm['prompt_ms'], warm_ttft=warm['ttft_s'], load=process['arena_startup']['load_s'])

    comparisons = {}
    for candidate, control in (('serial', 'none'), ('overlap', 'serial'), ('overlap', 'none')):
        pairs = []
        for i in range(0, len(ORDER), len(MODES)):
            modes = {p['arm']: clocks(p) for p in processes[i:i + len(MODES)]}
            pairs.append({key: value / modes[control][key] for key, value in modes[candidate].items()})
        geom = {key: statistics.geometric_mean(pair[key] for pair in pairs) for key in pairs[0]}
        gain = all(geom[k] < 1 and sum(pair[k] < 1 for pair in pairs) >= 2 for k in ('launch', 'pp', 'ttft'))
        warm = all(geom[k] <= 1.0025 and max(pair[k] for pair in pairs) <= 1.005 for k in ('warm_pp', 'warm_ttft'))
        comparisons[candidate + '_over_' + control] = dict(pairs=pairs, geometric_means=geom, first_gain=gain,
                                                             subsequent_preserved=warm, eligible=gain and warm)
    return dict(comparisons=comparisons, advance=comparisons['overlap_over_none']['eligible'],
                first_1000={mode: [p['samples'][0]['prompt_ms'] <= READ for p in processes if p['arm'] == mode]
                            for mode in MODES}, adopted=False)


def experiment(index=None):
    ctx = basis.core.source.device.load_module('qsa_jit_startup_speed', reference.__file__)
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.PLAN = KEY, ROOT, THIS, PLAN
    ctx.READ, ctx.RUNS, ctx.ORDER = READ, RUNS, ORDER
    ctx.baseline, ctx.environment, ctx.benchmark_command = baseline, environment, workload.command
    ctx.request_route, ctx.decision, ctx.PAIRED_ENV_SELECTOR = route, decision, SELECTOR
    inherited_pins = ctx.pins

    def pins(revision):
        values = inherited_pins(revision)
        readers = (build.THIS, build.retained.THIS, checked.THIS, host.THIS, workload.THIS, startup.THIS, startup.speed.THIS,
                   startup.speed.seeded.THIS, startup.speed.seeded.timing.THIS, reference.wait.curve.THIS)
        for name, raw in bank.stage.source.blobs(bank.P, revision, readers):
            require(raw == (bank.P / name).read_bytes(), 'changed startup timing input: ' + name)
            values[name] = bank.sha(bank.P / name)
        return values

    ctx.pins = pins
    return startup.with_startup_clocks(ctx, index, after) if index is not None else ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'host', *map(str, range(len(ORDER)))),
            'select one pinned startup comparison stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build.builder.guards.no_model_owners([])
        ctx = experiment(int(action) if action.isdigit() else None)
        if action == 'prepare':
            ctx.prepare()
        elif action == 'host':
            basis.comparison.host(SimpleNamespace(ROOT=ROOT, current=ctx.current, save=ctx.save,
                                                 environment=ctx.environment))
        else:
            ctx.run(int(action))
