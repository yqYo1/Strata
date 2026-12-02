"""Measure the same-build DFlash2 prefill sweep through bench.sh."""

import json
from pathlib import Path
import re
from statistics import median
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_prefill_sweep_logits as logits
import dflash2_prefill_sweep_resume_logits as resume
import dflash2_prefill_sweep_stop as stop
import dflash2_primary_prefill_speed as primary

restored = stop.restored
sweep, bank, basis, require = restored.sweep, restored.bank, restored.basis, restored.require
generation, clock = primary.generation, primary.clock
capacity = logits.capacity
KEY = 'dflash2_prefill_sweep_speed_v1'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('copy', 'split', 'split', 'copy', 'split', 'copy', 'copy', 'split')
READ, RUNS = 253919, 3
WORKLOAD = 'dflash2_prefill_sweep_253919_v1'
WIRES = (
    '6514f40404e35f92ada9c2a6ba10780c716a81117ed927b3ffe5b047127104a2',
    '3ebbc0676aea45587e108b9c61492eb5313caf3cb13140b135ed54b71acf27b6',
    'f63ab7df77d7f266412aab9028ee4f737ed441950f0df814ac7d34dd78d9bab2',
)
SPLIT_ROWS = tuple(rows for _, rows in restored.CASES)
REQUEST_FOOTER = re.compile(rb'^strata serve: prompt %d tokens = 0 reused \+ %d read in [^\n]+\n' % (READ, READ), re.M)
COPY_FOOTER = re.compile(rb'^strata serve: SYCL_EXPERT_COPY [^\n]+\n', re.M)
POLICY = dict(order=list(ORDER), inputs=READ, requests_per_process=RUNS, request_sha256=list(WIRES),
    scope='Four same-binary counterbalanced pairs. The residual sweep flag alone changes at exec. '
          'Use three exact thinking-on requests with a 24-token output cap, clean native counters and no trace.',
    work='Check ordinary host spill or three complete GPU residual passes, effective MoE mode 10, '
         'copy writer, KV coverage and DFlash2/decode footer in each timed request. '
         'Verify each live count-constructed wire hash at its journal start before inference.',
    statistic='Compare the median of requests two and three within each process. '
              'Require a median paired time ratio below one and a gain in at least three pairs.',
    limits='Report first use, warmed PP, client TTFT and each pair. No clean speed inference from traced runs. '
           'Sustained decode, agent and task qualification precede selection.',
    stop='Stop on incorrect route or work, changed inputs, unsafe runtime, failed ownership or a new Xe fault.')


def closed(row):
    return row['stage'] == 'closed' and row['passed'] and row['complete'] and row['ownership_closed'] and not row['active']


def baseline():
    live = restored.experiment()
    restore = bank.previous.read(live.ROOT / 'record.json')
    require(closed(restore), 'complete live RESTORE on both schedules first')
    live.current(restore)
    normal, split = (restore['outcomes'][arm] for arm in ('near-copy', 'near-split'))
    require(all(x['passed'] and not x['fresh_faults'] and x['restored_tokens'] == READ for x in (normal, split)),
            'near-capacity serving admission is incomplete')
    continuation = bank.previous.read(resume.ROOT / 'record.json')
    require(closed(continuation) and continuation == basis.validation.committed(bank.RESULT, (resume.KEY,))
            and tuple(continuation['outcomes']) == tuple(resume.ARMS)
            and all(continuation['plan'][k] == restore[k]
                    for k in ('native_source_commit', 'native_build_sha256', 'binary')),
            'complete the same-build active and restored continuation diagnostics first')
    cancelled = basis.validation.committed(bank.RESULT, (stop.KEY,))
    precision = basis.validation.committed(bank.RESULT, (logits.KEY,))
    native = bank.previous.read(sweep.sweep.ROOT / 'record.json')
    require(all(map(closed, (cancelled, precision))) and
            all(x['plan']['native_build_sha256'] == restore['native_build_sha256'] for x in (cancelled, precision))
            and cancelled['plan']['binary'] == restore['binary'] == native['binaries']['strata']
            and precision['plan']['binary'] == native['binaries']['strata_full_context_diagnostic']
            and cancelled['outcome']['trace']['between_passes']
            and cancelled['outcome']['trace']['retry_state_match']
            and all(all(precision['outcomes'][arm]['bridge'].values()) for arm in ('ordinary-mode2', 'split-mode10')),
            'exact-build STOP/retry and final-slot diagnostic bridges required')
    reference = bank.previous.read(primary.checks.MEASURED)
    historical = bank.previous.historic(primary.checks.primary.PREFILL, 'dflash2_snapshot_direct_prefill_v1')
    require(closed(reference) and basis.compact(reference) == historical,
            'recover the exact served benchmark template and frontend')
    inputs = ('boot', 'driver', 'environment_template', 'native_validation_probe', 'model_assets',
              'runtime_manifest', 'python_selected', 'ordinary_control')
    require(all(reference[k] == restore[k] for k in inputs)
            and reference['dflash2_assets'] == restore['drafter_assets'], 'retained serving runtime or weights differ')
    return dict({k: restore[k] for k in (*inputs, 'binary', 'native_source_commit', 'native_build_sha256')},
                configuration=dict(restore['configuration'], cwd=str(bank.P),
                                   exe=str(bank.P / 'tools/sycl/engine_once.py')),
                template=reference['template'], python_contract=reference['python_contract'],
                validated_dflash2_args=restore['draft_arguments'], dflash2_assets=restore['drafter_assets'],
                restore_sha256=bank.signature(live.compact(restore)),
                stop_sha256=bank.signature(cancelled), logits_sha256=bank.signature(precision),
                resume_sha256=bank.signature(continuation))


def environment(row, plan):
    env = generation.sync_environment(row, dict(root=plan['root'], index=0))
    env.update({sweep.SELECTOR: str(int(plan['arm'] == 'split')), stop.restore.SELECTOR: '0',
                'STRATA_SYCL_PREFILL_KEEP_KV_STAGE': '1'})
    require(env['STRATA_SYCL_PREFILL_MOE_WINDOW'] == '10'
            and env['STRATA_SYCL_PREFILL_EXPERT_BANK_SLOTS'] == '384'
            and env['STRATA_SYCL_CACHE_SCRATCH_LEASE'] == '1'
            and env['STRATA_SYCL_PREFILL_MIXED_SCRATCH'] == '1'
            and env['STRATA_SYCL_PREFILL_MOE_SPLIT_ACCUMULATOR'] == '1'
            and all(env.get(k, '0') == '0' for k in ('STRATA_PREFILL_LAYER_MAJOR_PROFILE',
                    'STRATA_SYCL_PREFILL_COMMAND_PROFILE', 'STRATA_SYCL_CACHE_LOAN_AUDIT', sweep.AUDIT))
            and not any(k in env for k in ('STRATA_TRACE', 'STRATA_STATE_HASH', 'STRATA_SNAPSHOT_VERIFY', logits.DUMP)),
            'timed launch must use the qualified quiet serving route')
    return env


def command(plan):
    root = Path(plan['root'])
    return ['/bin/sh', str(bank.P / 'bench.sh'), '--config', str(root / 'config.json'), '--port', str(plan['port']),
            '--prefill-exact-tokens', str(READ), '--think', '--runs', str(RUNS), '--profile-request-gates',
            '--workload-id', WORKLOAD, '--fail-fast-engine-error',
            '--ready-timeout', '600', '--out', str(root / 'bench')]


def configuration(row, plan):
    source_args = list(row['configuration']['args'])
    profile = source_args.index('--expert-profile') + 1
    source_args[profile] = str(bank.P / 'data/expert-profile.bin')
    source = dict(row['configuration'], args=source_args)
    cfg = generation.configuration(dict(row, configuration=source), plan)
    args = cfg['args']
    for flag, value in (('--prompt-cache', '0'), ('--conversation-cache-mib', '0'), ('--max-context', '262144'),
                        ('--prefill', '8192'), ('--kv-resident', '20480'), ('--expert-cache', '1256'),
                        ('--spec', '4'), ('--pcie-frac', '0'), ('--adapt-swaps', '0')):
        require(args.count(flag) == 1 and args[args.index(flag) + 1] == value, 'fixed serving setting differs: ' + flag)
    return cfg


def clean_kv(frame, start, rows):
    reader = sweep.physical.kv
    positions = range(start, start + rows, capacity.CHUNK)
    expected = []
    for layer in range(3, 48, 4):
        loaded, kept, _ = reader.expected_prefix(positions, layer, reuse=layer not in sweep.physical.TAPPED_QSA_LAYERS)
        if loaded or kept:
            expected.append((layer, loaded, kept))
    receipts = [line for line in frame.splitlines() if line.startswith('strata prefill KV stage:')]
    fields = [reader.STAGE.fullmatch(line) for line in receipts]
    require(all(fields) and [tuple(map(int, field.groups())) for field in fields] == expected,
            'quiet KV counters do not cover this absolute pass')
    return dict(reload_pages=sum(v[1] for v in expected), reuse_pages=sum(v[2] for v in expected))


def request_route(text, plan):
    footer = clock.footer
    request = tuple(map(int, capacity.one(text, footer.HEADER, 'native request footer')))
    require(request[:3] == (READ, 0, READ), 'actual timed prefill extent changed')
    offered, accepted = request[5], request[4]
    require(1 <= request[3] <= 24 and 0 <= accepted <= offered, 'invalid first-output/decode work')
    copies = tuple(map(int, capacity.one(text, footer.COPY, 'decode expert footer')))
    require(copies[:6] == (0,) * 6 and 0 < copies[6] <= copies[7], 'decode copy/CPU placement changed')
    tap_rows, tap_bytes = map(int, capacity.one(text,
        r'^strata DFlash2: eager, prompt_tail_rows=(\d+) cold_prefix=0 vram_bytes=([1-9]\d*)$', 'DFlash2 target ingest'))
    require(tap_rows == 2046, 'wrong cached draft window')
    split = plan['arm'] == 'split'
    extents = SPLIT_ROWS if split else (READ - 1,)
    require(sum(extents) + 1 == READ, 'prefill passes did not reach the final anchor')
    return dict(passes=prefill_passes(text, split, extents), dflash2_vram_bytes=tap_bytes,
                native_request=list(request), decode_cpu=list(copies[6:]))


def prefill_passes(text, split, extents):
    # The admission and completed store are regular native footers and still
    # execute without STRATA_TRACE, device timing or extra synchronization.
    prefix, *frames = re.split(r'(?m)(?=^strata MoE split admission:)', text)
    require('strata prefill: layer-major candidate,' not in prefix and len(frames) == len(extents),
            'unexpected number of actual prefill passes')
    passes, start = [], 0
    for frame, rows in zip(frames, extents, strict=True):
        active, admitted_rows, prefill_slots = map(int, capacity.one(frame,
            r'^strata MoE split admission: active=([01]) rows=(\d+) primary_rows=\d+ tail_payload_bytes=\d+ '
            r'extra_allocation_bytes=\d+ prefill_slots=(\d+) max_single_allocation_bytes=\d+ decode_changed=0$',
            'split accumulator admission'))
        store = stop.restore.require_store(frame, {'direct': False}, {'read': rows + 1})
        requested, slots, staged, slab, device, gpu_rows, limit = map(int,
            capacity.one(frame, logits.BANK, 'private prefill expert bank'))
        accumulator = split and rows == SPLIT_ROWS[0]
        expected_slots = (128 if accumulator else 384) if split else 512
        require(admitted_rows == rows and active == int(accumulator) and store['window_mode'] == 10
                and store['gpu_rows'] == gpu_rows and slots == prefill_slots == expected_slots
                and requested == 384 and staged == int(split) and slab == 512 * 2662400
                and device == slots * 2662400 <= limit and (gpu_rows == rows if split else 0 < gpu_rows < rows),
                'unexpected residual, bank or accumulator route')
        drains = re.findall(r'^strata MoE expert bank complete: uploads=(\d+) requested_H2D_bytes=(\d+) '
                            r'permanent_hits=\d+ permanent_slots=\d+ total_slots=(\d+) final_drain=checked$', frame, re.M)
        require(len(drains) == staged, 'staged upload completion missing or unexpected')
        upload = None
        if staged:
            jobs, h2d, drained_slots = map(int, drains[0])
            require(jobs > 0 and h2d > 0 and drained_slots == slots, 'invalid staged expert uploads')
            upload = dict(requested_H2D_bytes=h2d, uploads=jobs)
        passes.append(dict(start=start, rows=rows, slots=slots, placement=store,
                           kv=clean_kv(frame, start, rows), staged_upload=upload))
        start += rows
    return passes


def check_pending_wire(root, request, expected):
    logs = list((Path(root) / 'bench').glob('*/requests.jsonl'))
    require(len(logs) == 1, 'need the owned request journal before inference')
    journal = basis.comparison.shared.client.verify_request_journal(logs[0].parent)
    pending = journal['pending']
    require(journal['valid'] and not journal['complete'] and not journal['failed_gates']
            and len(pending) == 1 and journal['pending_gates'] == pending,
            'invalid or unexpected pending request')
    entry, = pending
    require((entry['phase'], entry['run'], entry['turn'], entry['request_sha256'])
            == ('prefill-only', request, None, expected), 'live prefill body differs from the pinned input')


def wait_copy_footer(path, start):
    # Native DONE can end SSE before the expert-copy line reaches stderr.
    # Wait at the paused client boundary after both request clocks stop.
    deadline = time.monotonic() + 5
    with path.open('rb') as stream:
        stream.seek(start)
        raw = stream.read()
        while True:
            request = REQUEST_FOOTER.search(raw)
            if request is not None and COPY_FOOTER.search(raw, request.end()):
                return
            require(time.monotonic() < deadline, 'native expert-copy footer deadline before continue')
            time.sleep(.01)
            raw += stream.read()


def after_execution(outcome, _row, plan):
    require(outcome['clean_speed'] and outcome['request_routes_checked_before_continue'] == RUNS
            and outcome['request_bodies_checked_before_submit'] == RUNS,
            'every timed request must pass the pinned input and quiet route gates')
    for route, sample in zip(outcome['routes'], outcome['samples'], strict=True):
        require(route['native_request'] == [READ, 0, READ, sample['generated_tokens'],
                    sample['drafts_accepted'], sample['drafts_offered']], 'native and client work differ')
    outcome['arm'] = plan['arm']


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(p['passed'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER),
            'need eight independent, completed processes')
    metrics = []
    for process in processes:
        first, *warm = process['samples']
        metrics.append(dict(arm=process['arm'], first_ms=first['prompt_ms'], first_ttft_s=first['ttft_s'],
                            warm_ms=median(s['prompt_ms'] for s in warm), warm_ttft_s=median(s['ttft_s'] for s in warm)))
    ratios = []
    for a, b in zip(metrics[::2], metrics[1::2], strict=True):
        copy, split = (a, b) if a['arm'] == 'copy' else (b, a)
        ratios.append({k: split[k] / copy[k] for k in ('first_ms', 'first_ttft_s', 'warm_ms', 'warm_ttft_s')})
    warm = [p['warm_ms'] for p in ratios]
    return dict(process_metrics=metrics, split_over_copy=ratios,
                median_warm_ratio=median(warm), wins=sum(x < 1 for x in warm),
                warm_pp_tps={arm: median(1000 * READ / p['warm_ms'] for p in metrics if p['arm'] == arm)
                             for arm in ('copy', 'split')},
                prefill_screen_passed=median(warm) < 1 and sum(x < 1 for x in warm) >= 3, adopted=False)


def experiment():
    ctx = clock.experiment()
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.protocol = baseline, POLICY
    ctx.configuration, ctx.command, ctx.environment = configuration, command, environment
    ctx.pins = sweep.adapters.pin_reader(ctx.pins, (THIS, restored.THIS, stop.THIS, logits.THIS, resume.THIS,
                                                   primary.THIS, generation.THIS, 'data/expert-profile.bin',
                                                   'bench.sh', 'tools/strata_bench.py', 'tools/prefill_scaling_bench.py'))
    previous_save, previous_current = ctx.save, ctx.current

    def save(row):
        if row['stage'] == 'prepared':
            row['request_hashes'] = {str(READ): list(WIRES)}
            for plan in row['plans']:
                plan.update(read=READ, heads=1)
        previous_save(row)

    def current(row):
        common = []
        for plan in row['plans']:
            require((plan['read'], plan['heads']) == (READ, 1), 'unexpected benchmark extent')
            env = environment(row, plan)
            require(env.pop(sweep.SELECTOR) == str(int(plan['arm'] == 'split')), 'unexpected sweep selector')
            common.append(json.dumps(dict(environment=env, configuration=configuration(row, plan)), sort_keys=True)
                          .replace(plan['root'], '<process>'))
        require(len(common) == len(ORDER) and all(launch == common[0] for launch in common),
                'another launch setting changes between schedules')
        require(row['request_hashes'] == {str(READ): list(WIRES)} and all(
            tuple(s['request_sha256'] for s in p['samples']) == WIRES for p in row['processes']),
            'pinned request history changed')
        return previous_current(row)

    def run(index):
        runner = basis.core.source.device.load_module('sweep_timing', basis.comparison.__file__)
        row = bank.previous.read(ROOT / 'record.json')
        run_root = row['plans'][index]['root']
        native_log = Path(run_root) / 'engine.stderr'
        request_start = None
        models = runner.shared.models
        runner.shared = SimpleNamespace(**vars(runner.shared))

        def model_pins(config, assets, full=False):
            models.model_pins(row['configuration'], assets, full=full)
            for flag in ('--draft-model', '--mtp-draft-vocab'):
                path = config['args'][config['args'].index(flag) + 1]
                require(bank.sha(path) == row['dflash2_assets'][path], 'selected DFlash2 asset changed')

        def validate_model(text, _plan):
            require(text.count('strata native head DPAS: ready=1 columns=4 layout=canonical') == 1
                    and not re.search(r'(?m)^strata mtp: .*loaded|strata loan audit:|strata DFlash2 tap payload:', text),
                    'unexpected decode head, drafter or observer')

        def observe_gate(outcome, request, stage, _timestamp):
            nonlocal request_start
            if stage == 'begin':
                check_pending_wire(run_root, request, WIRES[request])
                request_start = native_log.stat().st_size
                outcome['request_bodies_checked_before_submit'] = request + 1
            else:
                require(request_start is not None, 'missing request log boundary')
                wait_copy_footer(native_log, request_start)
                request_start = None

        runner.shared.models = SimpleNamespace(model_pins=model_pins)
        runner.fingerprint = bank.signature
        policy = SimpleNamespace(ROOT=ROOT, ORDER=[(READ, 1)] * len(ORDER), RUNS=RUNS, current=current,
            native_context=lambda row, _: row, environment=environment, save=save, request_route=request_route,
            after_execution=after_execution, validate_model_text=validate_model, observe_gate=observe_gate, decision=decision)
        runner.run(index, policy)

    ctx.save, ctx.current, ctx.run = save, current, run
    return ctx


if __name__ == '__main__':
    clock.main(experiment())
