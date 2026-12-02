"""Compare Xe client residency after the two pinned DFlash2 warmup histories."""

import json
from pathlib import Path
import re
import select
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import dflash2_prefill_mode16_input_speed as speed
from sycl import client_resources


bank, basis, require = speed.bank, speed.basis, speed.require
clock, sweep = speed.control.clock, speed.sweep
comparison = basis.comparison
build, shared = comparison.build, comparison.shared
KEY = 'dflash2_prefill_mode16_warmup_memory_v3'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
WORKLOAD_ID = 'dflash2_prefill_mode16_continuation_v1'
ORDER = ('chat', 'standard', 'standard', 'chat')
INPUT_CASE = dict(chat='near-capacity-v1-249857', standard='split-v1-96k')
REQUESTS = (
    ('warm-up/chat', None, 74, 24, '6976dd85c26437117139f185ce0ac4da0ab9d1d4eb576dd2f9e252ae99d63f03'),
    ('calibration', 200, 261, 1, '77ffa70f0e2dfa558e0c0c30c54b547ba623c6c59bfffc30f031eb818ea0e6bf'),
    ('calibration', 800, 907, 1, '9878d4c74c538497155c0c641f0f8fe2547e5ad684fe6d9087c7b8203ddea0fd'),
    ('warm-up/prompt', None, 1068, 8, '5b84cc3b4b6865e9c09a231e6cbe55437847a2c1b684934ece0cf0a3c66c70c7'),
)
PLAN = dict(order=list(ORDER), histories=INPUT_CASE, requests=[list(r) for r in REQUESTS],
            scope='Same retained image, aligned KV and copy input. Run only official warmups. Snapshot the '
                  'owned Xe client at readiness and after each finished request. Record the existing '
                  'native free-memory observations separately. Diagnose residency without speed eligibility.',
            stop='Stop on the first body, route, owner, provider, device, validation or fault mismatch.')
LIMITS = dict(wall=900, cpu=1200, rss_cap=104 << 30, text_cap=8 << 20,
              file_cap=24 << 20, total_cap=80 << 20)
MEMORY_KEYS = ('drm-total-vram0', 'drm-resident-vram0', 'drm-shared-vram0')


def baseline():
    proof = speed.baseline(sweep)
    result = basis.validation.committed(bank.RESULT, (speed.KEY,))
    require(result['complete'] and result['ownership_closed'] and not result['active']
            and result['binary'] == proof['binary'] and result['native_build_sha256'] == proof['native_build_sha256']
            and result['decision']['prefill_screen_passed'], 'close the exact input-reader speed cohort first')
    rejected = {}
    for version, snapshots in ((1, 0), (2, 2)):
        key = f'dflash2_prefill_mode16_warmup_memory_v{version}'
        case = basis.validation.committed(bank.RESULT, (key,))
        require(case['stage'] == 'failed' and not case['active'] and case['binary'] == proof['binary']
                and len(case['processes']) == 1 and len(case['processes'][0]['snapshots']) == snapshots,
                'preserve the prior observer rejection before opening the corrected comparison')
        rejected[key] = bank.signature(case)
    return dict(proof, warmup_speed_reference=bank.signature(result), rejected_observers=rejected)


def command(plan):
    root = Path(plan['root'])
    return ['/bin/sh', str(bank.P / 'bench.sh'), '--config', str(root / 'config.json'),
            '--port', str(plan['port']), '--long-generation-only', '--warmup-only',
            '--long-generation-input-case', INPUT_CASE[plan['arm']], '--think', '--runs', '1',
            '--workload-id', WORKLOAD_ID, '--profile-startup-gate', '--profile-request-gates',
            '--ready-timeout', '600', '--out', str(root / 'bench')]


def environment(row, plan):
    env = speed.control.environment(sweep, row, dict(plan, arm='two-direct'))
    require(env[speed.kv.SELECTOR] == '1', 'fixed KV policy changed')
    return env


def model_pins(row, config, *, full=False):
    shared.models.model_pins(row['configuration'], row['model_assets'], full=full)
    args = config['args']
    for flag in ('--draft-model', '--mtp-draft-vocab'):
        path = args[args.index(flag) + 1]
        require(bank.sha(path) == row['dflash2_assets'][path], 'actual DFlash2 asset changed')


def client_snapshot(target, pci):
    data = client_resources.snapshot(target, pci)
    require(len(data['clients']) == 1, 'expected one owned Xe client')
    client, = data['clients']
    memory = {name: client['memory_bytes'][name] for name in MEMORY_KEYS}
    require(0 <= memory[MEMORY_KEYS[1]] <= memory[MEMORY_KEYS[0]] and
            0 <= memory[MEMORY_KEYS[2]] <= memory[MEMORY_KEYS[0]], 'inconsistent Xe memory counters')
    return dict(client_id=client['client_id'], memory_bytes=memory,
                monotonic_ns=data['end_monotonic_ns'])


def request_memory(text, read, generated):
    header, = re.findall(clock.footer.HEADER, text, re.M)
    counts = list(map(int, header))
    require(counts[:4] == [read, 0, read, generated], 'native warmup work differs')
    drafts, = re.findall(r'^strata DFlash2: eager, prompt_tail_rows=(\d+) cold_prefix=0 vram_bytes=(\d+)$',
                         text, re.M)
    require(int(drafts[0]) == read - 1 and int(drafts[1]) > 0, 'unexpected DFlash2 warmup route')
    captured = [float(v) for v in re.findall(r'^strata verify: capture [^\n]*, free VRAM ([0-9.]+) MiB$',
                                            text, re.M)]
    return dict(read_tokens=read, generated_tokens=generated, drafts_accepted=counts[4],
                drafts_offered=counts[5], capture_free_mib=captured[-1] if captured else None,
                drafter_bytes=int(drafts[1]))


def gate(io, stage, phase, run):
    prefix = 'STRATA_PROFILE_GATE '
    while not (line := io.line(600)).startswith(prefix):
        pass
    require(json.loads(line.removeprefix(prefix)) == dict(stage=stage, phase=phase, run=run),
            'unexpected official warmup gate')


def journal(root):
    path, = (root / 'bench').glob('*/requests.jsonl')
    require(0 < path.stat().st_size <= 256 << 10, 'unbounded warmup journal')
    return [json.loads(line) for line in path.read_text().splitlines()]


def decision(processes):
    def resident(p, index):
        return processes[p]['snapshots'][index]['memory_bytes'][MEMORY_KEYS[1]]
    paired = [
        resident(standard, -1) - resident(standard, 0) - resident(chat, -1) + resident(chat, 0)
        for chat, standard in ((0, 1), (3, 2))
    ]
    return dict(paired_residency_delta_bytes=paired,
                repeated_increase=all(n > 0 for n in paired), clean_speed_qualified=False)


def run(ctx, index):
    row = bank.previous.read(ctx.ROOT / 'record.json')
    providers, manifest = ctx.current(row)
    require(row['host_passed'] and row['ownership_closed'] and not row['active']
            and row['stage'] in ('ready', 'running') and len(row['processes']) == index,
            'fresh stage after committed successful arms only')
    plan = row['plans'][index]
    root, env = Path(plan['root']), ctx.environment(row, plan)
    pci = client_resources.canonical_pci(Path(row['driver']['pci']).name)
    require(not (root / 'execution.json').exists(), 'inspect the prior attempt')
    cfg = ctx.configuration(row, plan)
    model_pins(row, cfg)
    cursor = next(line.removeprefix('-- cursor: ') for line in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'],
        text=True, timeout=15).splitlines() if line.startswith('-- cursor: '))
    chat_only = ctx.history(plan) == 'chat'
    requests = REQUESTS[:1] if chat_only else REQUESTS
    outcome = dict(index=index, arm=plan['arm'], complete=False, snapshots=[], native_requests=[])
    native_log = root / 'engine.stderr'

    def persist():
        bank.stage.write(root / 'execution.json', dict(outcome, active=bool(owner.active), commands=owner.commands))

    def interact(io, entry):
        gate(io, 'ready', 'startup', -1)
        target = clock.suite.official.native_live(root, plan, row, env, dict(runtime_files=providers), manifest, entry)
        outcome['native_identity'] = target
        ready, = re.findall(r'^strata serve: (\d+) MiB of VRAM free with everything loaded$',
                            native_log.read_text(), re.M)
        outcome['ready_free_mib'] = int(ready)
        outcome['snapshots'].append(client_snapshot(target, pci))
        persist()
        io.send(b'continue\n')
        for phase, request, read, generated, body in requests:
            gate(io, 'begin', phase, request)
            start = journal(root)[-1]
            require(start['kind'] == 'start' and start['phase'] == phase and start['run'] == request
                    and start['request_sha256'] == body, 'warmup request body changed before submit')
            offset = native_log.stat().st_size
            io.send(b'continue\n')
            gate(io, 'end', phase, request)
            text = comparison.read_request_log(native_log, offset, True).decode()
            outcome['native_requests'].append(ctx.request_memory(text, read, generated, plan))
            sample = client_snapshot(target, pci)
            require(sample['client_id'] == outcome['snapshots'][0]['client_id'], 'Xe client changed during warmup')
            outcome['snapshots'].append(sample)
            persist()
            io.send(b'continue\n')
        io.proc.stdin.close()
        deadline = time.monotonic() + 180
        while not io.exit_watch.poll(0) or not io.eof:
            io.poll()
            require(time.monotonic() < deadline, 'warmup teardown deadline')
            if select.select([io.proc.stdout], [], [], .05)[0]:
                io.read()
                io.pending.clear()
        io.exit(1)

    owner = build.supervision.Owner(root / 'owned', persist)
    try:
        entry, _, _ = owner.run('bench', plan['command'], env, bank.P, interaction=interact, **LIMITS)
        require(build.supervision.closed(entry) and entry['exit_code'] == 0,
                entry.get('error', 'official warmup benchmark failed'))
        result_path, = (root / 'bench').glob('*/results.json')
        result = bank.previous.read(result_path)
        require(result['complete'] and result['params']['mode'] == 'warmup-only' and not result['qualified']
                and 'long_generation' not in result['results'] and not result['results']['failures'],
                'unexpected official result scope')
        audit = shared.client.verify_request_journal(result_path.parent)
        require(audit['valid'] and audit['complete'] and not audit['pending'], 'warmup journal incomplete')
        events = [v for v in journal(root) if v['kind'] in ('start', 'result')]
        evidence = shared.gen.warmup_reconciliation(events, (), chat_only=chat_only)
        require(evidence['request_sha256'] == [r[4] for r in requests], 'closed request body differs')
        for event, native in zip(events[1::2], outcome['native_requests'], strict=True):
            sample = event['sample']
            require(sample['stream_complete'] and sample['reused_tokens'] == 0 and all(
                sample[k] == native[k] for k in ('read_tokens', 'generated_tokens', 'drafts_accepted', 'drafts_offered')),
                'warmup journal and native work differ')
        end = shared.gen.native_end(root, row, dict(config=cfg), row['boot'], entry['pid'])
        require(end['native'] == outcome['native_identity'], 'native closed with a different identity')
        comparison.require_quiet_validation(root)
        log = native_log.read_text()
        proof = shared.runtime.validation.preload_evidence(log, end['native']['pid'])
        require(proof['loader'] == row['native_validation_probe']['loader']['path']
                and not re.search(r'UR_RESULT_ERROR_|ZE_RESULT_ERROR_|terminate called|teardown uncertain', log),
                'unexpected runtime validation')
        model_pins(row, cfg, full=index == len(ctx.ORDER) - 1)
        ctx.current(row)
        outcome.update(complete=True, host_probe_accepted=True, native_exit_code=0, evidence=evidence)
    except BaseException as error:
        outcome.update(error=repr(error), complete=False, host_probe_accepted=False)
    finally:
        shared.runtime.validation.finish(outcome, owner, cursor, row['boot'])
        outcome['passed'] = bool(outcome.get('passed') and outcome['complete'] and outcome['driver_after'] == row['driver'])
        persist()
        row['processes'].append(outcome)
        done = outcome['passed'] and len(row['processes']) == len(ctx.ORDER)
        row.update(stage='closed' if done else 'running' if outcome['passed'] else 'failed',
                   ownership_closed=outcome['ownership_closed'], active=bool(owner.active), passed=done, complete=done)
        if done:
            row['decision'] = ctx.decide(row['processes'])
        ctx.save(row)
    print(json.dumps({k: outcome.get(k) for k in ('index', 'arm', 'passed', 'fresh_faults', 'error')}), flush=True)
    require(outcome['passed'], 'warmup observation failed')


def experiment():
    ctx = clock.experiment()
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.budgets, ctx.protocol, ctx.baseline = LIMITS, PLAN, baseline
    ctx.configuration, ctx.environment, ctx.command = sweep.configuration, environment, command
    ctx.history = lambda plan: plan['arm']
    ctx.request_memory = lambda text, read, generated, _: request_memory(text, read, generated)
    ctx.decide = decision
    ctx.pins = sweep.sweep.adapters.pin_reader(speed.experiment().pins,
        (THIS, 'bench/sycl/client_resources.py', 'tools/test_strata_bench.py'))
    ctx.run = lambda index: run(ctx, index)
    return ctx


if __name__ == '__main__':
    clock.main(experiment())
