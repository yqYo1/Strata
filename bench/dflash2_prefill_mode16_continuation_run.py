"""Run a counted DFlash2 continuation with independently pinned frontend source."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_prefill_tap_kv_speed as timing
import dflash2_prefill_sweep_speed as sweep
from build_engine import blobs


bank, basis, require = timing.bank, timing.basis, timing.require
clock = timing.control.clock
KEY = 'dflash2_prefill_mode16_continuation_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
WORKLOAD = 'regular-code'
CLIENT_CHECK = 'bench/dflash2_prefill_mode16_continuation.py'
LIVE_CHECK = 'tools/sycl/qualify_qsa_k_model.py'
HOST_CHECK = 'tools/sycl/compare_official_prefill.py'
WORKLOAD_ID = 'dflash2_prefill_mode16_continuation_v1'
PLAN = dict(order=['selected-kv'], context=262144, read=249857, maximum_output=11520,
    workload=WORKLOAD, input_case='near-capacity-v1-249857',
    scope='One same-native process, official warmups and one thinking-enabled counted code request.',
    gate='Check committed frontend/engine inputs, actual two-pass geometry, DFlash2 ingest and expert placement. '
         'Require >=1024 generated tokens with thinking and a visible answer. Assess the observed draft rate.',
    stop='Stop on the first failed input, workload, runtime, route, ownership, validation or Xe fault gate.')


def frontend_pins(frontend, revision):
    git = basis.validation.git
    require(re.fullmatch(r'[0-9a-f]{40}', revision)
            and git('-C', str(frontend), 'rev-parse', 'HEAD').decode().strip() == revision
            and git('-C', str(frontend), 'rev-parse', '--show-toplevel').decode().strip() == str(frontend)
            and frontend != bank.P and not os.access(frontend / '.venv/bin/python', os.X_OK),
            'use the distinct pinned frontend checkout and the measured Python interpreter')
    source = clock.suite.gen.benchmark_pins(revision, match_worktree=False)
    extra = git('ls-tree', '-r', '--name-only', revision, '--', 'bench', 'strata_control').decode().splitlines()
    for name, data in blobs(bank.P, revision, [name for name in extra if name.endswith('.py')]):
        source[name] = hashlib.sha256(data).hexdigest()
    require(all(name in source for name in (CLIENT_CHECK, LIVE_CHECK, HOST_CHECK, 'bench.sh')),
            'frontend verifier source is missing')
    for name, sha in source.items():
        path = frontend / name
        require(path.resolve() == path and bank.sha(path) == sha, 'changed frontend input: ' + name)
    return dict(root=str(frontend), revision=revision, sources=source)


def baseline(frontend, revision):
    proof = timing.baseline(sweep)
    receipt = basis.validation.committed(bank.RESULT, (timing.KEY,))
    require(sweep.closed(receipt) and receipt['binary'] == proof['binary']
            and receipt['native_build_sha256'] == proof['native_build_sha256']
            and receipt['decision'] == timing.decision(receipt['processes']),
            'finish the exact typed-tap comparison before selecting the continuation policy')
    return dict(proof, frontend=frontend_pins(frontend, revision),
                timing_result_sha256=bank.signature(receipt),
                kv_policy='taps' if receipt['decision']['prefill_screen_passed'] else 'aligned')


def command(frontend, plan):
    root = Path(plan['root'])
    return ['/bin/sh', str(frontend / 'bench.sh'), '--config', str(root / 'config.json'), '--port', str(plan['port']),
            '--long-generation-only', '--long-generation-input-case', PLAN['input_case'],
            '--long-generation-workload', WORKLOAD, '--long-generation-max-tokens', str(PLAN['maximum_output']),
            '--think', '--runs', '1', '--workload-id', WORKLOAD_ID, '--fail-fast-engine-error',
            '--ready-timeout', '600', '--out', str(root / 'bench')]


def environment(row, plan):
    env = timing.control.environment(sweep, row, dict(plan, arm='two-direct'))
    require(env[timing.SELECTOR] == '1', 'original aligned KV policy changed')
    if row['kv_policy'] == 'taps':
        env[timing.SELECTOR] = 'dflash2-taps'
    return env


def decision(processes):
    process, = processes
    require(process['passed'] and process['complete'] and process['ownership_closed']
            and process['native_exit_code'] == 0 and not process['fresh_faults'], 'clean continuation closure required')
    sample, = [s for s in process['evidence']['samples'] if s.get('workload') == WORKLOAD]
    return dict(prefill_tps=sample['prompt_tps'], ttft_s=sample['ttft_s'],
                decode_tps=process['evidence']['decode_rates'][WORKLOAD], generated=sample['generated_tokens'],
                draft_acceptance=sample['acceptance_rate'], sustained_route_passed=True, adopted=False)


def experiment(frontend, revision):
    ctx = clock.experiment()
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, tuple(PLAN['order'])
    ctx.WORKLOAD_ID, ctx.protocol = WORKLOAD_ID, PLAN
    ctx.configuration, ctx.environment = sweep.configuration, environment
    ctx.baseline = lambda: baseline(frontend, revision)
    ctx.command = lambda plan: command(frontend, plan)
    original_compact = ctx.compact
    base_pins = timing.experiment().pins
    loader = basis.core.source.device.load_module

    def pins(source_revision):
        values = base_pins(source_revision)
        path = bank.P / THIS
        require(path.read_bytes() == basis.validation.git('show', source_revision + ':' + THIS),
                'commit the exact continuation controller first')
        values[THIS] = bank.sha(path)
        return values

    def compact(row):
        result = original_compact(row)
        front = dict(row['frontend'])
        sources = front.pop('sources')
        result['frontend'] = dict(front, source_files=len(sources), sources_sha256=bank.signature(sources))
        return result

    def save(row):
        bank.stage.write(ROOT / 'record.json', row)
        result = bank.previous.read(bank.RESULT)
        result[KEY] = compact(row)
        bank.stage.write(bank.RESULT, result)

    def read_complete(root, workload_id):
        row = bank.previous.read(ROOT / 'record.json')
        plan, = row['plans']
        raw = subprocess.check_output([row['python_selected']['path'], '-B', str(frontend / CLIENT_CHECK),
            str(root), workload_id, WORKLOAD], cwd=frontend, env=environment(row, plan), timeout=60)
        return json.loads(raw)

    def routes(text, samples, _arm):
        proof = bank.previous.read(ROOT / 'record.json')
        module = loader('near_capacity_continuation_route', frontend / CLIENT_CHECK)
        return module.routes(text, samples, kv_policy=proof['kv_policy'])

    def live(*args):
        module = loader('near_capacity_continuation_live', frontend / LIVE_CHECK)
        return module.native_live(*args, benchmark_script=frontend / 'tools/strata_bench.py')

    ctx.official = SimpleNamespace(**vars(ctx.official))
    ctx.official.native_live = live
    ctx.pins, ctx.compact, ctx.save, ctx.routes = pins, compact, save, routes
    ctx.evidence_reader = SimpleNamespace(read_complete_suite=read_complete, decide=decision)
    return ctx


if __name__ == '__main__':
    action, checkout, pin = sys.argv[1:]
    frontend = Path(checkout).resolve(strict=True)
    ctx = experiment(frontend, pin)
    if action == 'host':
        require(sys.executable == basis.reference.model.PYTHON, 'use the pinned interpreter')
        with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            bank.builder.guards.no_model_owners([])
            frontend_pins(frontend, pin)
            helper = basis.core.source.device.load_module('near_capacity_continuation_host', frontend / HOST_CHECK)
            helper.host(ctx, frontend=frontend)
    else:
        sys.argv[1:] = [action]
        clock.main(ctx)
