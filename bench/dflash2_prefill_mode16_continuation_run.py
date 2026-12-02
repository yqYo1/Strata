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
KEY = 'dflash2_prefill_mode16_continuation_v2'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
WORKLOAD = 'regular-code'
TOKENIZER_FILES = ('vocab.json', 'merges.txt', 'token_type.json', 'tokenizer.json', 'chat_template.jinja')
CLIENT_CHECK = 'bench/dflash2_prefill_mode16_continuation.py'
LIVE_CHECK = 'tools/sycl/qualify_qsa_k_model.py'
HOST_CHECK = 'tools/sycl/compare_official_prefill.py'
WORKLOAD_ID = 'dflash2_prefill_mode16_continuation_v1'
FAILED_KV_TIMING = 'a7a24f083b81dad788d06e1d4fa7b1d2ec005266'
FAILED_WARMUP_TRIAL = 'fa4214a06ff486a7f063115d831ef58855d79190'
PREVIOUS_KEY = 'dflash2_prefill_mode16_continuation_v1'
PLAN = dict(order=['selected-kv'], context=262144, read=249857, maximum_output=11520,
    workload=WORKLOAD, input_case='near-capacity-v1-249857', kv_policy='aligned', warmup='chat-only',
    scope='One same-native process with the successful aligned KV control, one short chat warmup and one '
          'thinking-enabled counted code request. Preserve the standard-warmup admission failure.',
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
    prior = bank.previous.historic(FAILED_WARMUP_TRIAL, PREVIOUS_KEY)
    require(prior == basis.validation.committed(bank.RESULT, (PREVIOUS_KEY,))
            and prior['stage'] == 'failed' and prior['host_passed'] and not prior['active']
            and prior['kv_policy'] == 'aligned' and prior['binary'] == proof['binary']
            and prior['native_build_sha256'] == proof['native_build_sha256'],
            'preserve the earlier aligned pilot that was stopped at admission')
    preflight, = [report for report in prior['host_results'] if report['role'] == 'requests' and report['passed']]
    bodies = {sample['workload']: sample['body_sha256'] for sample in preflight['counted_bodies']}
    receipt = bank.previous.historic(FAILED_KV_TIMING, timing.KEY)
    require(receipt == basis.validation.committed(bank.RESULT, (timing.KEY,))
            and receipt['stage'] == 'failed' and receipt['ownership_closed'] and not receipt['active']
            and receipt['binary'] == proof['binary']
            and receipt['native_build_sha256'] == proof['native_build_sha256']
            and tuple(p['arm'] for p in receipt['plans']) == timing.ORDER
            and [(p['index'], p['passed']) for p in receipt['processes']] == [(0, True), (1, True), (2, False)],
            'recover the exact aligned control and the stopped typed-KV comparison')
    control = receipt['processes'][0]
    require(control['native_exit_code'] == 0 and control['ownership_closed'] and not control['fresh_faults']
            and [s['request_sha256'] for s in control['samples']] == list(sweep.WIRES),
            'the aligned KV baseline did not qualify')
    return dict(proof, frontend=frontend_pins(frontend, revision),
                timing_result_sha256=bank.signature(receipt), kv_policy=PLAN['kv_policy'],
                prior_trial_sha256=bank.signature(prior), prior_body_sha256=bodies)


def command(frontend, plan):
    root = Path(plan['root'])
    return ['/bin/sh', str(frontend / 'bench.sh'), '--config', str(root / 'config.json'), '--port', str(plan['port']),
            '--long-generation-only', '--long-generation-input-case', PLAN['input_case'],
            '--long-generation-workload', WORKLOAD, '--long-generation-max-tokens', str(PLAN['maximum_output']),
            '--think', '--runs', '1', '--workload-id', WORKLOAD_ID, '--fail-fast-engine-error',
            '--ready-timeout', '600', '--out', str(root / 'bench')]


def environment(row, plan):
    env = timing.control.environment(sweep, row, dict(plan, arm='two-direct'))
    require(row['kv_policy'] == 'aligned' and env[timing.SELECTOR] == '1', 'original aligned KV policy changed')
    return env


def host_regressions(frontend, owner, row, env, interpreter):
    tokenizer = Path(row['configuration']['tokenizer'])
    require(tokenizer.name == 'tokenizer', 'the real-pack fixture expects a tokenizer directory')
    pins = {name: row['model_assets'][str(tokenizer / name)]['sha256'] for name in TOKENIZER_FILES}
    token_sha = hashlib.sha256(json.dumps(pins, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    probe_env = dict(env, STRATA_BENCH_REAL_PACK=str(tokenizer.parent), STRATA_BENCH_REAL_PACK_SHA256=token_sha)
    results = []
    suites = (('requests', 'test_strata_bench.py', probe_env), ('evidence', 'test_benchmark_evidence.py', env))
    for role, script, child_env in suites:
        entry, out, _ = owner.run(role, [interpreter, '-B', str(frontend / 'tools' / script)], child_env, frontend,
            wall=300, cpu=240, rss_cap=2 << 30, text_cap=512 << 10, file_cap=2 << 20, total_cap=4 << 20)
        require(clock.suite.OWNER.closed(entry) and entry['exit_code'] == 0, 'frontend regression failed: ' + script)
        result = dict(role=role, passed=True)
        if role == 'requests':
            reports = [json.loads(line.removeprefix('EXACT_REAL_PACK ')) for line in out.read_text().splitlines()
                       if line.startswith('EXACT_REAL_PACK ')]
            counted = [report for report in reports if 'workload' in report]
            require([report['workload'] for report in counted] == ['regular-code', 'varied-prose']
                    and all(report['rendered_input_tokens'] == PLAN['read'] and 0 < report['count_requests'] <= 32
                            and report['native_engine_executed'] is False
                            and re.fullmatch(r'[0-9a-f]{64}', report['body_sha256']) for report in counted),
                    'expected both exact continuation bodies from the real tokenizer fixture')
            require({report['workload']: report['body_sha256'] for report in counted} == row['prior_body_sha256'],
                    'a warmup-only trial must preserve both prior request bodies')
            result.update(tokenizer_sha256=token_sha, counted_bodies=counted)
        results.append(result)
    return results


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
        evidence = json.loads(raw)
        requests, = [report for report in row['host_results'] if report['role'] == 'requests' and report['passed']]
        counted, = [body for body in requests['counted_bodies'] if body['workload'] == WORKLOAD]
        sample, = [s for s in evidence['samples'] if s.get('workload') == WORKLOAD]
        require(sample['request_sha256'] == counted['body_sha256'] and sample['read_tokens'] == counted['rendered_input_tokens'],
                'the timed body differs from the pinned real-tokenizer preflight')
        return evidence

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
            helper.host(ctx, frontend=frontend,
                additional_checks=lambda owner, row, env, python: host_regressions(frontend, owner, row, env, python))
    else:
        sys.argv[1:] = [action]
        clock.main(ctx)
