"""Separate server readiness, health detection and warm-up on the pinned JIT/AOT builds."""

import fcntl
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_seeded_qsa_ordered_aot_speed as speed

bank, basis, require = speed.bank, speed.basis, speed.require
cache = speed.seeded.cache.driver_cache
KEY = 'dflash2_seeded_qsa_startup_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = str(Path(__file__).resolve().relative_to(bank.P))
PRIOR = '49f5c30980eb86fabce3f1b85ebf2cbb7e22b716'
SHORT = 'cache_map_prefill_curve_v7'
SHORT_REV = 'fd07064e107628813a1f33dd91c0dc47d6875812'
READ, RUNS = 1286, 2
ORDER = speed.legacy.ORDER
WARMUP = dict(request_sha256='6976dd85c26437117139f185ce0ac4da0ab9d1d4eb576dd2f9e252ae99d63f03',
              read_tokens=74, reused_tokens=0, generated_tokens=24, drafts_offered=21, drafts_accepted=19)
PLAN = dict(order=list(ORDER), read=READ, requests_per_process=RUNS, prior=PRIOR,
    scope='Reuse both exact native images, one independently copied NEO seed per process and the original '
          '74-input warm-up with thinking. Keep the ordinary three-second health polling. '
          'Two exact 1286-input requests after warm-up verify the exercised route and clean closure.',
    clocks='Record launch before seed copy, bracket the flushed server ready line passively, and record the '
           'bench health return before client setup. Verify common process clocks and matched warm-up work. '
           'Compare counterbalanced paired differences, propagating the ready bracket. '
           'Keep short post-warm-up request timings out of the throughput conclusion.',
    stop='Stop on changed inputs, clocks, work, providers, ownership, validation, or any fresh Xe fault. '
         'Retain the original long-input decision. This diagnostic does not qualify adoption.')


def baseline():
    row = speed.baseline()
    prior = bank.previous.historic(PRIOR, speed.KEY)
    require(speed.build.legacy.retained.closed(prior, 'closed') and len(prior['processes']) == len(ORDER)
            and not prior['decision']['candidate_eligible']
            and all(row[k] == prior[k] for k in ('arms', 'seed', 'fixtures_sha256', 'runtime_manifest')),
            'use the exact two images and donor from the failed launch gate')
    short = bank.previous.historic(SHORT_REV, SHORT)
    require(short['complete'] and short['template'] == row['template'], 'short workload template differs')
    hashes = short['request_hashes'][str(READ)][:RUNS]
    require(len(hashes) == RUNS and len(set(hashes)) == RUNS, 'missing distinct short request identities')
    return dict(row, request_hashes={str(READ): hashes}, startup_prior_sha256=bank.signature(prior))


def command(case):
    args = speed.legacy.reference.command(case)
    args[args.index('--prefill-exact-tokens') + 1] = str(READ)
    args[args.index('--ready-timeout') + 1] = '180'
    return [*args, '--prefill-short-diagnostic']


def route(text, case):
    request, = re.findall(speed.legacy.wait.speed.clock.footer.HEADER, text, re.M)
    work = list(map(int, request))
    require(work[:3] == [case['read'], 0, case['read']]
            and 'strata prefill: layer-major candidate, ' not in text,
            'the short diagnostic must use the decode-oriented prefill route')
    return work


def boottime_offset():
    start = time.monotonic_ns()
    boot = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    end = time.monotonic_ns()
    require(end - start <= 2_000_000, 'boottime conversion sample exceeded 2 ms')
    return boot - end, boot - start


def clocks(ready, offsets, launch, health, interval):
    offset_lo = min(v[0] for v in offsets)
    offset_hi = max(v[1] for v in offsets)
    require(0 <= offset_hi - offset_lo <= 5_000_000, 'boottime offset changed by more than 5 ms')
    origin = ready['server_start_ticks'] * 1_000_000_000 // os.sysconf('SC_CLK_TCK')
    lower = origin + round(ready['lower_s'] * 1e9) - offset_hi - 1
    upper = origin + round(ready['upper_s'] * 1e9) - offset_lo + 1
    begin, output, end = (interval[k] for k in (
        'request_begin_monotonic_ns', 'first_output_monotonic_ns', 'request_end_monotonic_ns'))
    require(0 < launch < lower <= upper and upper - lower <= 500_000_000
            and lower <= health <= begin < output <= end, 'invalid startup/warm-up order or uncertainty')
    # The log is flushed before the server handles HTTP. A late observation of
    # the line can therefore be bounded by the actual successful health return.
    upper = min(upper, health)
    return dict(launch_to_ready_s=[(v - launch) / 1e9 for v in (lower, upper)],
                ready_to_health_s=[(health - v) / 1e9 for v in (upper, lower)],
                health_to_warmup_s=(begin - health) / 1e9, warmup_s=(end - begin) / 1e9,
                launch_to_warmup_end_s=(end - launch) / 1e9)


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER)
            and all(p['complete'] and p['passed'] and p['ownership_closed']
                    and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes),
            'require distinct terminal fault-free native processes')
    pairs = []
    for a, b in zip(processes[::2], processes[1::2], strict=True):
        old, new = (a['startup'], b['startup']) if a['arm'] == 'control' else (b['startup'], a['startup'])
        delta = {k: [new[k][0] - old[k][1], new[k][1] - old[k][0]]
                 for k in ('launch_to_ready_s', 'ready_to_health_s')}
        delta.update({k: new[k] - old[k] for k in (
            'health_to_warmup_s', 'warmup_s', 'launch_to_warmup_end_s')})
        pairs.append(delta)
    return dict(aot_minus_jit_s=pairs, adopted=False, long_gate_unchanged=True)


def with_startup_clocks(ctx, index, validate_requests):
    """Observe readiness and the common warm-up around an unchanged request runner."""
    row = bank.previous.read(ctx.ROOT / 'record.json')
    case = row['plans'][index]
    root = Path(case['root'])
    stopped = threading.Event()
    offset_before = None
    ready_future = None
    initial_gate = ctx.observe_gate
    original_run = ctx.run

    def lifetime(outcome, edge, _):
        nonlocal offset_before, ready_future
        if edge == 'begin':
            outcome['benchmark_launch_monotonic_ns'] = time.monotonic_ns()
            cache.private_copy(Path(row['seed']['path']), root / 'neo', tuple(row['seed']['inventory']))
            offset_before = boottime_offset()
            ready_future = pool.submit(cache.read_ready, case, stopped)

    def gate(outcome, request, edge, raw):
        initial_gate(outcome, request, edge, raw)
        if (request, edge) == (0, 'begin'):
            ready = ready_future.result(timeout=1)
            require(ready['native'] == outcome['native_identity'], 'ready line belongs to a different owner')
            outcome['readiness'] = ready

    def after(outcome, data, plan):
        result, = (root / 'bench').glob('*/results.json')
        events = (json.loads(line) for line in (result.parent / 'requests.jsonl').read_text().splitlines())
        warmup, = (e['sample'] for e in events if e['kind'] == 'result' and e['phase'] == 'warm-up/chat')
        require(warmup['ok'] and warmup['stream_complete'] and all(warmup[k] == v for k, v in WARMUP.items()),
                'the original short warm-up changed')
        outcome.update(arm=plan['arm'], warmup_work=WARMUP,
                       startup=clocks(outcome['readiness'], (offset_before, boottime_offset()),
                                      outcome['benchmark_launch_monotonic_ns'],
                                      bank.previous.read(result)['startup_health_monotonic_ns'],
                                      warmup['client_interval']))
        validate_requests(outcome, data, plan)

    def run(process_index):
        nonlocal pool
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                original_run(process_index)
            finally:
                stopped.set()

    pool = None
    ctx.run, ctx.observe_lifetime, ctx.observe_gate, ctx.after_execution = run, lifetime, gate, after
    return ctx


def validate_short(outcome, row, case):
    require(outcome['request_routes_checked_before_continue'] == RUNS
            and all(work[3:] == [s['generated_tokens'], s['drafts_accepted'], s['drafts_offered']]
                    for work, s in zip(outcome['routes'], outcome['samples'], strict=True)),
            'native and client short request work differ')
    if case['index']:
        require(outcome['routes'] == row['processes'][0]['routes'], 'short work differs across processes')


def experiment(index=None):
    ctx = speed.experiment()
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.PLAN = KEY, ROOT, THIS, PLAN
    ctx.READ, ctx.RUNS, ctx.MIN_PROMPT_MS = READ, RUNS, 0
    ctx.BUDGET = dict(ctx.BUDGET, wall=420, cpu=1500, file_cap=24 << 20, total_cap=48 << 20)
    ctx.benchmark_command = command
    ctx.baseline, ctx.request_route, ctx.decision = baseline, route, decision
    return with_startup_clocks(ctx, index, validate_short) if index is not None else ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON
            and action in ('prepare', 'host', *map(str, range(len(ORDER)))), 'use pinned Python and one planned stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        speed.build.builder.guards.no_model_owners([])
        ctx = experiment(int(action) if action.isdigit() else None)
        if action == 'prepare':
            ctx.prepare()
        elif action == 'host':
            basis.comparison.host(SimpleNamespace(ROOT=ROOT, current=ctx.current, save=ctx.save,
                                                 environment=ctx.environment))
        else:
            ctx.run(int(action))
