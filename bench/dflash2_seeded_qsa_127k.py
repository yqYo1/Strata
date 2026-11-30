"""Compare seeded JIT and isolated ordered-exp AOT at 126,977 fresh tokens."""

import fcntl
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_seeded_qsa_startup as startup

speed = startup.speed
bank, basis, require = startup.bank, startup.basis, startup.require
KEY = 'dflash2_seeded_qsa_127k_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = str(Path(__file__).resolve().relative_to(bank.P))
READ, RUNS = 126977, speed.legacy.RUNS
ORDER = speed.legacy.ORDER
CURVE = '71ddd904661fbf61a04c70451843a4e6ae1d049c'
PLAN = dict(order=list(ORDER), read=READ, requests_per_process=RUNS, curve=CURVE,
    scope='Compare the two exact images with the same mode16 route and cache seed at 126977 actual '
          'tokens, 24 outputs and thinking on. Keep two fresh distinct bodies per process and '
          'the matched short warm-up. Preserve all measured observations.',
    request_gate='For first PP time, client TTFT and warm-up completion to first long output, '
                 'require two of three AOT gains and paired geometric mean below one for each. '
                 'Require the existing subsequent PP and TTFT preservation thresholds. '
                 'Count every independent-process first and subsequent 1000 tok/s crossing.',
    startup='Measure absolute launch to first long output and report its original gain criterion '
            'separately. Do not select samples by startup time or subtract a fitted I/O correction. '
            'The old 118785-token decision remains unchanged.',
    stop='Stop on source, model, route, work, driver, validation or ownership failure. '
         'The request-time gate only permits separate physical context, RESTORE, agent-session '
         'and sustained DFlash2 checks. It does not qualify adoption or decode speed.')


def baseline():
    live = speed.baseline()
    proof = basis.validation.committed(bank.RESULT, (startup.KEY,))
    require(speed.build.legacy.retained.closed(proof, 'closed')
            and len(proof['processes']) == len(ORDER)
            and proof['decision']['long_gate_unchanged'] and proof['decision']['adopted'] is False
            and all(live[k] == proof[k] for k in ('arms', 'seed', 'fixtures_sha256', 'runtime_manifest'))
            and all(x['passed'] and x['ownership_closed'] and not x['fresh_faults'] for x in proof['processes']),
            'require closed startup evidence on both exact images')
    curve = bank.previous.historic(CURVE, speed.legacy.wait.curve.KEY)
    matched = [p for p in curve['processes'] if p['read'] == READ]
    fields = ('boot', 'driver', 'runtime_manifest')
    require(speed.build.legacy.retained.closed(curve, 'closed') and len(matched) == 2
            and all(curve[k] == live[k] for k in fields)
            and all(p['passed'] and p['ownership_closed'] and p['native_exit_code'] == 0 and not p['fresh_faults']
                    for p in matched), 'require both earlier admitted 126977 shapes on the same runtime')
    hashes = curve['request_hashes'][str(READ)][:RUNS]
    work = [dict(frame, ple_early_reads=1) for frame in matched[0]['routes'][:RUNS]]
    require(len(hashes) == len(work) == RUNS
            and all([s['request_sha256'] for s in p['samples'][:RUNS]] == hashes
                    and [speed.legacy.prefill_work(dict(f, ple_early_reads=1)) for f in p['routes'][:RUNS]]
                    == [speed.legacy.prefill_work(f) for f in work] for p in matched),
            'the historical request bodies or mode16 work differ')
    return dict(live, request_hashes={str(READ): hashes}, frozen_prefill_work=work,
                startup_evidence_sha256=bank.signature(proof), shape_evidence=CURVE)


def command(case):
    args = speed.legacy.reference.command(case)
    args[args.index('--prefill-exact-tokens') + 1] = str(READ)
    return args


def decision(processes):
    legacy = speed.legacy.decision(processes)
    pairs = []
    for a, b in zip(processes[::2], processes[1::2], strict=True):
        old, new = (a, b) if a['arm'] == 'control' else (b, a)
        pairs.append(new['warmup_end_to_first_output_s'] / old['warmup_end_to_first_output_s'])
    mean = statistics.geometric_mean(pairs)
    request_ratios = ('first_prompt_ms', 'first_ttft_s')
    request_gain = all(legacy['geomean'][k] < 1 and sum(p[k] < 1 for p in legacy['pairs']) >= 2
                       for k in request_ratios)
    return dict(legacy, warmup_end_to_first_output_ratios=pairs,
                warmup_end_to_first_output_geomean=mean,
                request_advance=request_gain and legacy['subsequent_preserved']
                    and mean < 1 and sum(v < 1 for v in pairs) >= 2,
                prior_long_decision_unchanged=True)


def experiment(index=None):
    ctx = speed.experiment()
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.PLAN = KEY, ROOT, THIS, PLAN
    ctx.READ, ctx.RUNS = READ, RUNS
    ctx.baseline, ctx.benchmark_command, ctx.decision = baseline, command, decision
    original_pins = ctx.pins

    def pins(revision):
        values = original_pins(revision)
        for name, raw in bank.stage.source.blobs(bank.P, revision, (startup.THIS, speed.THIS)):
            require(raw == (bank.P / name).read_bytes(), 'the long request observer source changed')
            values[name] = bank.sha(bank.P / name)
        return values

    def after(outcome, row, case):
        speed.legacy.after_execution(outcome, row, case)
        value = outcome['launch_to_first_output_s'] - outcome['startup']['launch_to_warmup_end_s']
        require(value > outcome['samples'][0]['ttft_s'], 'invalid warm-up to first long output clock')
        outcome['warmup_end_to_first_output_s'] = value
        images = startup.cache.inventory(Path(case['root']) / 'neo')
        require(case['arm'] == 'aot' or images == tuple(row['seed']['inventory']),
                'the JIT seed changed during prefill')
        outcome['cache_after_sha256'] = bank.signature(images)

    ctx.pins = pins
    return startup.with_startup_clocks(ctx, index, after) if index is not None else ctx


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
