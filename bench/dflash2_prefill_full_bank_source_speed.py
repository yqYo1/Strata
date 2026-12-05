"""Compare ordinary full-bank expert sources on the clean bench.sh path."""

import json
from pathlib import Path
import re
from statistics import median
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_prefill_full_bank_source_stop as stop
import dflash2_prefill_sweep_speed as sweep

bank, basis, require = sweep.bank, sweep.basis, sweep.require
context = stop.context
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PREVIOUS_KEY = 'dflash2_prefill_full_bank_source_speed_v1'
KEY = 'dflash2_prefill_full_bank_source_speed_v2'
ROOT = bank.B / KEY.replace('_', '-')
SELECTOR = context.SOURCE
CHOICE = context.ARMS
ORDER = ('slab', 'immutable', 'immutable', 'slab', 'slab', 'immutable')
READ, RUNS, WIRES = sweep.READ, sweep.RUNS, sweep.WIRES
PRIOR = '9aa4bab9e0226f45b0fd5e0b3794c0b1ff9a5733'
PROFILE = 'data/expert-profile.bin'
METRICS = ('first_ms', 'first_ttft_s', 'warm_ms', 'warm_ttft_s')
PROTOCOL = dict(order=list(ORDER), inputs=READ, requests_per_process=RUNS, request_sha256=list(WIRES),
    scope='Three independent AB, BA, AB pairs on one verified production build and the ordinary full bank. '
          'Change only the immutable RAM source selection before exec; use the exact existing thinking-on workload.',
    gates='Check each live input body, 512-slot ordinary dispatch, actual source, residual and KV work, '
          'decode placement and generated/draft counts. Keep the ordinary path and driver safety settings.',
    decision='All three matched pairs must reduce warmed prompt time. Report first-use and warm PP and client TTFT '
             'separately, and compare TTFT before advancing. Stop on a route, owner, runtime or fresh-fault failure.',
    limits='The short generation only checks handoff and matched work. No decode speed, agent, restore or default adoption.')


def baseline():
    native = stop.native_basis()
    binary = native['binaries']['strata']
    failed = basis.validation.committed(bank.RESULT, (PREVIOUS_KEY,))
    require(failed['stage'] == 'failed' and failed['ownership_closed'] and not failed['active']
            and failed['binary'] == binary and len(failed['processes']) == 1,
            'preserve the previous failed result collection on the exact build')
    prior_process, = failed['processes']
    require(prior_process['error'] == "KeyError('request_hashes')" and not prior_process['fresh_faults']
            and prior_process['request_bodies_checked_before_submit'] == RUNS
            and prior_process['request_routes_checked_before_continue'] == RUNS,
            'previous execution reached a different failure')
    cancelled = basis.validation.committed(bank.RESULT, (stop.KEY,))
    original_link = basis.validation.committed(bank.RESULT, (stop.BUILD_KEY,))
    require(sweep.closed(cancelled) and tuple(cancelled['outcomes']) == stop.ORDER
            and all(outcome['passed'] and not outcome['fresh_faults'] for outcome in cancelled['outcomes'].values())
            and cancelled['plan']['link']['build_record_sha256'] == bank.signature(original_link)
            and original_link['plan']['native_build_sha256'] == bank.signature(bank.builder.compact(native)),
            'complete the ordinary full-bank STOP and retry on the matching source first')
    prior = bank.previous.read(sweep.ROOT / 'record.json')
    prior_compact = basis.compact(prior)
    require(sweep.closed(prior) and prior_compact == bank.previous.historic(PRIOR, sweep.KEY)
            and prior['request_hashes'] == {str(READ): list(WIRES)}, 'recover the exact ordinary bench.sh workload')
    control = next(p for p in prior['plans'] if p['arm'] == 'copy')
    require(bank.signature(sweep.environment(prior, control)) == control['environment_sha256']
            and prior['driver'] == native['driver'] and prior['native_validation_probe'] == native['native_validation_probe'],
            'original serving launch or candidate runtime differs')
    profile = bank.P / PROFILE
    require(prior['sources'][PROFILE] == bank.sha(profile), 'retained ordinary expert ranking changed')
    validated_args = prior['validated_dflash2_args'].copy()
    validated_args[validated_args.index('--expert-profile') + 1] = str(profile)
    inherited = ('boot', 'driver', 'environment_template', 'native_validation_probe', 'model_assets',
                 'runtime_manifest', 'python_selected', 'ordinary_control', 'template', 'python_contract',
                 'dflash2_assets')
    return dict({k: prior[k] for k in inherited},
                configuration=dict(prior['configuration'], cwd=str(bank.P), exe=str(bank.P / 'tools/sycl/engine_once.py')),
                validated_dflash2_args=validated_args,
                binary=binary, native_source_commit=native['native_source_commit'],
                native_build_sha256=original_link['plan']['native_build_sha256'],
                prior_speed_sha256=bank.signature(prior_compact),
                failed_collection_sha256=bank.signature(failed),
                cancellation_sha256=bank.signature(cancelled))


def environment(row, plan):
    env = sweep.environment(row, dict(plan, arm='copy'))
    require(env[SELECTOR] == CHOICE['slab'] and stop.PROBE not in env, 'ordinary clean source or STOP observer differs')
    env[SELECTOR] = CHOICE[plan['arm']]
    return env


def route(text, plan):
    ordinary = sweep.request_route(text, dict(plan, arm='copy'))
    return dict(ordinary, source=context.require_source(text, plan['arm']))


def decision(processes):
    identities = {(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}
    require(tuple(p['arm'] for p in processes) == ORDER and len(identities) == len(ORDER)
            and all(p['passed'] and p['ownership_closed'] and not p['fresh_faults'] for p in processes),
            'need six independent clean serving processes')

    def metrics(process):
        first, *warm = process['samples']
        return dict(arm=process['arm'], first_ms=first['prompt_ms'], first_ttft_s=first['ttft_s'],
                    warm_ms=median(s['prompt_ms'] for s in warm), warm_ttft_s=median(s['ttft_s'] for s in warm))

    def work(process):
        return [{k: v for k, v in r.items() if k != 'source'} for r in process['routes']]

    summary = list(map(metrics, processes))
    pairs = []
    for left, right in zip(processes[::2], processes[1::2], strict=True):
        slab, view = (left, right) if left['arm'] == 'slab' else (right, left)
        ref, change = metrics(slab), metrics(view)
        pairs.append(dict(matched_work=work(slab) == work(view),
                          ratios={k: change[k] / ref[k] for k in METRICS}))
    matched = all(p['matched_work'] for p in pairs)
    repeated = all(p['ratios']['warm_ms'] < 1 for p in pairs)
    ttft = median(p['ratios']['warm_ttft_s'] for p in pairs) <= 1
    return dict(process_metrics=summary, pairs=pairs, repeated_warm_gain=repeated, matched_work=matched,
                median_warmed_PP={arm: median(1000 * READ / x['warm_ms'] for x in summary if x['arm'] == arm)
                                  for arm in CHOICE},
                prefill_screen_passed=matched and repeated and ttft, adopted=False)


def experiment():
    ctx = sweep.clock.experiment()
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.protocol = baseline, PROTOCOL
    ctx.configuration, ctx.command, ctx.environment = sweep.configuration, sweep.command, environment
    readers = (THIS, sweep.THIS, context.THIS, stop.THIS, sweep.restored.THIS, sweep.stop.THIS, sweep.logits.THIS,
               sweep.resume.THIS, sweep.primary.THIS, sweep.generation.THIS, PROFILE,
               'bench.sh', 'tools/strata_bench.py', 'tools/prefill_scaling_bench.py')
    ctx.pins = context.pin_reader(ctx.pins, readers)
    previous_save, previous_current = ctx.save, ctx.current

    def save(row):
        if row['stage'] == 'prepared':
            row['request_hashes'] = {str(READ): list(WIRES)}
            for plan in row['plans']:
                plan.update(read=READ, heads=1)
        previous_save(row)

    def current(row):
        require(row.get('request_hashes') == {str(READ): list(WIRES)},
                'committed request hash ledger is missing or differs from the fixed workload')
        normalized = []
        for plan in row['plans']:
            require((plan['read'], plan['heads']) == (READ, 1), 'frozen extent changed')
            env = environment(row, plan)
            require(env.pop(SELECTOR) == CHOICE[plan['arm']], 'source selection changed')
            launch = dict(environment=env, configuration=ctx.configuration(row, plan))
            normalized.append(json.dumps(launch, sort_keys=True).replace(plan['root'], '<process>'))
        require(len(normalized) == len(ORDER) and all(v == normalized[0] for v in normalized),
                'another launch setting differs between source arms')
        require(all(tuple(s['request_sha256'] for s in p['samples']) == WIRES for p in row['processes']),
                'pinned request history changed')
        return previous_current(row)

    def run(index):
        runner = basis.core.source.device.load_module('full_bank_source_timing', basis.comparison.__file__)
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
                    and not re.search(r'(?m)^strata mtp: .*loaded|strata loan audit:|strata full-bank STOP:', text),
                    'unexpected decode head, drafter or observer')

        def observe_gate(outcome, request, stage, _timestamp):
            nonlocal request_start
            if stage == 'begin':
                sweep.check_pending_wire(run_root, request, WIRES[request])
                request_start = native_log.stat().st_size
                outcome['request_bodies_checked_before_submit'] = request + 1
            else:
                require(request_start is not None, 'missing request log boundary')
                sweep.wait_copy_footer(native_log, request_start)
                request_start = None

        runner.shared.models = SimpleNamespace(model_pins=model_pins)
        runner.fingerprint = bank.signature
        policy = SimpleNamespace(ROOT=ROOT, ORDER=[(READ, 1)] * len(ORDER), RUNS=RUNS, current=current,
            native_context=lambda row, _: row, environment=environment, save=save, request_route=route,
            after_execution=sweep.after_execution, validate_model_text=validate_model, observe_gate=observe_gate,
            decision=decision)
        runner.run(index, policy)

    ctx.save, ctx.current, ctx.run = save, current, run
    return ctx


if __name__ == '__main__':
    sweep.clock.main(experiment())
