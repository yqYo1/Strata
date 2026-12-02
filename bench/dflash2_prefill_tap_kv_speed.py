"""Compare aligned and typed-tap KV reuse on the same two-pass executable."""

from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_prefill_mode16_speed as control
import dflash2_prefill_tap_kv_build as build

bank, basis, require = control.bank, control.basis, control.require
physical = control.physical
KEY = 'dflash2_prefill_tap_kv_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('aligned', 'taps', 'taps', 'aligned')
SELECTOR = physical.KV_REUSE
PLAN = dict(control.PLAN, order=list(ORDER),
    scope='Compare aligned reuse with typed-tap reuse at the same two-pass geometry and direct writer.',
    gates='Require this exact build to pass 256K fill, parked restore and STOP. Check the original three '
          'thinking-on bodies, both resident passes and the per-layer KV counters before continuing.',
    statistic='Require lower subsequent-request median prefill time in both opposite-order pairs and '
              'matched work outside the candidate KV stages. Record first-use and TTFT separately.')


def baseline(legacy):
    context = basis.validation.committed(bank.RESULT, (physical.TAP_KV_KEY,))
    require(control.overlay.reference.closed(context, 'closed')
            and tuple(context['order']) == physical.ORDER
            and tuple(context['outcomes']) == physical.ORDER
            and all(case['passed'] and case['mode16_reference'] == physical.CONTEXT_REFERENCE
                    for case in context['outcomes'].values())
            and context['outcomes']['fresh']['requests']['fill']['state']['L'] == str(physical.CAPACITY)
            and context['outcomes']['parked']['requests']['restore-full']['snapshot']['result'] == 'PASS'
            and context['outcomes']['stop']['cancelled']['retry_from_zero'],
            'complete all same-build typed-tap recovery cases first')
    native, donor, identity = physical.experiment(reuse_tapped=True).runtime()
    previous = basis.validation.committed(bank.RESULT, (control.KEY,))
    require(native['native_source_commit'] == build.PATCH
            and native['two_pass_result_sha256'] == bank.signature(previous)
            and context['build_sha256'] == identity and context['binary'] == native['binaries']['strata']
            and previous['request_hashes'] == {str(legacy.READ): list(legacy.WIRES)},
            'the candidate, context proof, or original speed workload changed')
    return dict(donor, binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                native_build_sha256=identity, request_hashes=previous['request_hashes'],
                context_evidence_sha256=bank.signature(context), two_pass_result_sha256=bank.signature(previous))


def tap_kv_counts(frame, start, rows):
    reader = physical.KV
    positions = range(start, start + rows, control.speed.CHUNK)
    expected = []
    for layer in range(3, 48, 4):
        reload, reuse, _ = reader.expected_prefix(positions, layer, reuse=True)
        if reload or reuse:
            expected.append((layer, reload, reuse))
    observed = [reader.STAGE.fullmatch(line) for line in frame.splitlines()
                if line.startswith('strata prefill KV stage:')]
    require(all(observed) and [tuple(map(int, match.groups())) for match in observed] == expected,
            'typed-tap KV stage reload or reuse differed from the checked pass')
    return dict(reload_pages=sum(v[1] for v in expected), reuse_pages=sum(v[2] for v in expected))


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(p['passed'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER), 'need four independent completed processes')
    times = [median(s['prompt_ms'] for s in p['samples'][1:]) for p in processes]
    ttfts = [median(s['ttft_s'] for s in p['samples'][1:]) for p in processes]

    def non_kv_work(process):
        return [dict(route, passes=[
            {k: v for k, v in window.items() if k not in ('kv', 'available_bytes')}
            for window in route['passes']]) for route in process['routes']]

    pairs = [dict(prefill=times[b] / times[a], ttft=ttfts[b] / ttfts[a],
                  matched_non_kv_work=non_kv_work(processes[a]) == non_kv_work(processes[b]))
             for a, b in ((0, 1), (3, 2))]
    warm_tps = [1000 * PLAN['read'] / ms for ms in times]
    return dict(pairs=pairs, process_warm_pp_tps=warm_tps,
                prefill_screen_passed=all(p['matched_non_kv_work'] and p['prefill'] < 1 for p in pairs),
                taps_both_processes_1000=all(warm_tps[i] >= 1000 for i in (1, 2)), adopted=False)


def experiment():
    module = basis.core.source.device.load_module('typed_tap_kv_timing', control.__file__)
    direct_environment, direct_route = module.environment, module.route
    module.ROOT, module.KEY, module.THIS, module.ORDER = ROOT, KEY, THIS, ORDER
    module.PLAN, module.VARIED, module.baseline, module.decision = PLAN, (SELECTOR,), baseline, decision

    def environment(legacy, row, plan):
        env = direct_environment(legacy, row, dict(plan, arm='two-direct'))
        require(env[SELECTOR] == '1', 'aligned control changed')
        if plan['arm'] == 'taps':
            env[SELECTOR] = 'dflash2-taps'
        return env

    def route(legacy, text, plan):
        if plan['arm'] == 'taps':
            legacy = SimpleNamespace(READ=legacy.READ, capacity=legacy.capacity, clean_kv=tap_kv_counts)
        return direct_route(legacy, text, dict(plan, arm='two-direct'))

    module.environment, module.route = environment, route
    ctx = module.experiment()
    import dflash2_prefill_sweep_speed as legacy
    ctx.pins = legacy.sweep.adapters.pin_reader(ctx.pins, (control.THIS, build.THIS))
    return ctx


if __name__ == '__main__':
    control.clock.main(experiment())
