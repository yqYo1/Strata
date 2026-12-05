"""Compare early PLE issue on the retained two-pass compact Q8 image."""

from pathlib import Path
import re
from statistics import median
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_q8_jit_startup_speed as startup
import dflash2_prefill_q8_value_speed as timing


bank, basis, require = timing.bank, timing.basis, timing.require
build = timing.checks.build
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_q8_ple_early_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
SELECTOR = 'STRATA_SYCL_PREFILL_PLE_EARLY_READ'
ORDER = ('0', '1', '1', '0', '0', '1')
RUNS = 2
MARKER = 'strata prefill PLE early read:'
CONSUMED = f'{MARKER} rows={timing.CHUNK} issue_layer=0 consume_layer=1'
PLAN = dict(order=list(ORDER), read=timing.READ, context=262144, requests_per_process=RUNS,
    scope='Run three counterbalanced pairs on the closed compact Q8 image. Keep the four standard warmups, '
          'first two original exact-count bodies, same fixed resident cut and DFlash2 settings.',
    change='Issue one Direct I/O PLE gather during layer 0 in each pass. Keep record windows and observers off.',
    gates='Require actual per-pass consumption markers, checked resident passes, exact bodies and no Xe faults. '
          'Keep short generation and expert work for matching at each request position.',
    decision='Require speed and client TTFT gains on the first request in at least two paired processes '
             'and a median first gain for both clocks. Keep the median subsequent clocks at or below stock. '
             'Compare matched work only, report individual 1000 tok/s crossings, and hold for separate STOP, '
             'RESTORE and sustained decode qualification.')


def baseline():
    native = bank.previous.read(build.ROOT / 'record.json')
    build.check(native, historical=True)
    seed = bank.previous.read(timing.ROOT / 'record.json')
    archived = bank.previous.historic(startup.REFERENCE, timing.KEY)
    fixtures = basis.validation.committed(bank.RESULT, (timing.checks.KEY,))
    identity = bank.signature(build.builder.compact(native))
    require(timing.legacy.closed(seed) and basis.compact(seed) == archived
            and seed['decision']['prefill_screen_passed'] and seed['binary'] == native['binaries']['strata']
            and seed['native_source_commit'] == native['native_source_commit']
            and seed['native_build_sha256'] == fixtures['plan']['native_build_sha256'] == identity
            and fixtures['passed'] and fixtures['complete'] and fixtures['ownership_closed']
            and [item['stage'] for item in fixtures['results']] == list(timing.checks.ORDER)
            and all(item['passed'] and item['ownership_closed'] and not item.get('fresh_faults')
                    for item in fixtures['results']), 'require the closed compact image and its same-build checks')
    controls = [process for process in seed['processes'] if process['arm'] == 'compact']
    require(len(controls) == 3, 'require the three original compact reference processes')
    warmup = controls[0]['warmup_history']
    require(all(process['warmup_history'] == warmup for process in controls),
            'require the original compact warmup work')
    fields = ('boot', 'driver', 'runtime_manifest', 'native_validation_probe', 'model_assets', 'dflash2_assets',
              'environment_template', 'python_selected', 'ordinary_control', 'configuration', 'template',
              'python_contract', 'validated_dflash2_args', 'binary', 'native_source_commit', 'native_build_sha256')
    return dict({key: seed[key] for key in fields}, warmup_reference=warmup,
                clean_reference_sha256=bank.signature(archived), fixture_sha256=bank.signature(fixtures))


def environment(row, plan):
    env = timing.environment(row, dict(plan, arm='compact'))
    off = ('STRATA_SYCL_PREFILL_PLE_RECORD_WINDOW', 'STRATA_SYCL_PREFILL_PLE_WAIT_PROFILE',
           'STRATA_PREFILL_CPU_WAIT_PROFILE', 'STRATA_PREFILL_PLE_RECORD_AUDIT')
    require(SELECTOR not in env and plan['arm'] in ORDER and 'STRATA_TRACE' not in env
            and all(env.get(key, '0') == '0' for key in off), 'unexpected PLE policy or observer')
    return dict(env, **{SELECTOR: plan['arm']})


def request_route(text, plan):
    route = timing.request_route(text, dict(plan, arm='compact'))
    outside, *passes = re.split(r'(?m)(?=^strata MoE split admission:)', text)
    expected = [CONSUMED] if plan['arm'] == '1' else []
    require(MARKER not in outside and len(passes) == len(timing.PLAN['extent']['compact'])
            and all([line for line in frame.splitlines() if line.startswith(MARKER)] == expected
                    and frame.count(MARKER) == len(expected) for frame in passes),
            'first PLE gather was not consumed as planned in each resident pass')
    return dict(route, ple_early_consumed=[len(expected)] * len(passes))


def matched_route(route):
    return startup.prefill_work({key: value for key, value in route.items() if key != 'ple_early_consumed'})


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(
        p['passed'] and p['complete'] and p['clean_speed'] and p['ownership_closed']
        and p['native_exit_code'] == 0 and not p['fresh_faults'] and len(p['samples']) == RUNS for p in processes)
        and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER),
        'require six independent and complete process receipts')
    keys = ('prompt_ms', 'ttft_s')
    pairs = []
    for a, b in zip(processes[::2], processes[1::2], strict=True):
        off, on = (a, b) if a['arm'] == '0' else (b, a)
        pairs.append([dict(early_over_stock={key: x[key] / y[key] for key in keys},
                           matched_work=matched_route(s) == matched_route(t))
                      for x, y, s, t in zip(on['samples'], off['samples'], on['routes'], off['routes'], strict=True)])
    matched = [all(pair[i]['matched_work'] for pair in pairs) for i in range(RUNS)]
    ratios = [{key: median(pair[i]['early_over_stock'][key] for pair in pairs) for key in keys}
              if matched[i] else None for i in range(RUNS)]
    first_gain = matched[0] and all(ratios[0][key] < 1 and sum(
        pair[0]['early_over_stock'][key] < 1 for pair in pairs) >= 2 for key in keys)
    later_preserved = matched[1] and all(ratios[1][key] <= 1 for key in keys)
    return dict(pairs=pairs, matched_by_position=matched, median_ratios=ratios, first_gain=first_gain,
                subsequent_preserved=later_preserved, advance=first_gain and later_preserved,
                first_at_1000=[p['samples'][0]['prompt_ms'] <= timing.READ for p in processes], adopted=False)


def experiment(*, preparing):
    ctx = startup.loader('compact_q8_ple_early_model', timing.__file__)
    ctx.ROOT, ctx.KEY, ctx.THIS = ROOT, KEY, THIS
    ctx.PLAN, ctx.ORDER, ctx.SELECTOR, ctx.RUNS = PLAN, ORDER, SELECTOR, RUNS
    ctx.baseline, ctx.environment, ctx.request_route, ctx.decision = baseline, environment, request_route, decision

    def command(plan):
        argv = timing.command(plan)
        argv[argv.index('--runs') + 1] = str(RUNS)
        return argv

    def wires(assets):
        hashes = timing.wire_hashes(assets)
        original = bank.previous.historic(startup.REFERENCE, timing.KEY)
        require(hashes == original['request_hashes'][str(timing.READ)], 'the original compact input wires changed')
        return hashes[:RUNS]

    def decorate(policy, row, _plan):
        after = policy.after_execution

        def complete(outcome, data, plan):
            after(outcome, data, plan)
            require(outcome['warmup_history'] == row['warmup_reference'], 'the candidate changed warmup work')

        policy.after_execution = complete
        return policy

    ctx.command, ctx.wire_hashes = command, wires
    trial = ctx.experiment(preparing=preparing, decorate_policy=decorate)
    trial.pins = timing.legacy.sweep.adapters.pin_reader(trial.pins, (timing.THIS, startup.THIS))
    return trial


if __name__ == '__main__':
    timing.clock.main(experiment(preparing=sys.argv[1:] == ['prepare']))
