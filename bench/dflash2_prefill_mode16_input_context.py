"""Check direct BF16 attention-bank reads on the two-pass context fixture."""

import fcntl
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_mode16_context as physical
import prefill_resident_input_model as reader


bank, basis, require = physical.bank, physical.basis, physical.require
KEY = 'dflash2_prefill_mode16_aligned_input_context_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
REFERENCE = '87de1bf894ffb99ce445aeeadfcbde0ddb925b05'
FAILED_KV_TIMING = 'a7a24f083b81dad788d06e1d4fa7b1d2ec005266'
CASES = {'ordinary': ('ordinary', False), 'ordinary-borrow': ('ordinary', True)}
for route in ('fresh', 'parked', 'stop'):
    CASES[route + '-copy'] = (route, False)
    CASES[route + '-borrow'] = (route, True)
SPANS = {
    'ordinary': (),
    'fresh': (physical.CUT, physical.CAPACITY - 1 - physical.CUT),
    'parked': (physical.CUT, physical.CHECKPOINT - physical.CUT, physical.CAPACITY - 1 - physical.CHECKPOINT),
    'stop': (physical.CUT,),
}
WINDOW_BEGIN = re.compile(r'^strata prefill: layer-major candidate, tokens=(\d+) chunk=8192 ', re.M)
WINDOW_END = re.compile(r'^strata prefill attention input: [^\n]+$', re.M)


def input_windows(log, spans, *, borrow, trace_layers=True):
    begins, ends = list(WINDOW_BEGIN.finditer(log)), list(WINDOW_END.finditer(log))
    require(tuple(int(m[1]) for m in begins) == spans and len(begins) == len(ends),
            'attention input window extent or count changed')
    results = []
    previous_end = 0
    for begin, end in zip(begins, ends, strict=True):
        require(previous_end <= begin.start() < end.start(), 'attention input receipt crossed a window boundary')
        frame = log[begin.start():end.end()]
        previous_end = end.end()
        rows = int(begin[1])
        placement = physical.one(frame, 'strata prefill: layer-major candidate, ')
        store = physical.one(frame, 'strata prefill attention bank: ')
        pieces, _ = reader.restore.capacity.expected_store(rows, rows, rows)
        require(placement['residual_gpu_rows'] == str(rows) and placement['residual_host'] == '0'
                and placement['residual_dtype'] == 'bf16' and placement['residual_element_bytes'] == '2'
                and store == dict(requested='1', pieces=str(pieces), direct=str(pieces), requested_D2D_bytes='0'),
                'direct BF16 store or resident placement changed')
        result = reader.input_receipt(frame, rows, dict(gpu_rows=rows, maximum_rows=rows, pieces=pieces),
                                      borrow, trace_layers=trace_layers)
        results.append(dict(rows=rows, **result))
    return results


def aligned_control(binary, build_sha256):
    from dflash2_prefill_tap_kv_speed import KEY as timing_key

    receipt = bank.previous.historic(FAILED_KV_TIMING, timing_key)
    require(receipt == basis.validation.committed(bank.RESULT, (timing_key,))
            and receipt['stage'] == 'failed' and receipt['ownership_closed'] and not receipt['active']
            and receipt['binary'] == binary and receipt['native_build_sha256'] == build_sha256,
            'recover the exact closed typed-KV attempt')
    control = receipt['processes'][0]
    require(control['arm'] == 'aligned' and control['passed'] and control['complete']
            and control['ownership_closed'] and control['native_exit_code'] == 0 and not control['fresh_faults'],
            'the aligned KV timing control did not close successfully')
    return receipt


def kv_work(outcome):
    requests = outcome['requests'].values()
    return ([p['kv'] for request in requests for p in request.get('passes', ())],
            [request['suffix_kv'] for request in requests if 'suffix_kv' in request],
            outcome.get('cancelled', {}).get('kv'))


def experiment():
    ctx = physical.experiment(reuse_tapped=True)
    reference_path = ctx.ROOT / 'record.json'
    reference = bank.previous.historic(REFERENCE, physical.TAP_KV_KEY)
    prior = bank.previous.read(reference_path)
    require(physical.overlay.reference.closed(reference, 'closed') and ctx.compact(prior) == reference
            and reference == basis.validation.committed(bank.RESULT, (physical.TAP_KV_KEY,))
            and tuple(reference['order']) == physical.ORDER
            and all(p['passed'] and p['ownership_closed'] and not p['fresh_faults'] for p in reference['outcomes'].values()),
            'recover the closed same-build copy-input context control')

    runtime, environment, case_plan = ctx.runtime, ctx.environment, ctx.case_plan
    requests, command, exchange = ctx.requests, ctx.command, ctx.exchange
    original_plans = {plan['arm']: plan for plan in prior['plans']}

    def checked_runtime():
        native, donor, identity = runtime()
        require(native['binaries']['strata'] == reference['binary']
                and native['binaries']['strata_full_context_diagnostic'] == reference['diagnostic']
                and identity == reference['build_sha256'], 'context test must keep the exact native artifacts')
        aligned_control(reference['binary'], identity)
        return native, dict(donor, attention_input_reference=REFERENCE, aligned_control_reference=FAILED_KV_TIMING), identity

    def aligned_environment(row, case):
        route, borrow = CASES[case['arm']]
        original = original_plans[route]
        copied = environment(row, dict(case, root=original['root']))
        require(bank.signature(copied) == original['environment_sha256'] and copied.get(reader.INPUT, '0') == '0'
                and copied[physical.KV_REUSE] == 'dflash2-taps',
                'the original copy-input launch settings changed')
        return dict(environment(row, case), **{physical.KV_REUSE: '1', reader.INPUT: str(int(borrow))})

    def matched_case(row, arm):
        route, borrow = CASES[arm]
        case = case_plan(row, arm)
        original = original_plans[route]
        require(all(case[k] == original[k] for k in ('command', 'requests')),
                'the input-reader trial changed the command or request wire')
        case.update(borrow=borrow, direct=True)
        if borrow:
            copy_arm = 'ordinary' if route == 'ordinary' else route + '-copy'
            copy_env = aligned_environment(row, dict(case, arm=copy_arm))
            borrow_env = aligned_environment(row, case)
            require(copy_env.pop(reader.INPUT) == '0' and borrow_env.pop(reader.INPUT) == '1'
                    and copy_env == borrow_env, 'copy and borrow settings differ outside the input selector')
        return case

    def compare(log, arm, responses, previous, pid, probe):
        route, borrow = CASES[arm]
        outcome = physical.inspect(log, route, responses, previous, pid, probe)
        if borrow:
            copy_arm = 'ordinary' if route == 'ordinary' else route + '-copy'
            control = previous[copy_arm]
            require(kv_work(outcome) == kv_work(control), 'borrowing changed aligned KV work: ' + arm)
        else:
            control = reference['outcomes'][route]
        require(physical.parity_fields(outcome) == physical.parity_fields(control),
                'the input trial changed the final state, tap, restored image or STOP recovery: ' + arm)
        return dict(outcome, attention_input=input_windows(log, SPANS[route], borrow=borrow),
                    kv_policy='aligned', attention_input_borrowed=borrow)

    def selected_route(arm):
        return CASES[arm][0] if arm in CASES else arm

    ctx.KEY, ctx.ROOT, ctx.ORDER = KEY, ROOT, tuple(CASES)
    ctx.SCRIPTS.extend((THIS, 'tools/sycl/prefill_resident_input_model.py', 'bench/dflash2_prefill_tap_kv_speed.py'))
    ctx.RUNTIME_FIELDS += ('attention_input_reference', 'aligned_control_reference')
    ctx.requests = lambda arm: requests(selected_route(arm))
    ctx.command = lambda row, arm: command(row, selected_route(arm))
    ctx.exchange = lambda io, arm, frozen, vocab: exchange(io, selected_route(arm), frozen, vocab)
    ctx.runtime, ctx.environment, ctx.case_plan, ctx.inspect = checked_runtime, aligned_environment, matched_case, compare
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *CASES),
            'use the pinned interpreter and one planned diagnostic stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment()
        ctx.prepare() if action == 'prepare' else ctx.run(action)
