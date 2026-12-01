"""Check direct BF16 attention-bank reads on the two-pass context fixture."""

import fcntl
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_mode16_context as physical
import prefill_resident_input_model as reader


bank, basis, require = physical.bank, physical.basis, physical.require
KEY = 'dflash2_prefill_mode16_input_context_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
REFERENCE = '87de1bf894ffb99ce445aeeadfcbde0ddb925b05'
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

    runtime, environment, case_plan, inspect = ctx.runtime, ctx.environment, ctx.case_plan, ctx.inspect
    original_plans = {plan['arm']: plan for plan in prior['plans']}

    def checked_runtime():
        native, donor, identity = runtime()
        require(native['binaries']['strata'] == reference['binary']
                and native['binaries']['strata_full_context_diagnostic'] == reference['diagnostic']
                and identity == reference['build_sha256'], 'context test must keep the exact native artifacts')
        return native, dict(donor, attention_input_reference=REFERENCE), identity

    def borrow_environment(row, case):
        original = original_plans[case['arm']]
        copied = environment(row, dict(case, root=original['root']))
        require(bank.signature(copied) == original['environment_sha256'] and copied.get(reader.INPUT, '0') == '0',
                'the original copy-input launch settings changed')
        return dict(environment(row, case), **{reader.INPUT: '1'})

    def matched_case(row, arm):
        case = case_plan(row, arm)
        original = original_plans[arm]
        require(all(case[k] == original[k] for k in ('command', 'requests')),
                'the input-reader trial changed the command or request wire')
        case.update(borrow=True, direct=True)
        return case

    def compare(log, arm, responses, previous, pid, probe):
        # Mode-16's short-state comparator uses only the earlier ordinary request rows.
        outcome = inspect(log, arm, responses, previous, pid, probe)
        require(physical.parity_fields(outcome) == physical.parity_fields(reference['outcomes'][arm]),
                'the input reader changed the final state, tap, restored image or STOP recovery: ' + arm)
        return dict(outcome, attention_input=input_windows(log, SPANS[arm], borrow=True))

    ctx.KEY, ctx.ROOT = KEY, ROOT
    ctx.SCRIPTS.extend((THIS, 'tools/sycl/prefill_resident_input_model.py'))
    ctx.RUNTIME_FIELDS += ('attention_input_reference',)
    ctx.runtime, ctx.environment, ctx.case_plan, ctx.inspect = checked_runtime, borrow_environment, matched_case, compare
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *physical.ORDER),
            'use the pinned interpreter and one planned diagnostic stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment()
        ctx.prepare() if action == 'prepare' else ctx.run(action)
