"""Recheck the repaired B570 stage through physical context, RESTORE and STOP."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_mode16_input_context as aligned
import dflash2_prefill_owned_kv_stage_admission as admission
import dflash2_prefill_owned_kv_stage_warmup as repaired


physical = aligned.physical
bank, basis, require = aligned.bank, aligned.basis, aligned.require
KEY = 'dflash2_prefill_owned_kv_stage_context_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
REFERENCE = '3f4ca452c'
ORDER = physical.ORDER


def experiment():
    ctx = physical.experiment()
    control = bank.previous.read(aligned.ROOT / 'record.json')
    reference = basis.validation.committed(bank.RESULT, (aligned.KEY,))
    cases = {arm: arm + '-borrow' for arm in ORDER}
    require(reference == bank.previous.historic(REFERENCE, aligned.KEY) == ctx.compact(control)
            and physical.overlay.reference.closed(reference, 'closed')
            and all(reference['outcomes'][name]['passed'] and not reference['outcomes'][name]['fresh_faults']
                    and reference['outcomes'][name]['attention_input_borrowed'] for name in cases.values()),
            'preserve the four originally qualified borrowed-input cases')
    plans = {p['arm']: p for p in control['plans']}
    base_plan = ctx.case_plan

    def runtime():
        native = repaired.build_reference()
        identity = bank.signature(bank.builder.compact(native))
        gate = basis.validation.committed(bank.RESULT, (admission.KEY,))
        require(physical.overlay.reference.closed(gate, 'closed')
                and gate['binary'] == native['binaries']['strata'] and gate['native_build_sha256'] == identity
                and gate['decision']['model_admission_observed'],
                'complete the ordinary-warmup model admission on this B570 image')
        require(native['measured_parent_sha256'] == reference['build_sha256'],
                'the repair is not based on the original aligned context build')
        donor = {k: control[k] for k in ctx.RUNTIME_FIELDS if k in control}
        return native, dict(donor, physical_reference_sha256=bank.signature(reference),
                            admission_sha256=bank.signature(gate)), identity

    def environment(row, case):
        settings = {physical.KV_REUSE: '1', aligned.reader.INPUT: '1'}
        original = plans[cases[case['arm']]]
        prior = dict(physical.environment(row, dict(case, root=original['root'])), **settings)
        require(bank.signature(prior) == original['environment_sha256'], 'physical safety or route settings changed')
        return dict(physical.environment(row, case), **settings)

    def case_plan(row, arm):
        current = base_plan(row, arm)
        original = plans[cases[arm]]
        require(current['command'][1:] == original['command'][1:] and current['requests'] == original['requests'],
                'the physical-context commands or generated request bytes differ')
        return dict(current, borrow=True, direct=True)

    def inspect(log, arm, responses, outcomes, pid, probe):
        result = physical.inspect(log, arm, responses, outcomes, pid, probe)
        original = reference['outcomes'][cases[arm]]
        windows = aligned.input_windows(log, aligned.SPANS[arm], borrow=True)
        require(physical.parity_fields(result) == physical.parity_fields(original)
                and aligned.kv_work(result) == aligned.kv_work(original)
                and windows == original['attention_input'],
                'the repair changed state, checked work or borrowed Attention input')
        return dict(result, physical_reference=REFERENCE, attention_input=windows)

    ctx.KEY, ctx.ROOT, ctx.ORDER = KEY, ROOT, ORDER
    ctx.SCRIPTS.extend((THIS, aligned.THIS, repaired.THIS, repaired.build.THIS, admission.THIS,
                        'tools/sycl/prefill_resident_input_model.py'))
    ctx.RUNTIME_FIELDS += ('physical_reference_sha256', 'admission_sha256')
    ctx.runtime, ctx.environment, ctx.case_plan, ctx.inspect = runtime, environment, case_plan, inspect
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'use the pinned interpreter and one planned context stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment()
        ctx.prepare() if action == 'prepare' else ctx.run(action)
