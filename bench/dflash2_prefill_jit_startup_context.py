"""Check physical context and recovery with QSA JIT prepared during model loading."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_speed as image
import dflash2_prefill_jit_startup_speed as timing
import dflash2_prefill_owned_kv_stage_context as reference


bank, basis, require = reference.bank, reference.basis, reference.require
physical = reference.physical
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_jit_startup_context_v1'
ROOT = bank.B / KEY.replace('_', '-')
STARTUP = 'overlap'
STOP_SEND_ROWS = physical.speed.CHUNK


def measured_build():
    speed = basis.validation.committed(bank.RESULT, (timing.KEY,))
    receipt = bank.previous.read(timing.ROOT / 'record.json')
    require(timing.build.retained.closed(speed, 'closed') and timing.basis.compact(receipt) == speed
            and speed['decision'] == timing.decision(speed['processes']) and speed['decision']['advance'],
            'complete and pass the QSA startup speed comparison')
    native, identity, _ = timing.host.validated()
    engine = native['binaries']['strata']
    fixture = timing.build.validation.committed(timing.checked.probe.pti.RESULT, (timing.checked.KEY,))
    require(speed['native_build_sha256'] == identity
            and speed['native_source_commit'] == native['native_source_commit']
            and speed['fixture_sha256'] == bank.signature(fixture)
            and all(item['binary'] == engine and item['native_source_commit'] == native['native_source_commit']
                    for item in speed['processes']),
            'the timed engine and same-build Arc fixture must match')
    return native, identity, receipt, bank.signature(speed)


def experiment():
    ctx = reference.experiment()
    inherited_environment, inherited_inspect, inherited_plan = ctx.environment, ctx.inspect, ctx.case_plan
    inherited_exchange = ctx.exchange
    control = basis.validation.committed(bank.RESULT, (reference.KEY,))
    donor = bank.previous.read(reference.ROOT / 'record.json')
    require(ctx.compact(donor) == control and timing.build.retained.closed(control, 'closed')
            and tuple(control['outcomes']) == reference.ORDER
            and all(case['complete'] and case['passed'] and case['ownership_closed']
                    and case['native_exit_code'] == 0 and not case['fresh_faults']
                    for case in control['outcomes'].values()), 'recover the closed repaired JIT context controls')

    def runtime():
        native, identity, speed, speed_sha = measured_build()
        fields = ('boot', 'driver', 'runtime_manifest', 'native_validation_probe', 'configuration',
                  'model_assets', 'dflash2_assets', 'environment_template', 'ordinary_control', 'python_selected')
        require(all(donor[k] == speed[k] for k in fields), 'the context reference uses another runtime or model')
        return native, dict(donor, startup_schedule=STARTUP, startup_speed_sha256=speed_sha,
                            jit_context_sha256=bank.signature(control), stop_send_after_rows=STOP_SEND_ROWS), identity

    def environment(row, case):
        env = inherited_environment(row, case)
        require(row['startup_schedule'] == STARTUP and timing.SELECTOR not in env
                and env['STRATA_SYCL_PREFILL_QSA_MATH'] == 'bf16-prefix-ordered-exp',
                'select one buffered ordered-exp startup schedule before native execution')
        return dict(env, STRATA_UNBUFFERED_LOAD='0', **{timing.SELECTOR: STARTUP})

    def inspect(log, arm, responses, previous, pid, probe):
        result = inherited_inspect(log, arm, responses, previous, pid, probe)
        expected = control['outcomes'][arm]
        require(physical.parity_fields(result) == physical.parity_fields(expected)
                and reference.aligned.kv_work(result) == reference.aligned.kv_work(expected)
                and result['attention_input'] == expected['attention_input'],
                'startup preparation changed physical context or recovery')
        image.check_image(log, 'control', len(result['attention_input']))
        return dict(result, arena_startup=timing.loader_intervals(log, STARTUP))

    def case_plan(row, arm):
        plan = inherited_plan(row, arm)
        if arm == 'stop':
            plan['stop_send_after_rows'] = STOP_SEND_ROWS
        return plan

    short = physical.reset_prompt()

    def exchange(io, arm, frozen, vocab):
        if arm != 'stop':
            return inherited_exchange(io, arm, frozen, vocab)
        return physical.exchange(physical.terminal.exchange, io, arm, frozen, vocab, short,
                                 stop_at_rows=STOP_SEND_ROWS)

    ctx.KEY, ctx.ROOT = KEY, ROOT
    ctx.SCRIPTS.extend((THIS, timing.THIS, timing.build.THIS, timing.host.THIS, timing.checked.THIS, image.THIS))
    ctx.RUNTIME_FIELDS += ('startup_schedule', 'startup_speed_sha256', 'jit_context_sha256', 'stop_send_after_rows')
    ctx.runtime, ctx.environment, ctx.inspect = runtime, environment, inspect
    ctx.case_plan, ctx.exchange = case_plan, exchange
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *reference.ORDER),
            'use the pinned interpreter and one QSA startup qualification stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment()
        ctx.prepare() if action == 'prepare' else ctx.run(action)
