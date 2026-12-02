"""Exercise physical context, RESTORE and STOP under each prefill image."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_speed as timing
import dflash2_prefill_owned_kv_stage_context as reference


bank, basis, require = reference.bank, reference.basis, reference.require
physical = reference.physical
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_dual_aot_context'
ORDER = reference.ORDER
FAILED_KEY = f'{KEY}_control_v1'
FAILED_REVISION = '8196a5d5443e4ce8b74a343f4b770ddd5b27dd72'
STOP_SEND_ROWS = physical.speed.CHUNK
closed = physical.overlay.reference.closed


def case_key(arm):
    return f'{KEY}_{arm}_v2'


def case_order(arm):
    return ('stop',) if arm == 'control' else ORDER


def passed_case(case, image):
    return (case['passed'] and case['complete'] and case['ownership_closed']
            and case['native_exit_code'] == 0 and not case['fresh_faults']
            and case['selected_prefill_image'] == image)


def failed_control():
    old = basis.validation.committed(bank.RESULT, (FAILED_KEY,))
    require(old == bank.previous.historic(FAILED_REVISION, FAILED_KEY)
            and old['stage'] == 'failed' and not old['active'] and old['ownership_closed']
            and tuple(old['outcomes']) == ORDER and old['selected_prefill_image'] == 'control'
            and all(passed_case(old['outcomes'][case], 'control') for case in ORDER[:-1]),
            'retain the original three passing contexts and failed STOP qualification')
    stop = old['outcomes']['stop']
    require(not stop['passed'] and stop['ownership_closed'] and stop['native_exit_code'] == 0
            and not stop['fresh_faults'], 'require the original closed STOP refusal')
    return old


def same_build(row, native, digest, speed_sha):
    return (row['binary'] == native['binaries']['strata']
            and row['diagnostic'] == native['binaries']['strata_full_context_diagnostic']
            and row['build_sha256'] == digest and row['dual_speed_sha256'] == speed_sha)


def experiment(image):
    ctx = reference.experiment()
    base_runtime, base_env, base_inspect = ctx.runtime, ctx.environment, ctx.inspect
    base_exchange, base_plan = ctx.exchange, ctx.case_plan
    original_jit = failed_control() if image == 'control' else None
    control = basis.validation.committed(bank.RESULT, (reference.KEY,))
    require(closed(control, 'closed') and tuple(control['outcomes']) == ORDER
            and all(case['passed'] and case['ownership_closed'] and case['native_exit_code'] == 0
                    and not case['fresh_faults'] for case in control['outcomes'].values()),
            'require the closed repaired JIT context controls')

    def runtime():
        repaired, donor, digest = base_runtime()
        native, speed, identity, speed_sha = timing.measured_build()
        require(control['build_sha256'] == digest == native['base_build_sha256']
                and control['binary'] == repaired['binaries']['strata'] == speed['binary']
                and all(speed[k] == donor[k] for k in ('boot', 'driver', 'runtime_manifest', 'native_validation_probe')),
                'require the timed build on the same repaired JIT context control and runtime')
        settings = dict(donor, selected_prefill_image=image, dual_speed_sha256=speed_sha,
                        jit_context_sha256=bank.signature(control), stop_send_after_rows=STOP_SEND_ROWS)
        if original_jit is not None:
            require(same_build(original_jit, native, identity, speed_sha), 'the original JIT proofs use another build')
            settings['original_context_sha256'] = bank.signature(original_jit)
        return native, settings, identity

    def environment(row, case):
        env = base_env(row, case)
        require(timing.PAIRED_ENV_SELECTOR not in env and row['selected_prefill_image'] == image,
                'set exactly the selected prefill image')
        return dict(env, **{timing.PAIRED_ENV_SELECTOR: str(int(image == 'aot'))})

    def inspect(log, case, responses, outcomes, pid, probe):
        if original_jit is not None:
            outcomes = dict(outcomes, ordinary=original_jit['outcomes']['ordinary'])
        result = base_inspect(log, case, responses, outcomes, pid, probe)
        expected = control['outcomes'][case]
        require(physical.parity_fields(result) == physical.parity_fields(expected)
                and reference.aligned.kv_work(result) == reference.aligned.kv_work(expected)
                and result['attention_input'] == expected['attention_input'],
                'the selected image changed the context or recovery contract')
        timing.check_image(log, image, len(result['attention_input']))
        return dict(result, selected_prefill_image=image)

    def case_plan(row, arm):
        plan = base_plan(row, arm)
        if arm == 'stop':
            return dict(plan, stop_send_after_rows=STOP_SEND_ROWS)
        return plan

    short = physical.reset_prompt()

    def exchange(io, arm, frozen, vocab):
        if arm != 'stop':
            return base_exchange(io, arm, frozen, vocab)
        # The mode-16 window computes the final layer before publishing its
        # chunks. Give stdin time to set STOP while those chunks are delivered.
        return physical.exchange(physical.terminal.exchange, io, arm, frozen, vocab, short,
                                 stop_at_rows=STOP_SEND_ROWS)

    ctx.KEY = case_key(image)
    ctx.ROOT = bank.B / ctx.KEY.replace('_', '-')
    ctx.ORDER = case_order(image)
    ctx.SCRIPTS.extend((THIS, timing.THIS, timing.paired.THIS, timing.build.THIS, timing.fixture.THIS))
    ctx.RUNTIME_FIELDS += ('selected_prefill_image', 'dual_speed_sha256', 'jit_context_sha256', 'stop_send_after_rows')
    if original_jit is not None:
        ctx.RUNTIME_FIELDS += ('original_context_sha256',)
    ctx.runtime, ctx.environment, ctx.inspect = runtime, environment, inspect
    ctx.case_plan, ctx.exchange = case_plan, exchange
    return ctx


if __name__ == '__main__':
    image, action = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and image in timing.IMAGES
            and action in ('prepare', *case_order(image)),
            'select an image and one pinned physical context stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment(image)
        ctx.prepare() if action == 'prepare' else ctx.run(action)
