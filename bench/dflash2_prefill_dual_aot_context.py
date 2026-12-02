"""Exercise physical context, RESTORE and STOP under each prefill image."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_speed as timing
import dflash2_prefill_owned_kv_stage_context as reference


bank, basis, require = reference.bank, reference.basis, reference.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_dual_aot_context'
ORDER = reference.ORDER
closed = reference.physical.overlay.reference.closed


def case_key(arm):
    return f'{KEY}_{arm}_v1'


def experiment(image):
    ctx = reference.experiment()
    base_runtime, base_env, base_inspect = ctx.runtime, ctx.environment, ctx.inspect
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
        return native, dict(donor, selected_prefill_image=image, dual_speed_sha256=speed_sha,
                            jit_context_sha256=bank.signature(control)), identity

    def environment(row, case):
        env = base_env(row, case)
        require(timing.PAIRED_ENV_SELECTOR not in env and row['selected_prefill_image'] == image,
                'set exactly the selected prefill image')
        return dict(env, **{timing.PAIRED_ENV_SELECTOR: str(int(image == 'aot'))})

    def inspect(log, case, responses, previous, pid, probe):
        result = base_inspect(log, case, responses, previous, pid, probe)
        expected = control['outcomes'][case]
        require(reference.physical.parity_fields(result) == reference.physical.parity_fields(expected)
                and reference.aligned.kv_work(result) == reference.aligned.kv_work(expected)
                and result['attention_input'] == expected['attention_input'],
                'the selected image changed the context or recovery contract')
        timing.check_image(log, image, len(result['attention_input']))
        return dict(result, selected_prefill_image=image)

    ctx.KEY = case_key(image)
    ctx.ROOT = bank.B / ctx.KEY.replace('_', '-')
    ctx.SCRIPTS.extend((THIS, timing.THIS, timing.paired.THIS, timing.build.THIS, timing.fixture.THIS))
    ctx.RUNTIME_FIELDS += ('selected_prefill_image', 'dual_speed_sha256', 'jit_context_sha256')
    ctx.runtime, ctx.environment, ctx.inspect = runtime, environment, inspect
    return ctx


if __name__ == '__main__':
    image, action = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and image in timing.IMAGES and action in ('prepare', *ORDER),
            'select an image and one pinned physical context stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment(image)
        ctx.prepare() if action == 'prepare' else ctx.run(action)
