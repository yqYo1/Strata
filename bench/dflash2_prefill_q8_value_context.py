"""Verify compact Q8 scratch through the leased DFlash2 terminal route."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_mode16_input_context as aligned
import dflash2_prefill_q8_value_speed as timing


bank, basis, require = timing.bank, timing.basis, timing.require
original = aligned.physical
KEY = 'dflash2_prefill_q8_value_context_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
DIAGNOSTICS = dict(STRATA_TRACE='1', STRATA_STATE_HASH='1', STRATA_SNAPSHOT_VERIFY='1',
                   STRATA_SNAPSHOT_FULL_CAPTURE='1', STRATA_SYCL_CACHE_LOAN_AUDIT='1',
                   STRATA_DFLASH2_TAP_PAYLOAD_AUDIT='1')
STARTS = dict(ordinary=(), fresh=(0, original.CUT),
              parked=(0, original.CUT, original.CHECKPOINT), stop=(0,))


def runtime(*, historical=False):
    native, _ = timing.checks.basis(historical=historical)
    identity = bank.signature(timing.checks.build.builder.compact(native))
    measured = bank.previous.read(timing.ROOT / 'record.json')
    published = basis.validation.committed(bank.RESULT, (timing.KEY,))
    require(timing.legacy.closed(measured) and basis.compact(measured) == published
            and not measured['active'] and measured['native_build_sha256'] == identity
            and measured['binary'] == native['binaries']['strata']
            and measured['native_source_commit'] == native['native_source_commit']
            and all(p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] for p in measured['processes'])
            and measured['decision'] == timing.decision(measured['processes'])
            and measured['decision']['prefill_screen_passed'],
            'require the exact closed Q8 capacity and performance comparison')
    return native, dict(measured, capacity_result_sha256=bank.signature(published)), identity


def resident_pass(text, start, rows, *, direct):
    one = original.one
    residual = one(text, 'strata prefill: layer-major candidate, ')
    mode = one(text, 'strata MoE window configuration: ')
    bank_owner = one(text, 'strata MoE expert bank: ')
    admission = one(text, 'strata MoE accumulator admission: ')
    split = one(text, 'strata MoE split admission: ')
    layout = one(text, 'strata MoE long workspace complete: ')
    completion = one(text, 'strata MoE split complete: ')
    alias = one(text, 'strata prefill QSA prefix overlay: ')
    store = one(text, 'strata prefill attention bank: ')
    owner = one(text, 'strata prefill Q8 V owner: ')
    chunks = (rows + timing.CHUNK - 1) // timing.CHUNK
    alias_bytes = ((start + rows + 3) // 4 * 4) * 1032
    workspace = original.overlay.mode16_workspace(rows)
    free = int(admission['free_gpu_bytes'])
    limit = int(split['max_single_allocation_bytes'])
    fixed = workspace['fixed_bytes']
    expected_device = {
        'tokens': str(rows), 'chunk': str(timing.CHUNK), 'residual_dtype': 'bf16',
        'residual_element_bytes': '2', 'residual_gpu_rows': str(rows),
        'residual_gpu': str(rows * 20480), 'residual_host': '0',
    }
    require(all(residual[k] == v for k, v in expected_device.items())
            and mode['requested_mode'] == mode['effective_mode'] == '16'
            and mode['maximum_rows'] == str(rows)
            and bank_owner['requested_slots'] == bank_owner['effective_slots'] == str(original.speed.SLOTS)
            and bank_owner['staged'] == '1' and bank_owner['residual_gpu_rows'] == str(rows),
            'a compact context pass did not use resident mode16')
    require(owner == dict(storage='compact', start=str(start), rows=str(rows), free=str(free),
                          max_alloc=str(limit), prefix_bytes=str(alias_bytes), overlay='1')
            and alias == dict(active='1', shared_bytes=str(alias_bytes))
            and original.overlay.qsa_prefix_bytes(text) == alias_bytes
            and alias_bytes <= int(split['tail_payload_bytes']) == workspace['tail_payload']
            and int(split['extra_allocation_bytes']) == workspace['extra'] <= limit
            and rows * 20480 <= limit and int(bank_owner['device_bytes']) <= limit
            and fixed == int(admission['fixed_including_headroom_bytes']) <= free
            and split['active'] == '1'
            and admission['rows'] == admission['gpu_prefix_rows'] == layout['rows'] == completion['rows'] == str(rows)
            and layout['guards'] == '3_checked' and completion['guard'] == 'checked'
            and layout['final_drain'] == completion['final_drain'] == 'checked'
            and split['decode_changed'] == layout['decode_changed'] == completion['decode_changed'] == '0'
            and direct and store == dict(requested='1', pieces=str(48 * chunks),
                                         direct=str(48 * chunks), requested_D2D_bytes='0'),
            'compact prefix owner, resident allocation or final drain changed')
    return dict(start=start, rows=rows, alias_bytes=alias_bytes, admitted_bytes=fixed,
                available_bytes=free, store_D2D_bytes=0)


def check_dispatch(log, arm):
    spans = list(zip(STARTS[arm], aligned.SPANS[arm], strict=True))
    owners = original.speed.workspace.records(log, 'strata prefill Q8 V owner: ')
    expected = [(layer, start, rows, (rows + timing.CHUNK - 1) // timing.CHUNK)
                for start, rows in spans for layer in range(3, 48, 4)]
    dispatch = original.speed.workspace.records(log, 'strata prefill Q8 V dispatch: ')
    require([(int(v['start']), int(v['rows'])) for v in owners] == spans
            and all(v['storage'] == 'compact' for v in owners)
            and [tuple(int(v[k]) for k in ('layer', 'start', 'rows', 'chunks')) for v in dispatch] == expected,
            'Q8 reader did not cover the checked full, suffix or interrupted spans')
    return dict(spans=[list(span) for span in spans], layer_calls=len(dispatch))


def experiment():
    physical = basis.core.source.device.load_module('q8_value_terminal_routes', original.__file__)
    physical.resident_pass = resident_pass
    ctx = physical.experiment()
    ctx.KEY, ctx.ROOT = KEY, ROOT
    ctx.SCRIPTS.extend((THIS, aligned.THIS, timing.THIS, timing.owned.THIS, timing.owned.control.THIS,
                        timing.legacy.THIS, timing.checks.THIS, timing.checks.build.THIS))
    ctx.RUNTIME_FIELDS += ('capacity_result_sha256',)
    ctx.runtime = runtime
    base_plan = ctx.case_plan

    def case_plan(row, arm):
        return dict(base_plan(row, arm), borrow=True, direct=True)

    def environment(row, case):
        env = timing.environment(row, dict(case, arm='compact'))
        require(not set(DIAGNOSTICS) & env.keys()
                and env['STRATA_SYCL_CACHE_SCRATCH_LEASE'] == env['STRATA_SYCL_PREFILL_SAME_QUEUE'] == '1'
                and env['STRATA_COMMIT_SYNC'] == '1' and env['EnableDirectSubmission'] == '0'
                and env['UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD'] == '1',
                'checked runtime or prefill route settings changed')
        return physical.primary.native_environment(row, dict(env, **DIAGNOSTICS))

    def inspect(log, arm, responses, previous, pid, probe):
        outcome = physical.inspect(log, arm, responses, previous, pid, probe)
        return dict(outcome, q8_work=check_dispatch(log, arm),
                    attention_input=aligned.input_windows(log, aligned.SPANS[arm], borrow=True))

    ctx.case_plan, ctx.environment, ctx.inspect = case_plan, environment, inspect
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *original.ORDER),
            'use the pinned interpreter and one context stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment()
        ctx.prepare() if action == 'prepare' else ctx.run(action)
