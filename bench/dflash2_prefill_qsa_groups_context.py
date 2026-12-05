"""Verify grouped QSA through physical fill, RESTORE and STOP on the two-pass engine."""

import fcntl
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_owned_kv_stage_context as reference
import dflash2_prefill_qsa_groups_check as device


bank, basis, require = reference.bank, reference.basis, reference.require
physical, aligned = reference.physical, reference.aligned
KEY = 'dflash2_prefill_qsa_groups_context_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
SELECTOR = 'STRATA_SYCL_PREFILL_QSA_GROUPED_IDS'
RECEIPT = re.compile(r'^strata prefill QSA IDs: layer=(\d+) grouped_chunks=(\d+) explicit_chunks=(\d+)$', re.M)


def selection_work(log, spans, *, grouped):
    work = []
    for rows, start, end in zip(spans, aligned.WINDOW_BEGIN.finditer(log), aligned.WINDOW_END.finditer(log), strict=True):
        require(int(start[1]) == rows and start.start() < end.start(), 'QSA selection window extent differs')
        selected = [tuple(map(int, match)) for match in RECEIPT.findall(log[start.start():end.end()])]
        chunks = (rows + physical.speed.CHUNK - 1) // physical.speed.CHUNK
        counts = (chunks, 0) if grouped else (0, chunks)
        require(selected == [(layer, *counts) for layer in range(3, 48, 4)],
                'ordered-exp prefill used another ID format in a QSA layer')
        work.append(dict(rows=rows, layers=len(selected), grouped_chunks=counts[0] * len(selected),
                         explicit_chunks=counts[1] * len(selected)))
    require(sum(item['layers'] for item in work) == len(RECEIPT.findall(log)),
            'QSA selection receipt outside the long-prefill windows')
    return work


def experiment():
    ctx = reference.experiment()
    control = basis.validation.committed(bank.RESULT, (reference.KEY,))
    donor = bank.previous.read(reference.ROOT / 'record.json')
    require(physical.overlay.reference.closed(control, 'closed') and ctx.compact(donor) == control
            and tuple(control['outcomes']) == reference.ORDER
            and all(case['passed'] and case['ownership_closed'] and case['native_exit_code'] == 0
                    and not case['fresh_faults'] for case in control['outcomes'].values()),
            'recover the exact four measured JIT correctness controls')
    prior_env, prior_inspect = ctx.environment, ctx.inspect

    def runtime():
        native, probe = device.native()
        identity = bank.signature(bank.builder.compact(native))
        board = basis.validation.committed(bank.RESULT, (device.key('boundary'),))
        expected = device.parameters(native, probe, 'boundary')
        outcome, = board['results']
        item, = outcome['fixtures']
        require(board['stage'] == 'boundary_passed' and board['passed'] and board['complete']
                and board['ownership_closed'] and not board['active']
                and all(board[k] == v for k, v in expected.items() if k != 'environment')
                and outcome['passed'] and not outcome['fresh_faults'] and item['live_cells'] == physical.CAPACITY
                and (native['base_binary'], native['base_build_sha256']) == (control['binary'], control['build_sha256'])
                and all(board[k] == donor[k] for k in ('boot', 'driver', 'runtime_manifest', 'native_validation_probe')),
                'require the grouped boundary fixture and exact two-pass runtime on this build')
        return native, dict(donor, grouped_fixture_sha256=bank.signature(board),
                            grouped_context_control_sha256=bank.signature(control)), identity

    def environment(row, case):
        env = prior_env(row, case)
        require(SELECTOR not in env and env['STRATA_SYCL_PREFILL_QSA_MATH'] == 'bf16-prefix-ordered-exp'
                and env['STRATA_SYCL_SELECT_RADIX4'] == '1' and env['STRATA_SYCL_PREFILL_TOPK_EARLY'] == '0'
                and env['STRATA_SYCL_PREFILL_SAME_QUEUE'] == '1'
                and not set(env) & {'STRATA_SEL_OVERLAP', 'STRATA_IDX_FP16_CHECK', 'STRATA_QSA_DUMP'},
                'the pinned prefill route cannot admit grouped IDs')
        return dict(env, **{SELECTOR: '1'})

    def inspect(log, arm, responses, previous, pid, probe):
        result = prior_inspect(log, arm, responses, previous, pid, probe)
        original = control['outcomes'][arm]
        require(physical.parity_fields(result) == physical.parity_fields(original)
                and aligned.kv_work(result) == aligned.kv_work(original)
                and result['attention_input'] == original['attention_input'],
                'grouped IDs changed final state, recovery or prefill work: ' + arm)
        return dict(result, grouped_work=selection_work(log, aligned.SPANS[arm], grouped=True))

    ctx.KEY, ctx.ROOT = KEY, ROOT
    ctx.SCRIPTS.extend((THIS, device.THIS, device.build.THIS, device.checks.THIS))
    ctx.RUNTIME_FIELDS += ('grouped_fixture_sha256', 'grouped_context_control_sha256')
    ctx.runtime, ctx.environment, ctx.inspect = runtime, environment, inspect
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *reference.ORDER),
            'use the pinned interpreter and one planned grouped-ID context stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment()
        if action == 'prepare':
            ctx.prepare()
        else:
            ctx.run(action)
