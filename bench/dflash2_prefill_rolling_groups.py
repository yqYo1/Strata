"""Compare grouped copy overlap on the same two halves of a packed MoE bank."""

import fcntl
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_rolling_moe as original
import dflash2_prefill_rolling_slots as slots

bank, basis, require, validation = original.bank, original.basis, original.require, original.validation
THIS = Path(__file__).resolve().relative_to(original.P).as_posix()
KEY = 'prefill_rolling_moe_groups_v1'
ROOT = original.B / KEY.replace('_', '-')
CAPACITY, BACKING = 16, 32
SHAPES = slots.SHAPES
ARMS = ('group-compute', 'group-serial', 'group-lookahead')
CLEAN_ORDER = (*ARMS, ARMS[2], ARMS[0], ARMS[1], ARMS[1], ARMS[2], ARMS[0])
GROUPS = re.compile(r'^rolling MoE groups: backing=(\d+) copy_commands=(\d+) before_current_readers=(\d+)$', re.M)
COPY = re.compile(r'^\s*<--- urEnqueueUSMMemcpy\(\.hQueue = (0x[0-9a-f]+), \.blocking = [01],'
                  r' \.pDst = (0x[0-9a-f]+), \.pSrc = 0x[0-9a-f]+, \.size = (\d+),'
                  r'.*?\) -> UR_RESULT_SUCCESS;', re.M)


def verify_trace(root, row, stderr, count, copy_only):
    allowed = bank.previous.read(Path(row['manifest']['path']))
    library = row['probe']['library']
    allowed[str(Path(library['path']).resolve())] = library['sha256']
    loaded = {str(Path(p).resolve()) for p in re.findall(r'^\s*\d+:\s+calling init:\s*(/[^\n]+)$', stderr, re.M)}
    require(all(str(Path(p).resolve()) in loaded for p in row['required'])
            and all(bank.sha(p) == allowed.get(p) for p in loaded), 'actual traced runtime differs')
    trace = (root / 'ur.trace').read_text()
    copy_queues = re.findall(r'^\s*<--- urQueueCreateWithNativeHandle\(.*?\.phQueue = 0x[0-9a-f]+ '
                             r'\((0x[0-9a-f]+)\) -> UR_RESULT_SUCCESS;', trace, re.M)
    require(len(copy_queues) == int(copy_only), 'unexpected copy-only queue count')
    compute, = re.findall(r'^\s*<--- urQueueCreate\(.*?\.flags = UR_QUEUE_FLAG_PROFILING_ENABLE\}\), '
                          r'\.phQueue = 0x[0-9a-f]+ \((0x[0-9a-f]+)\) -> UR_RESULT_SUCCESS;', trace, re.M)
    payload, guard = original.PAYLOAD, original.BANK_GUARD
    guarded, = re.findall(r'^\s*<--- urUSMDeviceAlloc\(.*?\.size = ' + str(BACKING * payload + 2 * guard)
                         + r', \.ppMem = 0x[0-9a-f]+ \((0x[0-9a-f]+)\) -> UR_RESULT_SUCCESS;', trace, re.M)
    start = int(guarded, 16) + guard
    expected = [(compute, start, payload)] * count
    measured_queue = copy_queues[0] if copy_only else compute
    expected.extend((measured_queue, start + (i % BACKING) * payload, min(CAPACITY, count - i) * payload)
                    for i in range(0, count, CAPACITY))
    actual = [(queue, int(dst, 16), int(size)) for queue, dst, size in COPY.findall(trace)
              if start <= int(dst, 16) < start + BACKING * payload]
    require(actual == expected, 'the trace does not show the original oracle and the two exact batch destinations')


def run_case(run, case, row, owner, target, traced):
    observed = run(case, row, owner, target, traced)
    if not observed['passed']:
        return observed
    stderr = (target / 'owned' / (case['label'] + '.stderr')).read_text()
    try:
        count = observed['copies']
        successors = (count - 1) // CAPACITY
        record, = GROUPS.findall(stderr)
        ahead = successors if case['arm'] == ARMS[2] else 0
        require(tuple(map(int, record)) == (BACKING, successors + 1, ahead), 'the submitted batch geometry differs')
        observed.update(copy_commands=successors + 1, backing_slots=BACKING, early_copies=ahead)
        if traced:
            # The existing clock reader uses the number of copy commands for the readiness windows.
            clock = slots.ready_clocks(stderr, dict(observed, copies=successors + 1,
                                      arm='copy-only' if case['copy_only'] else 'stock'), True)
            observed['ready_clocks'] = clock
        else:
            require('rolling MoE ready:' not in stderr, 'clean timing contained ready markers')
    except Exception as error:
        observed.update(passed=False, error=str(error))
    return observed


def decisions(results):
    require(len(results) == len(SHAPES) * len(CLEAN_ORDER), 'require all three ordered blocks at each shape')
    shapes = {}
    for rows in SHAPES:
        samples = [r for r in results if r['rows'] == rows]
        require(tuple(r['arm'] for r in samples) == CLEAN_ORDER and all(r['passed'] for r in samples),
                'a paired timing arm is missing or failed')
        blocks = [{r['arm']: r for r in samples[i:i + 3]} for i in range(0, len(samples), 3)]
        require(all(len({p['copy_commands'] for p in block.values()}) == 1 for block in blocks), 'copy counts changed')
        shapes[str(rows)] = {arm: slots.compare_slots(blocks, arm, ARMS[2]) for arm in ARMS[:2]}
    eligible = [int(rows) for rows, controls in shapes.items() if all(v['faster_each_pair'] for v in controls.values())]
    return dict(shapes=shapes, eligible_rows=eligible, model_qualified=False)


def campaign(ctx, revision):
    row, parent, overlay, allowed = ctx.campaign(revision, split=True)
    for name in (THIS, slots.THIS):
        path = original.P / name
        require(path.read_bytes() == validation.git('show', revision + ':' + name), 'commit the exact grouped comparison input')
        row['sources'][name] = bank.sha(path)
    prior = validation.committed(original.RESULT, (slots.KEY,))
    require(prior['stage'] == 'closed' and prior['ownership_closed'] and not prior['active']
            and prior['asset'] == row['asset'] and original.SPLIT_ROWS in prior['decision']['eligible_rows'],
            'require the verified two-slot timing and data contract on these model weights')
    row.update(two_slot_result_sha256=bank.signature(prior),
               plan='Keep 32 slots, 16 contiguous experts per copy and model math fixed in all arms. '
                    'Compare compute queue, serialized copy queue and copies issued before the current group reads. '
                    'Trace 35 experts so the final partial group reuses a checked destination. Use 512 experts in '
                    'three counterbalanced clean blocks at each shape. Require bitwise oracle, all packed slots, '
                    'guards, checked cleanup and repeated speed gains against both controls with queue costs. '
                    'Component evidence only. Production grouping with expert gaps and STOP require separate proof.')
    row['cases'] = [dict(label=f'{mode}-{rows}-{index}-{arm}', mode=mode, rows=rows, arm=arm,
                         expert_count=count, copy_only=arm != ARMS[0],
                         argv=[str(ROOT / ctx.TARGET), arm, str(rows), row['asset']['path'], mode])
                    for mode, arms, count in (('traced', ARMS, 35), ('clean', CLEAN_ORDER, 512))
                    for rows in SHAPES for index, arm in enumerate(arms)]
    return row, parent, overlay, allowed


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'build', 'traced', 'clean'),
            'use the pinned Python and one declared stage')
    with (original.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original.checked.guards.no_model_owners([])
        ctx = basis.core.source.device.load_module('prefill_rolling_groups', original.__file__)
        ctx.ROOT, ctx.KEY = ROOT, KEY
        ctx.check_trace, ctx.decisions = verify_trace, decisions
        original_run = ctx.run_case
        ctx.run_case = lambda *args: run_case(original_run, *args)
        committed = validation.committed(original.RESULT)
        revision = (validation.git('rev-parse', 'HEAD').decode().strip() if action == 'prepare' else
                    committed[KEY]['source_commit'])
        plan, parent, overlay, allowed = campaign(ctx, revision)
        if action == 'prepare':
            require(KEY not in committed and not ROOT.exists(), 'fresh group comparison only')
            ctx.save(dict(plan, stage='prepared', active=False, ownership_closed=True))
        else:
            row = committed[KEY]
            require(not row['active'] and row['ownership_closed'] and all(row[k] == v for k, v in plan.items()),
                    'commit the exact group comparison inputs')
            if action == 'build':
                ctx.build(row, parent, overlay, allowed)
            else:
                ctx.run(row, action)
