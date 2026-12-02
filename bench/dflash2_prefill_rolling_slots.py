"""Measure one and two rolling destinations in the same packed backing."""

import fcntl
import hashlib
from pathlib import Path
import re
from statistics import geometric_mean
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_rolling_moe as original


bank, basis, require = original.bank, original.basis, original.require
validation = original.validation
KEY = 'prefill_rolling_moe_two_slots_v1'
ROOT = original.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(original.P).as_posix()
SHAPES = (*original.SHAPES, original.SPLIT_ROWS)
TRACE_ORDER = ('stock', 'one-slot', 'two-slot')
CLEAN_BLOCKS = (('stock', 'one-slot', 'two-slot'), ('two-slot', 'stock', 'one-slot'), ('one-slot', 'two-slot', 'stock'))
CLEAN_ORDER = tuple(arm for block in CLEAN_BLOCKS for arm in block)
SLOT_LINE = re.compile(r'^rolling MoE slots: backing=(\d+) used=(\d+) before_current_readers=(\d+)$', re.M)
READY_LINE = re.compile(r'^rolling MoE ready: windows=(\d+) marker_only_ns=(\d+) gate_ns=(\d+) '
                        r'copy_service_ns=(\d+|unobserved)$', re.M)


def verify_trace(root, row, stderr, count, lookahead):
    allowed = bank.previous.read(Path(row['manifest']['path']))
    library = row['probe']['library']
    allowed[str(Path(library['path']).resolve())] = library['sha256']
    loaded = {str(Path(p).resolve()) for p in re.findall(r'^\s*\d+:\s+calling init:\s*(/[^\n]+)$', stderr, re.M)}
    require(all(str(Path(p).resolve()) in loaded for p in row['required'])
            and all(bank.sha(p) == allowed.get(p) for p in loaded), 'actual traced runtime differs')
    used_slots = 2 if root.name.endswith('-two-slot') else 1
    payload, guard = original.PAYLOAD, original.BANK_GUARD
    trace = (root / 'ur.trace').read_text()
    copy_queues = re.findall(r'^\s*<--- urQueueCreateWithNativeHandle\(.*?\.phQueue = 0x[0-9a-f]+ '
                             r'\((0x[0-9a-f]+)\)\) -> UR_RESULT_SUCCESS;', trace, re.M)
    require(len(copy_queues) == int(lookahead), 'unexpected copy-only queue count')
    compute, = re.findall(r'^\s*<--- urQueueCreate\(.*?\.flags = UR_QUEUE_FLAG_PROFILING_ENABLE\}\), '
                          r'\.phQueue = 0x[0-9a-f]+ \((0x[0-9a-f]+)\)\) -> UR_RESULT_SUCCESS;', trace, re.M)
    guarded, = re.findall(r'^\s*<--- urUSMDeviceAlloc\(.*?\.size = ' + str(2 * payload + 2 * guard)
                         + r', \.ppMem = 0x[0-9a-f]+ \((0x[0-9a-f]+)\)\) -> UR_RESULT_SUCCESS;', trace, re.M)
    start = int(guarded, 16) + guard
    slots = [hex(start), hex(start + payload)]
    measured = copy_queues[0] if lookahead else compute
    commands = re.findall(r'^\s*<--- urEnqueueUSMMemcpy\(\.hQueue = (0x[0-9a-f]+), \.blocking = [01],'
                          r' \.pDst = (0x[0-9a-f]+), \.pSrc = (0x[0-9a-f]+), \.size = ' + str(payload)
                          + r',.*?\) -> UR_RESULT_SUCCESS;', trace, re.M)
    uploads = [(q, dst) for q, dst, src in commands if dst in slots and src not in slots]
    readbacks = [(q, src) for q, dst, src in commands if src in slots and dst not in slots]
    require(len(commands) == 2 * count + 2
            and uploads == [(compute, slots[0])] * count + [(measured, slots[i % used_slots]) for i in range(count)]
            and readbacks == [(compute, slot) for slot in slots], 'wrong queue or packed destination in traced replay')


def compare_slots(blocks, control, candidate_arm='two-slot'):
    ratios, whole, savings = [], [], []
    work = ('copies', 'bytes', 'fused_gu', 'fused_down', 'backing_slots')
    for block in blocks:
        baseline, candidate = block[control], block[candidate_arm]
        require(all(baseline[k] == candidate[k] for k in work), 'paired math or transfer work differs')
        baseline_total = baseline['wall_s'] + baseline['setup_s'] + baseline['retire_s']
        candidate_total = candidate['wall_s'] + candidate['setup_s'] + candidate['retire_s']
        ratios.append(candidate['wall_s'] / baseline['wall_s'])
        whole.append(candidate_total / baseline_total)
        savings.append(1e6 * (baseline_total - candidate_total) / baseline['copies'])
    return dict(batch_ratios=ratios, including_queue_ratios=whole, including_queue_geomean=geometric_mean(whole),
                saved_us_per_blob=savings, faster_each_pair=all(ratio < 1 for ratio in (*ratios, *whole)))


def decisions(results):
    require(len(results) == len(SHAPES) * len(CLEAN_ORDER) and all(r['passed'] for r in results),
            'require all paired clean results')
    by_shape = {}
    eligible = []
    for rows in SHAPES:
        samples = [r for r in results if r['rows'] == rows]
        require(tuple(r['arm'] for r in samples) == CLEAN_ORDER, 'clean pair order differs')
        blocks = [{r['arm']: r for r in samples[i:i + 3]} for i in range(0, len(CLEAN_ORDER), 3)]
        comparisons = {arm: compare_slots(blocks, arm) for arm in ('stock', 'one-slot')}
        by_shape[str(rows)] = comparisons
        if all(v['faster_each_pair'] for v in comparisons.values()):
            eligible.append(rows)
    return dict(shapes=by_shape, eligible_rows=eligible, model_qualified=False)


def ready_clocks(stderr, result, traced):
    lines = READY_LINE.findall(stderr)
    if not traced:
        require(not lines and 'rolling MoE ready:' not in stderr, 'clean timing contained ready markers')
        return None
    (windows, marker, gate, service), = lines
    windows, marker, gate = int(windows), int(marker), int(gate)
    service = None if service == 'unobserved' else int(service)
    budget_ns = result['wall_s'] * 1e9
    require(windows == result['copies'] - 1 and 0 <= marker < original.LIMITS['wall'] * 1e9
            and 0 < gate <= budget_ns, 'incomplete compute readiness intervals')
    if result['arm'] == 'stock':
        require(service is None, 'stock has no separate copy event')
    else:
        require(service is not None and 0 < service <= budget_ns, 'incomplete copy queue intervals')
    return dict(windows=windows, empty_marker_ns=marker, compute_gate_ns=gate, copy_service_ns=service)


def experiment():
    ctx = basis.core.source.device.load_module('prefill_rolling_two_slots', original.__file__)
    ctx.ROOT, ctx.KEY = ROOT, KEY
    run_case = ctx.run_case
    ctx.check_trace, ctx.decisions = verify_trace, decisions

    def paired_case(case, row, owner, target, traced):
        observed = run_case(case, row, owner, target, traced)
        if observed['passed']:
            try:
                stderr = (target / 'owned' / (case['label'] + '.stderr')).read_text()
                match, = SLOT_LINE.findall(stderr)
                backing, used, ahead = map(int, match)
                alternating = case['arm'] == 'two-slot'
                expected_slots = 2 if alternating else 1
                expected_ahead = observed['copies'] - 1 if alternating else 0
                require((backing, used, ahead) == (2, expected_slots, expected_ahead),
                        'the observed slot policy differs')
                observed.update(backing_slots=backing, used_slots=used, copies_before_current_readers=ahead)
                clocks = ready_clocks(stderr, observed, traced)
                if clocks is not None:
                    observed['ready_clocks'] = clocks
            except Exception as error:
                observed.update(passed=False, error=str(error))
                print(case['label'], 'slot checks failed:', error, flush=True)
        return observed

    ctx.run_case = paired_case
    return ctx


def campaign(ctx, revision):
    row, parent, overlay, allowed = ctx.campaign(revision, split=True)
    raw = validation.git('show', revision + ':' + THIS)
    require(raw == (original.P / THIS).read_bytes(), 'commit the exact paired slot controller')
    row['sources'][THIS] = hashlib.sha256(raw).hexdigest()
    prior = validation.committed(original.RESULT, (original.SPLIT_KEY,))
    require(prior['stage'] == 'closed' and prior['decision']['candidate_eligible'] and prior['ownership_closed']
            and prior['native_source_commit'] == row['native_source_commit'] and prior['asset'] == row['asset'],
            'require the passed earlier one-slot fixture on these weights and kernels')
    row['split_receipt_sha256'] = bank.signature(prior)
    row['cases'] = [dict(label=f'{mode}-{rows}-{index}-{arm}', mode=mode, rows=rows, arm=arm,
                        argv=[str(ROOT / ctx.TARGET), 'stock-paired' if arm == 'stock' else arm,
                              str(rows), row['asset']['path'], mode])
                    for mode, arms in (('traced', TRACE_ORDER), ('clean', CLEAN_ORDER))
                    for rows in SHAPES for index, arm in enumerate(arms)]
    row['plan'] = ('Use the original layer-2 weights and kernel shapes of 211, 6,640 and 8,403 rows. '
                   'Hold two slots of backing, H2D bytes, copy count and all arithmetic fixed. In the '
                   'alternating arm, issue the next copy before the current packed readers have been submitted. '
                   'Use traces for the destinations, both final slots and same-queue readiness intervals. '
                   'Record the empty marker interval and copy service separately. Run three marker-free blocks '
                   'per shape. Require equal work, bitwise output, guarded storage and quiet validation. Advance '
                   'a shape if all three comparisons against each control gain with and without queue costs.')
    return row, parent, overlay, allowed


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'build', 'traced', 'clean'),
            'use the pinned Python and one declared campaign stage')
    with (original.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original.checked.guards.no_model_owners([])
        ctx = experiment()
        committed = validation.committed(original.RESULT)
        revision = (validation.git('rev-parse', 'HEAD').decode().strip() if action == 'prepare' else
                    committed[KEY]['source_commit'])
        planned, parent, overlay, allowed = campaign(ctx, revision)
        if action == 'prepare':
            require(KEY not in committed and not ROOT.exists(), 'fresh paired slot experiment only')
            ctx.save(dict(planned, stage='prepared', active=False, ownership_closed=True))
        else:
            row = committed[KEY]
            require(not row['active'] and row['ownership_closed'] and all(row[k] == v for k, v in planned.items()),
                    'commit and preserve the exact paired slot inputs')
            if action == 'build':
                ctx.build(row, parent, overlay, allowed)
            else:
                ctx.run(row, action)
