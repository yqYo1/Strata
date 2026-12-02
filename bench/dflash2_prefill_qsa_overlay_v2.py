"""Repeat the QSA overlay diagnostic with a bounded warmup and two target captures."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_qsa_overlay as previous
from compare_verify_logits import compare, read

bank, basis, require = previous.bank, previous.basis, previous.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_qsa_overlay_check_v2'
ROOT = bank.B / KEY.replace('_', '-')
VOCAB, SHORT_READ, WIDTH, OUTPUT_TOKENS = 248320, 128, 4, 24
TARGET_ROWS = 1 + (OUTPUT_TOKENS - 1) * WIDTH
WARMUP_ROWS = SHORT_READ - 1 + TARGET_ROWS
CAPTURE_BYTES = (WARMUP_ROWS + previous.RUNS * TARGET_ROWS) * (16 + 4 * (VOCAB + 1))
CAPTURE_PLAN = dict(vocabulary=VOCAB, short_read=SHORT_READ, width=WIDTH, output_cap=OUTPUT_TOKENS,
                    warmup_rows_max=WARMUP_ROWS, target_rows_max_per_request=TARGET_ROWS,
                    file_bytes_max=CAPTURE_BYTES, scope='Retain the existing one short warmup. '
                        'Check its bounds and compare only the two long-request suffixes including rejected drafts.')


def target_capture(path):
    windows = read(path)
    require(all(v.shape[1] == VOCAB and len(t) <= WIDTH for _, t, v in windows),
            'the actual vocabulary or verifier width exceeded the frozen capture')
    anchors = [i for i, (p, _, _) in enumerate(windows) if p == previous.ROWS]
    require(len(anchors) == previous.RUNS and anchors[0] > 0, 'missing warmup or target request boundary')
    warm = windows[:anchors[0]]
    warm_rows = sum(len(t) for _, t, _ in warm)
    require(warm[0][0] == 0 and 0 < warm_rows <= WARMUP_ROWS
            and all(0 <= p < SHORT_READ + OUTPUT_TOKENS for p, _, _ in warm),
            'the bounded short warmup capture changed')
    target = windows[anchors[0]:]
    for start, stop in zip(anchors, (*anchors[1:], len(windows)), strict=True):
        block = windows[start:stop]
        positions = [p for p, _, _ in block]
        require(len(block[0][1]) == 1 and sum(len(t) for _, t, _ in block) <= TARGET_ROWS
                and all(previous.ROWS <= p < previous.ROWS + OUTPUT_TOKENS for p in positions)
                and all(a < b for a, b in zip(positions, positions[1:])),
                'the target verifier windows exceed the planned request extent')
    return target, dict(windows=len(warm), rows=warm_rows)


def check_logits(outcome, row, plan):
    path = previous.logits_path(plan)
    size = path.stat().st_size
    require(0 < size <= CAPTURE_BYTES, 'missing or oversized verifier capture')
    target, warmup = target_capture(path)
    outcome.update(logits_sha256=bank.sha(path), logits_bytes=size, warmup_capture=warmup,
                   logits_windows=len(target), logits_rows=sum(len(tokens) for _, tokens, _ in target))
    if row['processes']:
        control = previous.logits_path(row['plans'][0])
        require(bank.sha(control) == row['processes'][0]['logits_sha256'], 'baseline capture changed')
        control_target, _ = target_capture(control)
        result = compare(control_target, target)
        outcome['logit_comparison'] = {k: result[k] for k in (
            'windows', 'rows', 'bitwise_equal', 'top1_matches', 'absolute_error_max')}
        require(result['bitwise_equal'], 'overlay changed the target verifier windows')


def experiment():
    isolated = basis.core.source.device.load_module('qsa_overlay_diagnostic_v2', previous.__file__)
    isolated.ROOT, isolated.KEY = ROOT, KEY
    isolated.PLAN = dict(previous.PLAN, capture=CAPTURE_PLAN)
    isolated.check_logits = check_logits
    ctx = isolated.experiment()
    ctx.THIS = THIS
    ctx.budgets = dict(ctx.budgets, file_cap=CAPTURE_BYTES, total_cap=CAPTURE_BYTES + (96 << 20))
    old_pins, old_baseline, old_config = ctx.pins, ctx.baseline, ctx.configuration

    def pins(revision):
        result = old_pins(revision)
        source = bank.P / THIS
        require(source.read_bytes() == basis.validation.git('show', revision + ':' + THIS),
                'commit the V2 capture reader first')
        return dict(result, **{THIS: bank.sha(source)})

    def baseline():
        failed = basis.validation.committed(bank.RESULT, (previous.KEY,))
        require(failed['stage'] == 'failed' and not failed['active'] and len(failed['processes']) == 1
                and failed['processes'][0]['request_routes_checked_before_continue'] == 1
                and failed['processes'][0]['fresh_faults'] == [],
                'preserve the first capture failure before the new comparison')
        return dict(old_baseline(), earlier_capture_failure_sha256=bank.signature(failed))

    def configuration(row, plan):
        cfg = old_config(row, plan)
        args = cfg['args']
        for flag, expected in (('--spec', WIDTH), ('--short-read', SHORT_READ)):
            require(args.count(flag) == 1 and args[args.index(flag) + 1] == str(expected),
                    'effective capture geometry changed: ' + flag)
        return cfg

    ctx.pins, ctx.baseline, ctx.configuration = pins, baseline, configuration
    return ctx


if __name__ == '__main__':
    previous.clock.main(experiment())
