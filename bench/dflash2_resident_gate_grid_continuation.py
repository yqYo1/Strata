"""Compare the resident Gate/Up selector on the retained long-code route."""

from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True

import dflash2_primary_continuation as primary
import dflash2_resident_gate_grid_admission as admission

bank, require = admission.bank, admission.require
clock, continuation, retained = primary.clock, primary.continuation, primary.retained
validation = admission.validation
KEY = 'dflash2_resident_gate_grid_continuation_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('0', '2', '2', '0')
WORKLOAD = 'regular-code'
READ = 96204
BODY = '061e8dbcbdcbb6952b8b5adf3fadf8d44e10ec98bc14808d6d4de98e79ac1bcd'
WORK = ('request_sha256', 'prompt_tokens', 'read_tokens', 'reused_tokens', 'generated_tokens',
        'drafts_accepted', 'drafts_offered')
PREFILL_WORK = ('residual_gpu_rows', 'direct_pieces', 'kv', 'bank_h2d_requested_bytes', 'placement_preserved')
PLAN = dict(order=list(ORDER), workload=WORKLOAD, read=READ, request_sha256=BODY,
            input_case=continuation.INPUT_CASE, scope='Two counterbalanced pairs on one executable. '
                'Change the Gate/Up selector only after the same-build short admission closes.',
            clocks='Report caller prefill and sustained decode clocks, client TTFT and completed graph capture '
                   'intervals separately. Keep the existing count-only preflight and exclude its time from TTFT.',
            selection='A strictly faster matched-work decode in both pairs is a repeated diagnostic gain. '
                      'Record prefill and TTFT ratios independently. A slowdown or mixed direction remains open. '
                      'Weak draft, agent, context, RESTORE and adoption gates are outside this diagnostic.',
            stop='Keep every completed pair. Stop on altered input, missing dispatch, changed configuration, '
                 'eligibility, validation, ownership or new GPU fault. No speed-based replacement.')


def baseline():
    reference = retained.baseline()
    row, identity = admission.native_build()
    binary = row['binaries']['strata']
    short = validation.committed(bank.RESULT, (admission.KEY,))
    require(retained.closed(short, 'closed') and short['binary'] == binary
            and short['native_build_sha256'] == identity and short['native_source_commit'] == admission.build.SOURCE
            and short['boot'] == reference['boot'] and short['driver'] == reference['driver']
            and tuple(short['outcomes']) == admission.ORDER
            and all(v['ownership_closed'] and v['passed'] and not v['fresh_faults']
                    for v in short['outcomes'].values()), 'require closed short admission on this exact build')
    reference['fallback_physical_context_sha256'] = reference.pop('physical_context_sha256')
    return dict(reference, binary=binary, native_source_commit=row['native_source_commit'], native_build_sha256=identity,
                admission_sha256=bank.signature(short))


def routes(text, samples, arm):
    checked = primary.routes(text, samples, 'dflash2', workloads=(WORKLOAD,))
    captures = admission.capture_routes(text, arm)
    clocks = re.findall(r'(?m)^strata verify: capture (\d+) tokens (\d+\.\d+) ms, free VRAM (\d+\.\d+) MiB$', text)
    require(len(clocks) == len(captures), 'each finalized verifier capture must have a runtime clock')
    for captured, (width, elapsed, free) in zip(captures, clocks, strict=True):
        require(captured['width'] == int(width) and float(elapsed) > 0, 'wrong finalized capture timing')
        captured.update(ms=float(elapsed), free_vram_mib=float(free))
    return dict(checked, captures=captures)


def read_subset(root, workload_id):
    evidence = continuation.read_complete_suite(root, workload_id, workloads=(WORKLOAD,))
    sample, = (v for v in evidence['samples'] if v.get('workload') == WORKLOAD)
    require(sample['read_tokens'] == READ and sample['request_sha256'] == BODY and sample['reused_tokens'] == 0
            and sample['generated_tokens'] >= 1024 and sample['drafts_offered'] >= 256,
            'changed input or insufficient clean decode work')
    return evidence


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and len({
        (p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER)
        and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                and not p['fresh_faults'] for p in processes), 'require four independent clean native processes')
    comparisons = []
    for reference, candidate in ((processes[0], processes[1]), (processes[3], processes[2])):
        x, y = [next(s for s in p['evidence']['samples'] if s.get('workload') == WORKLOAD) for p in (reference, candidate)]
        a, b = (p['routes'][WORKLOAD] for p in (reference, candidate))
        matched = all(x[k] == y[k] for k in WORK) and a['expert_work'] == b['expert_work']
        comparisons.append(dict(matched_work=matched, matched_prefill_route=all(a[k] == b[k] for k in PREFILL_WORK),
            same_output=all(x[k] == y[k] for k in ('output_sha256', 'reasoning_sha256')),
            decode_time_ratio=y['decode_ms'] / x['decode_ms'], prefill_time_ratio=y['prompt_ms'] / x['prompt_ms'],
            client_ttft_ratio=y['ttft_s'] / x['ttft_s']))
    return dict(pairs=comparisons, decode_time_geomean=statistics.geometric_mean(p['decode_time_ratio'] for p in comparisons),
                repeated_decode_gain=all(p['matched_work'] and p['matched_prefill_route'] and p['decode_time_ratio'] < 1
                                         for p in comparisons), adopted=False)


def experiment():
    ctx = primary.experiment()
    old_environment, old_pins, old_current = ctx.environment, ctx.pins, ctx.current
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.protocol, ctx.routes = baseline, PLAN, routes
    ctx.command = lambda case: [*continuation.command(case), '--long-generation-workload', WORKLOAD]
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_subset, decision

    def environment(row, case):
        env = old_environment(row, case)
        require(admission.FLAG not in env, 'unexpected inherited selector')
        return dict(env, **{admission.FLAG: case['arm']})

    def pins(revision):
        pinned = old_pins(revision)
        for path in (THIS, admission.THIS, admission.build.HERE, admission.build.component.HERE):
            require((bank.P / path).read_bytes() == validation.git('show', revision + ':' + path),
                    'require committed timing input ' + path)
            pinned[path] = bank.sha(bank.P / path)
        return pinned

    def current(row):
        normalize = lambda case: {k: v.replace(case['root'], '<process>') for k, v in environment(row, case).items()
                                  if k != admission.FLAG}
        require(all(normalize(case) == normalize(row['plans'][0]) for case in row['plans']),
                'the selector must be the only arm-specific setting')
        return old_current(row)

    ctx.environment, ctx.pins, ctx.current = environment, pins, current
    return ctx


if __name__ == '__main__':
    clock.main(experiment())
