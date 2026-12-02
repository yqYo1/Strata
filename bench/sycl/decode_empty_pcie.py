"""Measure the exact retained JIT route with zero copied expert groups."""

from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dflash2_prefill_dual_aot_continuation as retained

bank, primary, require = retained.bank, retained.primary, retained.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_empty_pcie_v2'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('inline', 'separate', 'separate', 'inline')
WORKLOADS = primary.WORKLOADS
FOOTER_READER = Path(primary.footer.__file__).resolve().relative_to(bank.P).as_posix()
SELECTOR = 'STRATA_SYCL_VERIFY_PCIE_EARLY'
EARLY = 'strata serve: SYCL_PCIE_EARLY '
ZERO_EARLY = EARLY + 'launches=0 groups=0 ready_at_pool_return=0 pending_at_pool_return=0'
STARTUP = 'strata verify: early PCIe expert graph enabled mode=0 audit=0'
WORK_FIELDS = (*primary.continuation.WORK_FIELDS, 'request_sha256', 'output_sha256', 'reasoning_sha256')
PREFILL_FIELDS = ('residual_gpu_rows', 'direct_pieces', 'kv', 'bank_h2d_requested_bytes')
PLAN = dict(
    order=list(ORDER), input_case=primary.continuation.INPUT_CASE, workloads=list(WORKLOADS),
    scope='Use the exact retained dual-image binary with the JIT prefill image. Use four normal warmups and '
          'the two fixed 96K code and prose bodies, with thinking and at least 1024 generated tokens each.',
    mechanism='Keep the original inline zero-group projection in the reference. Capture it separately in '
              'the candidate, and verify that the separate graph never executes with zero copied groups.',
    evidence='Keep the same profile, copy capability, overlap, input, output, draft and CPU expert work. '
             'Verify zero copies and early launches in every applicable request. Charge graph capture, '
             'submission and completion to the actual request clocks.',
    gate='Require matching work and faster sustained decode in both ordered pairs for a workload to justify '
         'a phase-specific trial. Record the prefill and TTFT effects separately. The existing selector '
         'also affects prompt graphs. It cannot qualify adoption by itself.',
    stop='Stop for runtime, route, identity, input, ownership or fault failures. Preserve all eligible '
         'timings and the original failed gates.',
)


def baseline():
    row = retained.closed_jit_baseline()
    args = row['validated_dflash2_args']
    for name, value in (('--pcie-frac', '0'), ('--spec', '4')):
        require(args.count(name) == 1 and args[args.index(name) + 1] == value,
                'unexpected verifier argument ' + name)
    require('--no-spec-split' in args, 'require an unsplit verifier')
    return row


def routes(text, samples, arm):
    require(arm in ORDER, 'unexpected zero-copy arm')
    separate = arm == 'separate'
    setup = [line for line in text.splitlines() if line.startswith('strata verify: early PCIe expert graph enabled ')]
    copies_enabled = text.count('strata verify: ordinary-Arena copy enabled mode=0 ')
    require(copies_enabled > 0 and setup == ([STARTUP] * copies_enabled if separate else []),
            'unexpected copy capability or graph selection')
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    require(len(headers) == len(samples) == 4 + len(WORKLOADS)
            and text.count(EARLY) == len(headers) * int(separate),
            'incomplete zero-copy request coverage')
    for i, header in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        lines = text[header.end():end].lstrip('\n').splitlines()
        require(lines, 'missing expert footer')
        copy = re.fullmatch(primary.footer.COPY, lines[0])
        require(copy and not any(map(int, copy.groups()[:6]))
                and (not separate or (len(lines) > 1 and lines[1] == ZERO_EARLY)),
                'a request copied expert weights or launched the separate graph')

    row = bank.previous.read(ROOT / 'record.json')
    return retained.jit_routes(text, samples, WORKLOADS, row['expert_ranking'])


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and all(p['passed'] and p['complete'] and p['ownership_closed']
                    and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER), 'require four independent closed processes')
    results = {}
    for workload in WORKLOADS:
        pairs = []
        for inline, separate in ((processes[0], processes[1]), (processes[3], processes[2])):
            left, right = [next(s for s in p['evidence']['samples'] if s.get('workload') == workload)
                           for p in (inline, separate)]
            old, new = inline['routes'][workload], separate['routes'][workload]
            prefill_matches = all(left[k] == right[k] for k in ('request_sha256', 'read_tokens', 'reused_tokens'))
            prefill_matches &= all(old[k] == new[k] for k in PREFILL_FIELDS)
            decode_matches = all(left[k] == right[k] for k in WORK_FIELDS)
            decode_matches &= old['expert_work'] == new['expert_work']
            pairs.append(dict(prefill_matches=prefill_matches, decode_matches=decode_matches,
                              decode_ratio=separate['evidence']['decode_rates'][workload] /
                                           inline['evidence']['decode_rates'][workload],
                              prompt_time_ratio=right['prompt_ms'] / left['prompt_ms'],
                              ttft_ratio=right['ttft_s'] / left['ttft_s']))
        results[workload] = dict(
            pairs=pairs,
            median_prompt_ratio=statistics.median(p['prompt_time_ratio'] for p in pairs),
            median_ttft_ratio=statistics.median(p['ttft_ratio'] for p in pairs),
            repeated_decode_gain=all(p['prefill_matches'] and p['decode_matches']
                                     and p['decode_ratio'] > 1 for p in pairs),
        )
    return dict(workloads=results, eligible_for_decode_only_trial=[
        name for name, entry in results.items() if entry['repeated_decode_gain']],
        adopted=False)


def experiment():
    ctx = retained.jit_experiment()
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER, ctx.protocol = ROOT, KEY, THIS, ORDER, PLAN
    ctx.baseline, ctx.routes, ctx.evidence_reader.decide = baseline, routes, decision
    old_env, old_current, old_read = ctx.environment, ctx.current, ctx.evidence_reader.read_complete_suite

    def environment(row, plan):
        env = old_env(row, plan)
        require(plan['arm'] in ORDER and env.get(SELECTOR) == '0'
                and env.get('STRATA_SYCL_VERIFY_NATIVE_CAPTURE') == '0'
                and env.get('STRATA_SYCL_VERIFY_OVERLAP', '1') == '1'
                and not any(key in env for key in ('STRATA_SYCL_DECODE_STAGE_EXPERT_LAYER',
                                                   'STRATA_SYCL_DECODE_SEGMENT_CLOCK_REQUEST')),
                'unexpected inherited verifier policy')
        return dict(env, **{SELECTOR: str(int(plan['arm'] == 'separate')),
                            'STRATA_SYCL_VERIFY_ARENA_COPY': '1',
                            'STRATA_SYCL_VERIFY_PCIE_EARLY_AUDIT': '0'})

    def current(row):
        configs = [{k: v.replace(p['root'], '<process>') for k, v in environment(row, p).items() if k != SELECTOR}
                   for p in row['plans']]
        require(len(configs) == len(ORDER) and all(e == configs[0] for e in configs),
                'another startup setting differs between arms')
        return old_current(row)

    def read_complete(path, workload_id):
        evidence = old_read(path, workload_id)
        frozen = bank.previous.read(ROOT / 'record.json')['request_identities']
        require(retained.request_identities(evidence['samples']) == frozen, 'the frozen input differs')
        return evidence

    ctx.environment, ctx.current = environment, current
    ctx.evidence_reader.read_complete_suite = read_complete
    ctx.pins = retained.previous.context.pin_reader(ctx.pins, (THIS, retained.THIS, FOOTER_READER))
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
