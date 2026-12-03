"""Compare stock and decode-only empty-PCIe omission on the same executable."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_empty_pcie_transition as transition
import decode_empty_pcie as screen


bank, primary, require = screen.bank, screen.primary, screen.require
retained, validation = screen.retained, transition.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_empty_pcie_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('inline', 'omit', 'omit', 'inline')
FLAG = transition.FLAG
WORKLOADS = screen.WORKLOADS
MAX_PAIRED_PREFILL_TIME_RATIO = 1.02
PLAN = dict(order=list(ORDER), input_case=primary.continuation.INPUT_CASE, workloads=list(WORKLOADS),
    scope='Two independent opposite-order pairs using the maintained bench.sh 96K code and prose requests. '
          'Use four standard warmups, thinking, and at least 1024 actual generated tokens per timed request.',
    mechanism='Use one coherent executable and the JIT prefill image. Switch only the decode empty-PCIe policy '
              'at startup. Preserve the ordinary Arena copy capability and the inline prompt graphs.',
    evidence='Reconcile each request with its native zero-copy footer and check completed omitted windows in '
             'the enabled arm. Require the same measured input, output, draft, prefill and CPU expert work '
             'to attribute an improvement to this change.',
    gate='For each workload require faster decode in both matched pairs, prompt time and TTFT paired medians '
         'at most baseline, and neither paired prompt time nor TTFT above the allowed ratio. Report attributions '
         'separately from workload speed and the 70 tok/s threshold.',
    max_paired_prefill_time_ratio=MAX_PAIRED_PREFILL_TIME_RATIO,
    stop='Stop on identity, input, route, ownership, validation or fault failure. Preserve all completed samples.',
    limits='This speed screen does not adopt a policy or qualify full context, RESTORE, or agent sessions.')


def baseline():
    reference = screen.baseline()
    native, identity, _ = transition.candidate_build()
    proved = validation.committed(bank.RESULT, (transition.KEY,))
    outcome = proved['outcome']
    cases = outcome['routes']
    require(proved == bank.previous.read(transition.ROOT / 'record.json')
            and transition.build.legacy.retained.closed(proved, 'closed')
            and proved['plan'] == transition.PLAN and outcome['passed'] and outcome['native_exit_code'] == 0
            and outcome['ownership_closed'] and outcome['boot_unchanged'] and not outcome['fresh_faults']
            and proved['binary'] == native['binaries']['strata'] and proved['native_build_sha256'] == identity
            and proved['native_source_commit'] == native['native_source_commit']
            and all(proved[k] == reference[k] for k in ('boot', 'driver'))
            and native['base_binary'] == reference['binary']
            and native['base_build_sha256'] == reference['native_build_sha256']
            and [c['effective_share'] for c in cases] == [0, 64, 0]
            and cases[0]['omitted'] == cases[0]['windows'] > 0 and cases[2]['omitted'] == cases[2]['windows'] > 0
            and cases[1]['omitted'] == 0 and cases[1]['copies']['completed_blobs'] > 0
            and cases[0]['prompt_capture_widths'] == [1, 4]
            and all(not c['prompt_capture_widths'] and c['decode_capture_widths'] for c in cases[1:]),
            'require the same-build closed three-request transition and actual positive-share transfers')
    original = bank.previous.read(screen.ROOT / 'record.json')
    original_row = validation.committed(bank.RESULT, (screen.KEY,))
    require(screen.experiment().compact(original) == original_row
            and transition.build.legacy.retained.closed(original_row, 'closed')
            and original_row['decision'] == screen.decision(original_row['processes'])
            and original_row['decision']['eligible_for_decode_only_trial'],
            'require the original closed graph screen and repeated matched gain')
    return dict(reference, binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                native_build_sha256=identity, zero_copy_screen_sha256=bank.signature(original_row),
                transition_sha256=bank.signature(proved), native_context_qualified=False)


def routes(text, samples, arm):
    checked = screen.routes(text, samples, 'inline')
    heads = list(re.finditer(primary.footer.HEADER, text, re.M))
    omissions = list(transition.OMISSION.finditer(text))
    expected = len(heads) if arm == 'omit' else 0
    require(arm in ORDER and len(omissions) == text.count('strata serve: SYCL_DECODE_EMPTY_PCIE ') == expected,
            'wrong omission arm or incomplete route receipts')
    for index, (head, receipt) in enumerate(zip(heads, omissions)):
        end = heads[index + 1].start() if index + 1 < len(heads) else len(text)
        require(head.end() <= receipt.start() < end, 'decode omission escaped the request')
        share, windows, omitted = map(int, receipt.groups())
        require(share == 0 and omitted == windows, 'an enabled zero-share request retained an empty projection')
        sample = samples[index]
        if 'workload' in sample:
            require(windows > 0 and 0 <= windows + sample['drafts_accepted'] - sample['generated_tokens'] <= 4,
                    'the omission count disagrees with the emitted verifier work')
            checked[sample['workload']]['decode_windows_omitted'] = omitted
    return checked


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER, 'the counterbalanced order changed')
    pairs = screen.decision([dict(p, arm='separate' if p['arm'] == 'omit' else 'inline') for p in processes])
    for entry in pairs['workloads'].values():
        entry['prefill_preserved'] = all(entry[k] <= 1 for k in ('median_prompt_ratio', 'median_ttft_ratio')) and all(
            p['prefill_matches'] and p['prompt_time_ratio'] <= MAX_PAIRED_PREFILL_TIME_RATIO
            and p['ttft_ratio'] <= MAX_PAIRED_PREFILL_TIME_RATIO for p in entry['pairs'])
        entry['eligible_for_further_qualification'] = entry['repeated_decode_gain'] and entry['prefill_preserved']
    classify = primary.continuation.suite.official.d.client.long_generation.classify_pair
    draft_classes = {arm: classify({name: dict(requests=[s for p in processes if p['arm'] == arm
        for s in p['evidence']['samples'] if s.get('workload') == name]) for name in WORKLOADS}, 2)
        for arm in ('inline', 'omit')}
    return dict(workloads=pairs['workloads'], observed_draft_classes=draft_classes,
                eligible_for_further_qualification=all(r['eligible_for_further_qualification']
                    for r in pairs['workloads'].values()),
                sustained_70_all_samples=all(p['evidence']['decode_rates'][w] >= 70
                    for p in processes if p['arm'] == 'omit' for w in WORKLOADS), adopted=False)


def experiment():
    ctx = retained.jit_experiment()
    stock = screen.experiment()
    old_current, original_reader = ctx.current, ctx.evidence_reader.read_complete_suite
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER, ctx.protocol = ROOT, KEY, THIS, ORDER, PLAN
    ctx.baseline, ctx.routes, ctx.evidence_reader.decide = baseline, routes, decision

    def environment(row, plan):
        env = stock.environment(row, dict(plan, arm='inline'))
        require(plan['arm'] in ORDER and not any(k in env for k in
                (FLAG, 'STRATA_TRACE', 'STRATA_DECODE_TIMING', 'STRATA_DRAFT_TIMING', 'LD_PRELOAD')),
                'keep the stock environment and exclude timing observers')
        return dict(env, **{FLAG: str(int(plan['arm'] == 'omit'))})

    def current(row):
        verified = old_current(row)
        original = bank.previous.read(screen.ROOT / 'record.json')
        donor = original['plans'][0]
        old_env = stock.environment(original, donor)
        require(bank.signature(old_env) == donor['environment_sha256'], 'the measured stock environment changed')
        for plan in row['plans']:
            env = environment(row, plan)
            require(env.pop(FLAG) == str(int(plan['arm'] == 'omit'))
                    and env == {k: v.replace(donor['root'], plan['root']) for k, v in old_env.items()}
                    and ctx.configuration(row, plan) == ctx.configuration(dict(original, binary=row['binary']), plan),
                    'the phase trial changed a stock setting outside the decode selector')
        return verified

    def read_complete(root, workload_id):
        evidence = original_reader(root, workload_id)
        frozen = bank.previous.read(ROOT / 'record.json')['request_identities']
        require(retained.request_identities(evidence['samples']) == frozen, 'the frozen 96K bodies differ')
        return evidence

    ctx.environment, ctx.current = environment, current
    ctx.evidence_reader.read_complete_suite = read_complete
    ctx.pins = retained.previous.context.pin_reader(stock.pins, (THIS, transition.THIS))
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
