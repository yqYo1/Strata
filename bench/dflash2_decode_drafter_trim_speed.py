"""Measure final-layer drafter trimming on the pinned 96K DFlash2 requests."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_drafter_trim_admission as admission
import dflash2_decode_qsa_query_pack_speed as comparison


bank, basis, primary, require = admission.bank, admission.basis, admission.primary, admission.require
build, qsa = admission.build, admission.shared
continuation, retained = primary.continuation, primary.retained
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_drafter_trim_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
REFERENCE, TRIMMED = admission.FIXTURE_ARMS
ORDER = (REFERENCE, TRIMMED, TRIMMED, REFERENCE)
INPUTS = {
    comparison.WORKLOAD: (comparison.READ, comparison.BODY),
    'varied-prose': (96274, '4e5ddbc03361a482d7cc542bc704c343e7298b5b04191acaefc60f6a1c2833fd'),
}
PLAN = dict(primary.PLAN, order=list(ORDER), inputs={name: list(identity) for name, identity in INPUTS.items()},
            scope='Two counterbalanced pairs on one executable. Switch final-layer draft row trimming only. '
                  'Keep QSA query packing disabled and stock expert placement fixed.',
            evidence='Bind a completed first-draft receipt to each long request. Compare sustained decode, '
                     'prompt time and client TTFT. Require identical input, output and reasoning hashes, '
                     'target expert work and draft counts in both pairs.',
            decision='Require a decode gain in both pairs on each workload, and median paired prompt and TTFT '
                     'ratios at most one. Retain each original sample. Agent, full context and RESTORE qualify separately.')


def baseline():
    reference = retained.baseline()
    native, identity = qsa.native_build()
    short = basis.validation.committed(bank.RESULT, (admission.KEY,))
    engine = native['binaries']['strata']
    fixture = native['binaries'][build.DRAFT_FIXTURE]
    binaries = (fixture, fixture, engine, engine)
    require(short == bank.previous.read(admission.ROOT / 'record.json') and retained.closed(short, 'closed')
            and short['native_source_commit'] == native['native_source_commit'] and short['build_sha256'] == identity
            and short['boot'] == reference['boot'] and short['driver'] == reference['driver']
            and short['runtime_manifest'] == reference['runtime_manifest']
            and native['base_binary'] == reference['binary'] and native['base_build_sha256'] == reference['native_build_sha256']
            and tuple(short['outcomes']) == admission.ORDER
            and all(short['outcomes'][arm]['passed'] and short['outcomes'][arm]['ownership_closed']
                    and short['outcomes'][arm]['native_exit_code'] == 0 and not short['outcomes'][arm]['fresh_faults']
                    and case['arm'] == arm and case['binary'] == binary
                    for case, arm, binary in zip(short['cases'], admission.ORDER, binaries, strict=True)),
            'require the same-build ring and real target-head parity')
    reference['fallback_physical_context_sha256'] = reference.pop('physical_context_sha256')
    return dict(reference, binary=engine, native_source_commit=native['native_source_commit'],
                native_build_sha256=identity, admission_sha256=bank.signature(short))


def read_suite(root, workload_id):
    evidence = continuation.read_complete_suite(root, workload_id)
    samples = [s for s in evidence['samples'] if s.get('workload') in INPUTS]
    require([s['workload'] for s in samples] == list(INPUTS)
            and all((s['read_tokens'], s['request_sha256']) == INPUTS[s['workload']]
                    and s['reused_tokens'] == 0 and s['generated_tokens'] >= 1024 and s['drafts_offered'] >= 256
                    for s in samples), 'the frozen 96K work or sustained decode evidence changed')
    return evidence


def routes(text, samples, arm):
    checked = primary.routes(text, samples, 'dflash2')
    qsa.capture_routes(text, qsa.REFERENCE)
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    for i, (header, sample) in enumerate(zip(headers, samples, strict=True)):
        if sample.get('workload') not in INPUTS:
            continue
        start = headers[i - 1].end() if i else 0
        rows = admission.EXECUTED.findall(text[start:header.start()])
        require(rows == [('4' if arm == TRIMMED else '8', '3')], 'wrong post-attention draft rows for timed request')
        checked[sample['workload']]['final_draft_rows'] = int(rows[0][0])
    return checked


def decision(processes):
    pairs = comparison.counterbalanced_pairs(processes, ORDER)
    results = {name: comparison.compare_workload(pairs, name) for name in INPUTS}
    return dict(workloads=results, eligible_for_qualification=all(r['eligible_for_qualification'] for r in results.values()),
                adopted=False)


def experiment():
    ctx = primary.experiment()
    original_environment, original_current, original_pins = ctx.environment, ctx.current, ctx.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.protocol, ctx.routes = baseline, PLAN, routes
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_suite, decision

    def environment(row, plan):
        env = original_environment(row, plan)
        require(all(name not in env for name in (qsa.FLAG, build.TRIM_FLAG, 'STRATA_TRACE', 'STRATA_DF2_TIMING')),
                'unexpected inherited decoder or timing setting')
        return dict(env, **{build.TRIM_FLAG: str(int(plan['arm'] == TRIMMED))})

    def current(row):
        normalized = [{key: value.replace(plan['root'], '<case>') for key, value in environment(row, plan).items()
                       if key != build.TRIM_FLAG} for plan in row['plans']]
        require(all(env == normalized[0] for env in normalized), 'another native setting changed between the arms')
        return original_current(row)

    def pins(revision):
        values = original_pins(revision)
        for name in (THIS, admission.THIS, comparison.THIS, qsa.THIS, qsa.suite.THIS, build.THIS):
            require((bank.P / name).read_bytes() == basis.validation.git('show', f'{revision}:{name}'),
                    'commit the exact drafter comparison input ' + name)
            values[name] = bank.sha(bank.P / name)
        return values

    ctx.environment, ctx.current, ctx.pins = environment, current, pins
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
