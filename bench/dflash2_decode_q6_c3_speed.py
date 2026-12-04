"""Measure DFlash2's three-column draft head on the pinned 96K code load."""
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_q6_c3_admission as admission
import dflash2_decode_qsa_query_pack_speed as paired


bank, primary, require = admission.bank, admission.reference.primary, admission.require
validation, reference = admission.validation, admission.reference
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_q6_c3_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
STOCK, C3 = admission.ORDER
ORDER = (STOCK, C3, C3, STOCK)
WORKLOAD = paired.WORKLOAD
PLAN = dict(paired.PLAN, order=list(ORDER),
            scope='Same compiled image and verified B570 configuration in both arms. Run the 96K thinking '
                  'code workload after the four official warmups. Change only the draft-head selector at exec.',
            clocks='Match actual fresh reads, prefill route, draft work and expert counts. Report TTFT, PP and TG '
                   'separately. Bind each draft-head call count to its completed native request.',
            decision='Advance on two matched-work decode wins with preserved prefill and TTFT as defined '
                     'by the shared paired reader. A changed output is reported separately from a fixed-work result. '
                     'Agent, prose, physical context and RESTORE need independent qualification.')


def baseline():
    base = reference.closed_jit_baseline()
    build, identity = admission.native()
    short = validation.committed(bank.RESULT, (admission.KEY,))
    engine = build['binaries']['strata']
    require(short == bank.previous.read(admission.ROOT / 'record.json')
            and reference.context.closed(short, 'closed') and short['build_sha256'] == identity
            and short['native_source_commit'] == build['native_source_commit']
            and build['base_binary'] == base['binary'] and build['base_build_sha256'] == base['native_build_sha256']
            and short['expert_ranking'] == base['expert_ranking']
            and short['expert_ranking_sha256'] == base['expert_ranking_sha256']
            and tuple(short['outcomes']) == admission.ORDER and all(c['binary'] == engine for c in short['cases'])
            and short['outcomes'][STOCK]['q6_c3_calls'] == 0 < short['outcomes'][C3]['q6_c3_calls']
            and short['outcomes'][STOCK]['request'] == short['outcomes'][C3]['request']
            and all(a['passed'] and a['ownership_closed'] and a['native_exit_code'] == 0 and not a['fresh_faults']
                    for a in short['outcomes'].values())
            and all(short[k] == base[k] for k in ('boot', 'driver', 'runtime_manifest')),
            'require the passing short C3 pair and exact B570 configuration before sustained timing')
    return dict(base, binary=engine, native_source_commit=build['native_source_commit'],
                native_build_sha256=identity, admission_sha256=bank.signature(short),
                request_identities={WORKLOAD: base['request_identities'][WORKLOAD]})


def routes(text, samples, arm):
    plan = bank.previous.read(ROOT / 'record.json')
    checked = primary.routes(text, samples, 'dflash2', workloads=(WORKLOAD,),
                             profile_check=lambda log: primary.continuation.standard.profiles.check_profile_startup(
                                 log, 'original', path=Path(plan['expert_ranking'])))
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    for i, (header, sample) in enumerate(zip(headers, samples, strict=True)):
        after = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        calls, = map(int, admission.FOOTER.findall(text[header.end():after]))
        if arm == STOCK:
            require(calls == 0, 'a stock request executed C3')
        if sample.get('workload') == WORKLOAD:
            require(arm == STOCK or calls > 0, 'no C3 calls in the timed draft workload')
            before = headers[i - 1].end() if i else 0
            reference.timing.check_image(text[before:header.start()], 'control', 1)
            checked[WORKLOAD]['q6_c3_calls'] = calls
    return checked


def experiment():
    ctx = reference.jit_experiment()
    inherited_environment, inherited_current, inherited_pins = ctx.environment, ctx.current, ctx.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.protocol, ctx.routes = baseline, PLAN, routes
    ctx.command = lambda plan: [*primary.continuation.command(plan), '--long-generation-workload', WORKLOAD]
    ctx.evidence_reader.read_complete_suite = paired.read_subset
    ctx.evidence_reader.decide = lambda processes: paired.compare_workload(
        paired.counterbalanced_pairs(processes, ORDER), WORKLOAD)

    def environment(row, plan):
        env = inherited_environment(row, plan)
        require(admission.FLAG not in env and 'STRATA_TRACE' not in env, 'unexpected selector or observer')
        return dict(env, **{admission.FLAG: str(int(plan['arm'] == C3))})

    def current(row):
        normalized = [{k: v.replace(p['root'], '<case>') for k, v in environment(row, p).items()
                       if k != admission.FLAG} for p in row['plans']]
        require(all(env == normalized[0] for env in normalized),
                'only the C3 switch may differ in the clean model comparison')
        return inherited_current(row)

    def pins(revision):
        values = inherited_pins(revision)
        for name in (THIS, admission.THIS, admission.scaffold.THIS, admission.suite.THIS, paired.THIS,
                     'bench/dflash2_decode_q6_c3_build.py'):
            path = bank.P / name
            require(path.read_bytes() == validation.git('show', f'{revision}:{name}'),
                    'commit the exact sustained comparison input ' + name)
            values[name] = bank.sha(path)
        return values

    ctx.environment, ctx.current, ctx.pins = environment, current, pins
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
