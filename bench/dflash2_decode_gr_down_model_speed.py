"""Measure the decode-only GR change on the pinned 96K thinking code request."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_gr_down_model_check as admission
import dflash2_decode_qsa_query_pack_speed as reference


bank, basis, primary, require = reference.bank, reference.basis, reference.primary, reference.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_gr_down_model_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
STOCK, BATCHED = admission.ORDER
ORDER = (STOCK, BATCHED, BATCHED, STOCK)
WORKLOAD = reference.WORKLOAD
PLAN = dict(reference.PLAN, order=list(ORDER),
            scope='Same coherent executable, original expert profile, 96K thinking code body and four warm-ups. '
                  'Change only the batched width-four down selector at exec for the two counterbalanced pairs.',
            clocks='Require a real width-four decode capture initiated during the long request. '
                   'Report matched sustained generation, prefill and client TTFT separately.',
            decision='A decode gain requires both matched pairs to improve with identical model output and routing work. '
                     'Keep the paired prefill and TTFT preservation result separately. '
                     'Prose, agent, physical context and RESTORE require broader qualification.')


def baseline():
    model = primary.retained.baseline()
    built = bank.previous.read(admission.build.ROOT / 'record.json')
    ctx = admission.build.context()
    ctx.check(built, historical=True)
    identity = bank.signature(ctx.builder.compact(built))
    evidence = basis.validation.committed(bank.RESULT, (admission.KEY,))
    engine = built['binaries']['strata']
    require(evidence == bank.previous.read(admission.ROOT / 'record.json')
            and primary.retained.closed(evidence, 'closed') and evidence['build_sha256'] == identity
            and evidence['native_source_commit'] == built['native_source_commit']
            and evidence['boot'] == model['boot'] and evidence['driver'] == model['driver']
            and built['base_binary'] == model['binary'] and built['base_build_sha256'] == model['native_build_sha256']
            and tuple(evidence['outcomes']) == admission.ORDER
            and all(c['binary'] == engine for c in evidence['cases'])
            and all(p['passed'] and p['ownership_closed'] and p['native_exit_code'] == 0 and not p['fresh_faults']
                    for p in evidence['outcomes'].values()), 'require the committed short two-arm result on this exact image')
    model['fallback_physical_context_sha256'] = model.pop('physical_context_sha256')
    return dict(model, binary=engine, native_source_commit=built['native_source_commit'], native_build_sha256=identity,
                gr_down4_admission_sha256=bank.signature(evidence))


def routes(text, samples, arm):
    checked = primary.routes(text, samples, 'dflash2', workloads=(WORKLOAD,))
    heads = list(re.finditer(primary.footer.HEADER, text, re.M))
    index, = (i for i, sample in enumerate(samples) if sample.get('workload') == WORKLOAD)
    start = heads[index - 1].end() if index else 0
    frame = text[start:heads[index].start()]
    checked[WORKLOAD]['gr_reads'] = admission.capture_work(frame, arm, trace=False)['captures']
    return checked


def decision(processes):
    return reference.compare_workload(reference.counterbalanced_pairs(processes, ORDER), WORKLOAD)


def experiment():
    ctx = primary.experiment()
    original_environment, original_current, original_pins = ctx.environment, ctx.current, ctx.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.protocol, ctx.routes = baseline, PLAN, routes
    ctx.command = lambda plan: [*primary.continuation.command(plan), '--long-generation-workload', WORKLOAD]
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = reference.read_subset, decision

    def environment(row, plan):
        env = original_environment(row, plan)
        require(admission.FLAG not in env and 'STRATA_TRACE' not in env, 'unexpected selector or observer')
        return dict(env, **{admission.FLAG: str(int(plan['arm'] == BATCHED))})

    def current(row):
        normalized = [{key: value.replace(plan['root'], '<process>') for key, value in environment(row, plan).items()
                       if key != admission.FLAG} for plan in row['plans']]
        require(all(env == normalized[0] for env in normalized), 'another native setting differs between arms')
        return original_current(row)

    def pins(revision):
        values = original_pins(revision)
        for name in (THIS, admission.THIS, admission.build.THIS, admission.suite.THIS, reference.THIS):
            path = bank.P / name
            require(path.read_bytes() == basis.validation.git('show', revision + ':' + name),
                    'commit the exact GR comparison input: ' + name)
            values[name] = bank.sha(path)
        return values

    ctx.environment, ctx.current, ctx.pins = environment, current, pins
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
