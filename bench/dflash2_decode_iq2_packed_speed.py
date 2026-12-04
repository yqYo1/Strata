"""Compare the isolated IQ2_S decode steps on one admitted DFlash2 binary."""

from functools import partial
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_iq2_packed_admission as admission


bank, basis, retained, require = admission.bank, admission.basis, admission.retained, admission.require
build = admission.build
primary, stock = retained.primary, admission.stock
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = tuple(mode for triplet in build.COMPARISON['order'] for mode in triplet)
REQUESTS = {
    'regular-code': ['061e8dbcbdcbb6952b8b5adf3fadf8d44e10ec98bc14808d6d4de98e79ac1bcd', 96204],
    'varied-prose': ['4e5ddbc03361a482d7cc542bc704c343e7298b5b04191acaefc60f6a1c2833fd', 96274],
}
WORK = ('phase', 'request_sha256', 'prompt_tokens', 'read_tokens', 'reused_tokens',
        'generated_tokens', 'drafts_offered', 'drafts_accepted', 'output_sha256', 'reasoning_sha256')


def baseline(workload):
    reference = retained.closed_jit_baseline()
    native, identity, host_identity = admission.native_build()
    audit = basis.validation.committed(bank.RESULT, (admission.KEY,))
    plan = audit['plan']
    engine = native['binaries']['strata']
    require(audit == bank.previous.read(admission.ROOT / 'record.json')
            and build.legacy.retained.closed(audit, 'closed')
            and plan['build_sha256'] == identity and plan['phase_host_sha256'] == host_identity and plan['binary'] == engine
            and tuple(audit['outcomes']) == build.MODES
            and all(o['passed'] and o['ownership_closed'] and o['native_exit_code'] == 0 and not o['fresh_faults']
                    for o in audit['outcomes'].values())
            and plan['reference_build'] == reference['native_build_sha256']
            and all(plan[key] == reference[key] for key in ('boot', 'driver', 'runtime_manifest'))
            and plan['profile_sha256'] == reference['expert_ranking_sha256']
            and plan['draft_assets'] == reference['dflash2_assets']
            and plan['model_assets_sha256'] == bank.signature(reference['model_assets']),
            'admit the exact candidate, provider and placement through all three short cases')

    source = bank.previous.historic(build.delayed.SPEED, build.delayed.SPEED_KEY)
    expected = {workload: REQUESTS[workload]}
    for process in source['processes']:
        archived = retained.request_identities(process['evidence']['samples'])
        require(archived[workload] == expected[workload], 'the original counted 96K workload differs')
    return dict(reference, binary=engine, native_source_commit=native['native_source_commit'],
                native_build_sha256=identity, iq2_admission_sha256=bank.signature(audit),
                request_identities=expected)


def compare(reference, candidate, workload):
    a, b = (p['evidence']['samples'] for p in (reference, candidate))
    matched = len(a) == len(b) == 5 and all(
        all(x[key] == y[key] for key in WORK) for x, y in zip(a, b, strict=True))
    original, changed = (p['routes'][workload] for p in (reference, candidate))
    x, y = (next(s for s in samples if s.get('workload') == workload) for samples in (a, b))
    rates = [p['evidence']['decode_rates'][workload] for p in (reference, candidate)]
    return dict(matched=matched and original['expert_work'] == changed['expert_work']
                and all(original[key] == changed[key] for key in retained.previous.PREFILL_WORK),
                tg=rates, tg_ratio=rates[1] / rates[0],
                prefill_time_ratio=y['prompt_ms'] / x['prompt_ms'], ttft_ratio=y['ttft_s'] / x['ttft_s'])


def decision(processes, workload):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER)
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] for p in processes), 'require nine independently closed model processes')
    groups = [{p['arm']: p for p in processes[i:i + len(build.MODES)]}
              for i in range(0, len(processes), len(build.MODES))]
    decisions = {}
    for original, changed in build.COMPARISON['contrasts']:
        pairs = [compare(group[original], group[changed], workload) for group in groups]
        gain = statistics.geometric_mean(p['tg_ratio'] for p in pairs)
        wins = sum(p['tg_ratio'] > 1 for p in pairs)
        prefill_kept = all(statistics.median(p[key] for p in pairs) <= 1
                           for key in ('prefill_time_ratio', 'ttft_ratio'))
        decisions[original + '/' + changed] = dict(pairs=pairs, wins=wins, tg_geomean=gain,
            prefill_and_ttft_preserved=prefill_kept, eligible_for_qualification=(
                all(p['matched'] for p in pairs) and wins >= 2 and gain > 1 and prefill_kept))
    return dict(contrasts=decisions, adopted=False)


def experiment(workload):
    require(workload in REQUESTS and workload in primary.WORKLOADS, 'select a maintained 96K workload')
    ctx = retained.jit_experiment()
    base_env, base_config, base_command, base_current = ctx.environment, ctx.configuration, ctx.command, ctx.current
    key = 'dflash2_decode_iq2_packed_speed_' + workload.replace('-', '_') + '_v1'
    root = bank.B / key.replace('_', '-')
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = root, key, THIS, ORDER
    ctx.protocol = dict(build.COMPARISON, workload=workload, request=REQUESTS[workload],
                        triplets=build.COMPARISON['order'], order=list(ORDER))
    ctx.baseline = partial(baseline, workload)
    ctx.configuration = lambda row, plan: base_config(row, dict(plan, arm='dflash2'))
    ctx.command = lambda plan: [*base_command(plan), '--long-generation-workload', workload]

    def environment(row, plan):
        env = base_env(row, plan)
        require(env.get(admission.FLAG) == build.REFERENCE_MODE
                and not any(key in env for key in (stock.FLAG, 'STRATA_TRACE', 'STRATA_DECODE_TIMING'))
                and env.get(admission.AUDIT, '0') == env.get('STRATA_CPU_WORK_CENSUS', '0') == '0',
                'require the measured IQ2_S paired reference and clean stock-tail settings')
        return dict(env, **{admission.FLAG: plan['arm']})

    def current(row):
        normalized = [{k: v.replace(p['root'], '<process>') for k, v in environment(row, p).items()
                       if k != admission.FLAG} for p in row['plans']]
        require(all(env == normalized[0] for env in normalized), 'another native setting differs between arms')
        return base_current(row)

    def routes(text, samples, _arm):
        row = bank.previous.read(root / 'record.json')
        require('strata IQ2_GU_AUDIT' not in text and 'DFLASH2_CPU_TOP5' not in text
                and 'DFLASH2_CPU_TAIL_MASS' not in text, 'unexpected audit or CPU tail route in a clean run')
        return retained.jit_routes(text, samples, (workload,), row['expert_ranking'])

    def read_complete(process_root, workload_id):
        evidence = primary.continuation.read_complete_suite(process_root, workload_id, workloads=(workload,))
        require(retained.request_identities(evidence['samples']) == {workload: REQUESTS[workload]},
                'the exact counted workload changed')
        return evidence

    ctx.environment, ctx.current, ctx.routes = environment, current, routes
    ctx.pins = retained.previous.context.pin_reader(ctx.pins, (
        THIS, admission.THIS, admission.suite.THIS, build.THIS, 'tools/sycl/generation_engine.py'))
    ctx.evidence_reader.read_complete_suite = read_complete
    ctx.evidence_reader.decide = partial(decision, workload=workload)
    return ctx


if __name__ == '__main__':
    require(len(sys.argv) >= 3, 'choose one 96K workload and the next comparison stage')
    workload = sys.argv.pop(1)
    primary.clock.main(experiment(workload))
