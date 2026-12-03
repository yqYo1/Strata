"""Capture and replay prompt-selected expert placement on the 96K DFlash2 requests."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dflash2_blend_independent_capture as independent
import dflash2_prefill_dual_aot_continuation as retained
import dflash2_prefill_rank_build as build
import dflash2_prefill_rank_replay as rank


bank, primary, require = retained.bank, retained.primary, retained.require
KEY = 'dflash2_prefill_rank_capture_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('code-first', 'prose-first', 'prose-repeat', 'code-repeat')
WORKLOAD = dict(zip(ORDER, ('regular-code', 'varied-prose', 'varied-prose', 'regular-code'), strict=True))
RANK_END = 'STRATA_SYCL_PREFILL_MOE_RANK_END'
MANIFEST = 'tests/data/native_experts/iq3_s.txt'
PLAN = dict(primary.PLAN, order=list(ORDER), opening_outputs=rank.OPENING, tail_rows=rank.RECENT,
    scope='Keep deployed expert placement. Collect prompt rank counts and the following stock verifier route '
          'in two independent 96K processes per thinking-enabled workload. Use the JIT prefill image, original '
          'warmups, stock static profile, no expert copies, no adaptive swaps and actual counted request bytes.',
    selection='Freeze full-prompt and final-8192-row choices before reading decode. Reuse the same-layer '
              'swap order, 1256 slots, protected 132-slot prefix, 96 swaps and 197913600 payload-byte cap. '
              'Charge complete verifier windows starting before output position 128 to the opening scope.',
    gate='Require the same method to reduce both CPU jobs and logical packed weight bytes across the full '
         'request in all four captures, with no increase in either metric at the opening. Reconcile stock '
         'work against each native footer. This is a route replay, with no placement or speed adoption.',
    retention='Keep compact estimates, the native work and the rank/trace hashes. Review raw counts, routes '
              'and the extra observer build for retirement after replay closes.')


def baseline():
    ref = retained.closed_jit_baseline()
    native = bank.previous.read(build.ROOT / 'record.json')
    require(build.legacy.retained.closed(native, 'built')
            and native['base_binary'] == ref['binary'] and native['base_build_sha256'] == ref['native_build_sha256']
            and native['rank_host'] == dict(passed=True, binary=native['binaries'][build.HOST_TARGET], exit_code=0),
            'require the exact diagnostic build and its checked host boundary fixture')
    build.check(native)
    args = ref['validated_dflash2_args']
    manifest = Path(args[args.index('--pack') + 1]) / 'native_experts.txt'
    require(manifest.read_bytes() == (bank.P / MANIFEST).read_bytes()
            and ref['expert_ranking_sha256'] == rank.quota.PROFILE_SHA256, 'packed layout or rank differs')
    return dict(ref, binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                native_build_sha256=bank.signature(bank.builder.compact(native)),
                rank_manifest=dict(path=str(manifest), sha256=bank.sha(manifest)))


def routes(text, samples, arm):
    row = bank.previous.read(ROOT / 'record.json')
    workload = WORKLOAD[arm]
    sample = samples[-1]
    require(len(samples) == 5 and sample['workload'] == workload
            and [sample['request_sha256'], sample['read_tokens']] == row['request_identities'][workload],
            'changed workload or warmup coverage')
    clean = re.sub(r'(?m)^strata trace:[^\n]*\n', '', text)
    route = retained.jit_routes(clean, samples, (workload,), row['expert_ranking'])[workload]
    native_work = route['expert_work']
    require(not any(native_work[k] for k in primary.footer.COPY_KEYS[:6]), 'expected the stock zero-copy decode')
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    require(rank.PREFIX not in text[:headers[-2].end()] and rank.PREFIX not in text[headers[-1].start():],
            'rank census escaped the long request')
    frame = text[headers[-2].end():headers[-1].start()]
    trace = ROOT / str(ORDER.index(arm)) / independent.TRACE
    metadata = row['rank_manifest']
    require(bank.sha(metadata['path']) == metadata['sha256']
            and bank.sha(row['expert_ranking']) == row['expert_ranking_sha256'], 'rank or manifest changed')

    def read_trace():
        limit = row['budgets']['file_cap']
        require(trace.is_file() and 0 < trace.stat().st_size <= limit, 'missing/oversized owned route trace')
        with trace.open('rb') as stream:
            data = stream.read(limit + 1)
        require(0 < len(data) <= limit, 'route trace exceeded its size budget')
        return data

    scored = rank.score_request(frame, sample, route, row['expert_ranking'],
                                rank.replay.manifest_formats(metadata['path']), read_trace)
    return dict(workload=workload, request_sha256=sample['request_sha256'], native_route=route, replay=scored)


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(p['passed'] and p['complete']
            and p['ownership_closed'] and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER),
            'require all four independent terminal captures')
    gates = {name: {p['arm']: rank.same_request_gain(p['routes']['replay'], name) for p in processes}
             for name in ('whole', 'recent')}
    return dict(gates=gates, eligible_for_placement_trial=[m for m, cases in gates.items() if all(cases.values())],
                speed_qualified=False, adopted=False)


def experiment():
    ctx = retained.jit_experiment()
    base_config, base_env, base_command, base_pins = ctx.configuration, ctx.environment, ctx.command, ctx.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.protocol, ctx.baseline, ctx.routes = PLAN, baseline, routes
    ctx.configuration = lambda row, plan: independent.config(base_config, row, plan)
    ctx.command = lambda plan: [*base_command(plan), '--long-generation-workload', WORKLOAD[plan['arm']]]
    ctx.evidence_reader.read_complete_suite = lambda root, name: primary.continuation.read_complete_suite(
        root, name, workloads=(WORKLOAD[ORDER[int(root.name)]],))
    ctx.evidence_reader.decide = decision

    def match_samples(current, previous):
        require(len(current) == len(previous) == 5, 'each capture needs the four frozen warmups')
        primary.clock.suite.official.matched(current[:-1], previous[:-1])

    def environment(row, plan):
        env = base_env(row, plan)
        require(RANK_END not in env and 'STRATA_TRACE' not in env, 'unexpected inherited rank observer')
        _, read = row['request_identities'][WORKLOAD[plan['arm']]]
        return dict(env, **{RANK_END: str(read - 1), 'STRATA_TRACE': '1'})

    def pins(revision):
        values = base_pins(revision)
        modules = (rank, rank.replay, rank.quota, rank.adaptive)
        paths = (THIS, build.THIS, independent.THIS, MANIFEST, 'tools/make_profile.py',
                 'tools/sycl/cpu_work_census.py', 'tools/sycl/adaptive_cpu_leaf_evidence.py',
                 'tools/sycl/cpu_service_evidence.py', 'tools/sycl/measurement_guards.py',
                 *(Path(mod.__file__).resolve().relative_to(bank.P).as_posix() for mod in modules))
        for name in paths:
            path = bank.P / name
            require(path.read_bytes() == retained.basis.validation.git('show', f'{revision}:{name}'),
                    'commit every rank evidence input: ' + name)
            values[name] = bank.sha(path)
        return values

    ctx.match_samples, ctx.environment, ctx.pins = match_samples, environment, pins
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
