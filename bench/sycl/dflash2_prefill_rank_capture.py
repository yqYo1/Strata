"""Capture and replay prompt-selected expert placement on the 96K DFlash2 requests."""

import fcntl
import math
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dflash2_blend_independent_capture as independent
import dflash2_prefill_dual_aot_continuation as retained
import dflash2_prefill_rank_build as build
import dflash2_prefill_rank_replay as rank
import adaptive_cpu_leaf_evidence as leaves


bank, primary, require = retained.bank, retained.primary, retained.require
KEY = 'dflash2_prefill_rank_capture_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
HOST_KEY = 'dflash2_prefill_rank_host_v1'
HOST_ROOT = bank.B / HOST_KEY.replace('_', '-')
HOST_OWNER = 'tools/sycl/measurement_owner.py'
HOST_STDOUT = 'MoE rank census host controls passed: before, across and after the tail cutoff; invalid geometry.\n'
HOST_LIMITS = dict(wall=30, cpu=30, rss_cap=1 << 30, text_cap=256 << 10,
                   file_cap=1 << 20, total_cap=2 << 20)
BLEND_RESTORE = 'dflash2_decode_blend_global_restore_v1'
BLEND_REPLAY = 'dflash2_decode_blended_rank_replay_v1'
COPY_CALIBRATION = 'prefill_copy_engine_v6'
COPY_RESULTS = bank.RESULT.with_name('cpu-profiler-current.json')
ORDER = ('code-first', 'prose-first', 'prose-repeat', 'code-repeat')
WORKLOAD = dict(zip(ORDER, ('regular-code', 'varied-prose', 'varied-prose', 'regular-code'), strict=True))
LEAF_ARMS = ('prose-first', 'code-repeat')
LEAF_FLAG = 'STRATA_CPU_SERVICE'
LEAF_OVERHEAD_FACTOR = 1.10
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
    fixed_reference='Score the previously measured 75%-code blended map on the same verifier routes. '
                    'Keep both the stock gate and the separate comparison with the blend. Charge installs '
                    'relative to stock with the same packed slot geometry.',
    switch_after_outputs=rank.SWITCH_AFTER, output_prefixes=list(rank.OUTPUT_PREFIXES),
    short_outputs='Score output prefixes including thinking on identical routes after the first eligible verifier window. '
                  'Charge both upload and stock restoration at the measured bulk-copy rates as a transfer-only '
                  'scenario. Keep the required per-output savings separate from actual request time.',
    cpu_leaf_arms=list(LEAF_ARMS), cpu_leaf_overhead_factor=LEAF_OVERHEAD_FACTOR,
    cpu_leaves='Observe one code and one prose capture on this build. Check worker bins against traced work. '
               'Use measured costs as a fixed-route replay only when output, routing, and expert work match '
               'the unobserved capture and their decode clocks stay within the observer envelope.',
    hindsight_bound='Use only the post-switch verifier trace to bound one same-layer update. '
                    'Relax the 96-swap and copy-byte caps independently and take the tighter upper bound '
                    'on work savings. Keep this reference out of the prompt-derived selectors and adoption gate.',
    additional_residency='On the same fixed routes, keep every stock resident expert and use the qualified leaf costs. '
                         'Use saved CPU time per aligned byte, with fractional loading allowed, to lower-bound the '
                         'extra cache bytes needed to meet the CPU-only 70 tok/s budget. Use this bound only after '
                         'the observer comparison passes. Ignore GPU and transfer time in this bound.',
    headroom='Retain only phase-bound decode graph capture free-memory readings for each width, when available. '
             'These round to 0.1 MiB and describe capture-time observations. An actual extra allocation requires '
             'a separate check of the memory budget, maximum allocation size and owner lifetimes.',
    retention='Keep compact estimates, the native work and the rank/trace hashes. Review raw counts, routes '
              'and the extra observer build for retirement after replay closes.')


def diagnostic_build():
    native = bank.previous.read(build.ROOT / 'record.json')
    require(build.legacy.retained.closed(native, 'built'), 'require the closed diagnostic build')
    build.check(native)
    return native, bank.signature(bank.builder.compact(native))


def host_fixture():
    validation = retained.basis.validation
    require(sys.executable == bank.basis.reference.model.PYTHON, 'use the pinned host interpreter')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build.builder.guards.no_model_owners([])
        require(not HOST_ROOT.exists() and HOST_KEY not in validation.committed(bank.RESULT),
                'one isolated rank host fixture attempt only')
        native, identity = diagnostic_build()
        revision = validation.git('rev-parse', 'HEAD').decode().strip()
        paths = (THIS, HOST_OWNER)
        sources = {path: bank.sha(bank.P / path) for path in paths}
        require(all((bank.P / path).read_bytes() == validation.git('show', f'{revision}:{path}') for path in paths),
                'commit the host fixture runner and owner first')
        binary = native['binaries'][build.HOST_TARGET]
        env = native['recipe']['environment']
        plan = dict(source_commit=revision, sources=sources, native_build_sha256=identity,
                    native_source_commit=native['native_source_commit'], binary=binary, command=[binary['path']],
                    environment_sha256=bank.signature(env), expected_stdout=HOST_STDOUT.strip(), limits=HOST_LIMITS)
        HOST_ROOT.mkdir(mode=0o700)
        bank.stage.write(HOST_ROOT / 'plan.json', plan)
        owner_type = build.builder.ownership
        owner = owner_type.Owner(HOST_ROOT / 'owned', lambda: bank.stage.write(
            HOST_ROOT / 'execution.json', dict(active=owner.active is not None, commands=owner.commands)))
        row = dict(plan, stage='failed', complete=False, passed=False)
        try:
            entry, out, err = owner.run('rank-host', plan['command'], env, build.TREE, **HOST_LIMITS)
            row.update(native_exit_code=entry.get('exit_code'), observation_error=entry.get('error'))
            require(owner_type.closed(entry) and entry['exit_code'] == 0 and not err.read_bytes()
                    and out.read_text() == HOST_STDOUT and bank.sha(binary['path']) == binary['sha256'],
                    'the same-build rank fixture must verify the complete cutoff and invalid geometry results')
            row.update(stage='closed', complete=True, passed=True, stdout_sha256=bank.sha(out))
        except BaseException as error:
            row['error'] = repr(error)
        finally:
            row.update(active=owner.active is not None,
                       ownership_closed=owner.active is None and all(map(owner_type.closed, owner.commands)))
            bank.stage.write(HOST_ROOT / 'record.json', row)
            results = bank.previous.read(bank.RESULT)
            results[HOST_KEY] = row
            bank.stage.write(bank.RESULT, results)
        require(row['passed'], row.get('error', 'rank host fixture failed'))


def fixed_reference():
    validation = retained.basis.validation
    proof = validation.committed(bank.RESULT, (BLEND_RESTORE,))
    replay = validation.committed(bank.RESULT, (BLEND_REPLAY,))
    selected = replay['selected_code_weight_quarters']
    candidate = replay['candidates'][selected]
    profile = bank.B / BLEND_RESTORE.replace('_', '-') / 'blend.bin'
    digest = proof['ranked_profile_sha256']['blend']
    cases = proof['outcomes']
    require(build.legacy.retained.closed(proof, 'closed') and cases['host']['passed']
            and all(cases[name]['passed'] and cases[name]['complete'] and cases[name]['ownership_closed']
                    and cases[name]['native_exit_code'] == 0 and not cases[name]['fresh_faults']
                    for name in ('short-blend', 'near-blend'))
            and replay['advance_to_independent_capture'] and selected == 3
            and proof['blend_rank_sha256'] == candidate['ranking_sha256']
            and bank.sha(profile) == digest, 'require the admitted frozen blend as a replay reference')
    return dict(path=str(profile), sha256=digest, ranking_sha256=candidate['ranking_sha256'],
                requested_expert_cache=candidate['requested_expert_cache'], proof_sha256=bank.signature(proof))


def bulk_copy_reference(driver):
    proof = retained.basis.validation.committed(COPY_RESULTS, (COPY_CALIBRATION,))
    samples = proof['analysis']['speed_processes']['sycl']
    rates = [p['median_requested_GB_s'] for p in samples]
    require(build.legacy.retained.closed(proof, 'closed') and proof['driver'] == driver
            and [p['label'] for p in samples] == [f'speed-{i}-sycl' for i in range(3)]
            and all(math.isfinite(rate) and rate > 0 for rate in rates),
            'require the three closed synchronized host-USM copy processes on the same driver')
    return dict(evidence_path=COPY_RESULTS.relative_to(bank.P).as_posix(), evidence_key=COPY_CALIBRATION,
                analysis_commit=proof['analysis_evidence_commit'], proof_sha256=bank.signature(proof),
                requested_GB_s=rates)


def baseline():
    ref = retained.closed_jit_baseline()
    native, identity = diagnostic_build()
    host = retained.basis.validation.committed(bank.RESULT, (HOST_KEY,))
    require(host == bank.previous.read(HOST_ROOT / 'record.json')
            and build.legacy.retained.closed(host, 'closed') and host['native_exit_code'] == 0
            and host['native_build_sha256'] == identity and host['binary'] == native['binaries'][build.HOST_TARGET]
            and host['native_source_commit'] == native['native_source_commit']
            and native['base_binary'] == ref['binary'] and native['base_build_sha256'] == ref['native_build_sha256'],
            'require the exact diagnostic build and its isolated host boundary proof')
    args = ref['validated_dflash2_args']
    require('-DSTRATA_CPU_SERVICE_PROFILE:BOOL=ON' in native['recipe']['configure']
            and args.count('--pool-workers') == 1 and args[args.index('--pool-workers') + 1] == '5',
            'rank capture uses the compiled leaf observer with five workers and the caller')
    manifest = Path(args[args.index('--pack') + 1]) / 'native_experts.txt'
    require(manifest.read_bytes() == (bank.P / MANIFEST).read_bytes()
            and ref['expert_ranking_sha256'] == rank.quota.PROFILE_SHA256, 'packed layout or rank differs')
    return dict(ref, binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                native_build_sha256=identity, rank_host_sha256=bank.signature(host),
                rank_manifest=dict(path=str(manifest), sha256=bank.sha(manifest)), fixed_blend=fixed_reference(),
                bulk_copy=bulk_copy_reference(ref['driver']))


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
    leaf = None
    if arm in LEAF_ARMS:
        observed = leaves.extract(text, samples, width=4, workers=5)[-1]
        require(observed['request'] == len(samples) and observed['thread_count'] == 6,
                'the long request must cover the five workers and caller')
        leaf = dict(cpu_ns=observed['cpu_ns'], thread_count=observed['thread_count'], formats=[
            dict(gu=g['gu'], down=g['down'], nt=g['nt'], jobs=g['jobs'],
                 cpu_ns={op: value['cpu_ns'] for op, value in g['operations'].items()}) for g in observed['format_nt']])
    else:
        require(not leaves.service.records(text), 'disabled CPU leaf observer emitted records')

    def read_trace():
        limit = row['budgets']['file_cap']
        require(trace.is_file() and 0 < trace.stat().st_size <= limit, 'missing/oversized owned route trace')
        with trace.open('rb') as stream:
            data = stream.read(limit + 1)
        require(0 < len(data) <= limit, 'route trace exceeded its size budget')
        return data

    scored = rank.score_request(frame, sample, route, row['expert_ranking'],
                                rank.replay.manifest_formats(metadata['path']), read_trace,
                                row['fixed_blend'], row['bulk_copy'], leaf)
    return dict(workload=workload, request_sha256=sample['request_sha256'], native_route=route, replay=scored)


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(p['passed'] and p['complete']
            and p['ownership_closed'] and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER),
            'require all four independent terminal captures')
    gates = {name: {p['arm']: rank.same_request_gain(p['routes']['replay'], name) for p in processes}
             for name in ('whole', 'recent')}
    blend = {name: {p['arm']: rank.same_request_gain(p['routes']['replay'], name, reference='fixed_blend')
                    for p in processes} for name in ('whole', 'recent')}
    leaf_conditions = {}
    for name in primary.WORKLOADS:
        control, observed = sorted((p for p in processes if p['routes']['workload'] == name),
                                   key=lambda p: p['arm'] in LEAF_ARMS)
        clean, traced = (p['evidence']['samples'][-1] for p in (control, observed))
        stock, profiled = (p['routes']['replay'] for p in (control, observed))
        require('cpu_leaves' not in stock and 'cpu_leaves' in profiled, 'one leaf observation per workload required')
        matched = all(clean[k] == traced[k] for k in ('request_sha256', 'output_sha256', 'reasoning_sha256',
                                                     *primary.continuation.WORK_FIELDS)) and all(
            stock[k] == profiled[k] for k in ('decode_route_sha256', 'window_sequence_sha256'))
        matched &= all(stock['cases'][method]['rank_sha256'] == profiled['cases'][method]['rank_sha256']
                       for method in ('whole', 'recent'))
        ratio = traced['decode_ms'] / clean['decode_ms']
        leaf_conditions[name] = dict(matched_work=matched, observer_time_ratio=ratio,
            eligible=matched and 1 / LEAF_OVERHEAD_FACTOR <= ratio <= LEAF_OVERHEAD_FACTOR)
    return dict(gates=gates, fixed_blend_work_gates=blend,
                eligible_for_placement_trial=[m for m, cases in gates.items() if all(cases.values())],
                cpu_leaf_observation=leaf_conditions, speed_qualified=False, adopted=False)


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
        require(RANK_END not in env and 'STRATA_TRACE' not in env and env.get(LEAF_FLAG, '0') == '0',
                'unexpected inherited observer')
        _, read = row['request_identities'][WORKLOAD[plan['arm']]]
        return dict(env, **{RANK_END: str(read - 1), 'STRATA_TRACE': '1',
                            LEAF_FLAG: str(int(plan['arm'] in LEAF_ARMS))})

    def pins(revision):
        values = base_pins(revision)
        modules = (rank, rank.replay, rank.quota, rank.adaptive)
        paths = (THIS, build.THIS, independent.THIS, HOST_OWNER, MANIFEST, 'tools/make_profile.py',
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
    if sys.argv[1:] == ['host-fixture']:
        host_fixture()
    else:
        primary.clock.main(experiment())
