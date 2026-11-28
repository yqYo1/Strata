"""Qualify the prefill-only lookahead before comparing clean request speed."""

import fcntl
from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_horizon_cache as cache
import dflash2_prefill_ple_record_window_check as checks
import dflash2_prefill_ple_tail_build as build

bank, wait, require = build.bank, build.wait, build.require
validate, early, load = build.validate, build.early, build.load
grouped, phase = cache.grouped, cache.phase
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_prefill_ple_tail_speed_v1'
TAIL_SELECTOR = 'STRATA_SYCL_PREFILL_PLE_TAIL_LOOKAHEAD'
CLEAN_ORDER = ('stock', 'lookahead', 'lookahead', 'stock')
SMOKE = {
    'cancel': ('dflash2_prefill_ple_tail_stop_v1', False),
    'direct': ('dflash2_prefill_ple_tail_parity_v1', True),
}


LOOKAHEAD = 'strata prefill PLE tail lookahead: '
LOOKAHEAD_FIELDS = re.compile(r'chunks=(\d+) reads=(\d+)')
WINDOW_FIELDS = re.compile(r'tokens_per_chunk=(\d+) window_chunks=(\d+)')


def lookahead_reads(text, enabled, chunks):
    """Check the opt-in route and count actual cross-chunk submissions."""
    markers = grouped.fields(text, LOOKAHEAD, LOOKAHEAD_FIELDS)
    if not enabled:
        require(not markers, 'prefill lookahead marker appeared in the stock arm')
        return 0
    require(len(markers) == 1, 'expect one prefill lookahead marker per full window')
    actual_chunks, reads = map(int, markers[0])
    require(actual_chunks == chunks and 0 <= reads <= 16 * (chunks - 1),
            'prefill lookahead submissions exceed the full-window budget')
    return reads


def clean_route(text, plan):
    window, = grouped.fields(text, grouped.MARKER, WINDOW_FIELDS)
    _, chunks = map(int, window)
    reads = lookahead_reads(text, plan.get('tail_lookahead', False), chunks)
    plain = ''.join(line for line in text.splitlines(keepends=True) if not line.startswith(LOOKAHEAD))
    result = grouped.clean_route(plain, dict(plan, arm='full'))
    return dict(result, tail_lookahead_reads=reads)


COMPARE = dict(
    order=list(CLEAN_ORDER), read=grouped.wait.READ,
    requests_per_process=grouped.wait.speed.RUNS, fresh_kv_tokens=0,
    scope='One exact technical-prose body with a full record window, the same PLE cache capacities '
          'and the same executable. Each arm is first once. Only tail lookahead differs.',
    decision='Require activity on the first request of both lookahead processes and repeated '
             'first prefill and TTFT improvement. Keep individual revisits, phase-specific '
             'correctness and the 1000 tok/s milestone separate.',
    stop='Stop on a changed source, build, workload, dispatch or model work, '
         'unclosed ownership, runtime validation failure or fresh Xe fault.')


def lookahead_environment(env, arm):
    require(arm in CLEAN_ORDER and env.get(grouped.SELECTOR) == 'all'
            and TAIL_SELECTOR not in env
            and env.get(grouped.attribution.ple.SELECTOR, '0') == '0',
            'the clean comparison requires the whole window and disabled PLE clocks')
    return dict(env, **{TAIL_SELECTOR: str(int(arm == 'lookahead'))})


def clean_after_execution(outcome, row, plan):
    grouped.clean_after_execution(outcome, row, plan)
    enabled = plan['arm'] == 'lookahead'
    counts = [route['tail_lookahead_reads'] for route in outcome['routes']]
    require(len(counts) == COMPARE['requests_per_process'] and (enabled or not any(counts)),
            'the clean request routes do not match the selected lookahead policy')
    outcome['lookahead_reads'] = counts


def clean_decision(processes):
    require(tuple(p['arm'] for p in processes) == CLEAN_ORDER and all(
        p['passed'] and p['complete'] and p['ownership_closed'] and p['clean_speed']
        and p['native_exit_code'] == 0 and not p['fresh_faults']
        and len(p['samples']) == len(p['lookahead_reads']) == COMPARE['requests_per_process']
        for p in processes), 'require every independently closed matched clean process')
    require(len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                 for p in processes}) == len(processes),
            'each stock/lookahead trial must run in a fresh process')
    pairs = []
    for stock, lookahead in ((processes[0], processes[1]), (processes[3], processes[2])):
        require(all(a['request_sha256'] == b['request_sha256']
                    and a['actual_read_tokens'] == b['actual_read_tokens'] == COMPARE['read']
                    and a['actual_reused_tokens'] == b['actual_reused_tokens'] == COMPARE['fresh_kv_tokens']
                    for a, b in zip(stock['samples'], lookahead['samples'], strict=True))
                and not any(stock['lookahead_reads']), 'benchmark input or actual route differs')
        pairs.append(dict(grouped.request_time_ratios(stock, lookahead),
                          first_prioritized_reads=lookahead['lookahead_reads'][0],
                          subsequent_prioritized_reads=lookahead['lookahead_reads'][1:]))
    revisit = {name: statistics.median(p[name] for p in pairs)
               for name in ('subsequent_pp_time', 'subsequent_ttft')}
    actual_activity = all(p['first_prioritized_reads'] > 0 for p in pairs)
    first_gain = all(p['first_pp_time'] < 1 and p['first_ttft'] < 1 for p in pairs)
    return dict(pairs=pairs, subsequent_median_ratios=revisit,
                actual_lookahead_in_both=actual_activity, repeated_first_gain=first_gain,
                advance_to_validation=actual_activity and first_gain,
                first_1000=[p['samples'][0]['prompt_ms'] <= COMPARE['read']
                            for p in processes if p['arm'] == 'lookahead'],
                adopted=False)


def native_check(case):
    key, whole = SMOKE[case]
    _, fixture = build.harness()
    fixture.SMOKE_KEY = fixture.FULL_SMOKE_KEY = key
    controller = load('ple_tail_validation', checks.__file__)
    controller.grouped = fixture
    harness, original_inputs = controller.experiment(whole)
    harness.ORDER = (case,)
    original_inspect = harness.inspect

    def inputs(revision):
        plan, reference, environments, requests, expected = original_inputs(revision)
        require((bank.P / THIS).read_bytes() == validate.git('show', revision + ':' + THIS)
                and set(environments) == {case}, 'commit the exact lookahead validation controller')
        env = environments[case]
        require(TAIL_SELECTOR not in env,
                'unexpected lookahead or queue instrumentation inherited')
        env[TAIL_SELECTOR] = '1'
        plan['cases'][case]['environment_sha256'] = bank.signature(env)
        plan['record_window_chunks'] = {case: plan['record_window_chunks'][case]}
        plan.update(lookahead=True, lookahead_controller_sha256=bank.sha(bank.P / THIS))
        return plan, reference, environments, requests, expected

    def inspect(text, pid, plan, name, responses, reference):
        outcome = original_inspect(text, pid, plan, name, responses, reference)
        if name == 'direct':
            count = lookahead_reads(text, True, outcome['record_window_chunks'])
            require(count > 0, 'the validated direct writer never issued a lookahead read')
            outcome['lookahead_reads'] = count
        return outcome

    harness.inspect = inspect
    return harness, inputs


def smoke(case, action):
    allowed = ('prepare', 'run')
    require(action in allowed, 'select one bounded lookahead validation stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        harness, inputs = native_check(case)
        root, key = harness.ROOT, harness.KEY
        if action == 'prepare':
            require(not root.exists() and key not in validate.committed(bank.RESULT),
                    'inspect the existing lookahead check before preparing')
            revision = validate.git('rev-parse', 'HEAD').decode().strip()
            plan, *_ = inputs(revision)
            for folder in ('cache', 'tmp'):
                (root / case / folder).mkdir(parents=True, mode=0o700)
            harness.save(dict(plan=plan, stage='prepared', outcomes={}, active=False, complete=False,
                              passed=False, ownership_closed=True, speed_eligible=False))
            return
        row = bank.previous.read(root / 'record.json')
        require(row == validate.committed(bank.RESULT, (key,)) and not row['active']
                and row['ownership_closed'] and not row['outcomes'] and row['stage'] == 'prepared',
                'commit the exact initial lookahead check before native execution')
        plan, reference, environments, requests, expected = inputs(row['plan']['source_commit'])
        require(row['plan'] == plan, 'lookahead validation inputs changed')
        harness.run(row, reference, case, environments[case], requests, expected)


def checked_native():
    ctx, fixture = build.harness()
    native = bank.previous.read(build.ROOT / 'record.json')
    require(wait.retained.closed(native, 'built'), 'require the completed candidate build')
    ctx.check(native)
    host = fixture.checked_host(native)
    binary = native['binaries']['strata']
    identity = bank.signature(early.builder.compact(native))
    smoke_hashes = {}
    for case, (key, _) in SMOKE.items():
        check = validate.committed(bank.RESULT, (key,))
        require(wait.retained.closed(check, 'closed') and tuple(check['outcomes']) == (case,),
                'require the same-build cancellation and direct-writer checks')
        outcome = check['outcomes'][case]
        require(check['plan']['binary'] == binary and check['plan']['native_build_sha256'] == identity
                and check['plan']['native_source_commit'] == native['native_source_commit']
                and check['plan']['host_fixture_sha256'] == host and check['plan']['lookahead']
                and outcome['passed'] and outcome['complete'] and outcome['ownership_closed']
                and outcome['native_exit_code'] == 0 and not outcome['fresh_faults']
                and (case != 'direct' or outcome['lookahead_reads'] > 0),
                'lookahead runtime evidence, fixture or executable changed')
        smoke_hashes[case] = bank.signature(check)
    return native, binary, identity, host, smoke_hashes


def experiment():
    local_cache = load('ple_tail_prefill_timing', cache.__file__)
    local_cache.ROOT = bank.B / KEY.replace('_', '-')
    local_cache.KEY, local_cache.ORDER = KEY, CLEAN_ORDER
    ctx = local_cache.experiment()
    original_environment, original_current = ctx.environment, ctx.current

    def baseline():
        reference = cache.baseline(cache.horizon.experiment())
        native, binary, identity, host, smoke_hashes = checked_native()
        require(native['whole_window_build_sha256'] == reference['native_build_sha256'],
                'the lookahead build does not descend from the timed whole-window source')
        return dict(reference, binary=binary, native_source_commit=native['native_source_commit'],
                    native_build_sha256=identity, host_fixture_sha256=host,
                    lookahead_check_sha256=smoke_hashes, native_context_qualified=False)

    def environment(row, plan):
        env = original_environment(row, dict(plan, arm='stock'))
        return lookahead_environment(env, plan['arm'])

    def current(row):
        environments = [{key: value.replace(plan['root'], '<process>')
                         for key, value in environment(row, plan).items() if key != TAIL_SELECTOR}
                        for plan in row['plans']]
        require(len(environments) == len(CLEAN_ORDER)
                and all(env == environments[0] for env in environments),
                'only the lookahead policy may differ between arms')
        return original_current(row)

    def route(text, plan):
        phase.check_first_cache(text, 'stock', 1)
        require(phase.TICKET not in text, 'the per-ticket cache observer is enabled')
        return clean_route(text, dict(plan, tail_lookahead=plan['arm'] == 'lookahead'))

    def after_execution(outcome, row, plan):
        text = (Path(plan['root']) / 'engine.stderr').read_text()
        require(not any(line.startswith(phase.START) for line in text.splitlines()),
                'the lookahead comparison requires the ordinary prefill cache')
        outcome['dedicated_cache_rows'] = 0
        clean_after_execution(outcome, row, plan)

    ctx.THIS, ctx.selector = THIS, TAIL_SELECTOR
    ctx.extra_sources = (*ctx.extra_sources, THIS, build.THIS, checks.THIS)
    ctx.baseline, ctx.environment, ctx.current = baseline, environment, current
    ctx.request_route, ctx.after_execution, ctx.decision = route, after_execution, clean_decision
    ctx.protocol.update(COMPARE, dedicated_cache_rows=0, added_cache_array_bytes=0,
                        limits='One exact prefill input. Qualify physical context, '
                        'live RESTORE, sustained decode and agent workloads separately.')
    return ctx


if __name__ == '__main__':
    require(sys.executable == bank.basis.reference.model.PYTHON, 'use the pinned controller interpreter')
    if sys.argv[1:2] == ['--smoke']:
        _, case, action = sys.argv[1:]
        require(case in SMOKE, 'select the lookahead cancellation or direct-writer check')
        smoke(case, action)
    else:
        wait.speed.clock.main(experiment())
