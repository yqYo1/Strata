"""Check the high-plane decode route and compare it on the 96K DFlash2 request."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_kv_compact_long_trial as reference
import dflash2_decode_q6_high_plane_build as build


bank, require, trial = reference.bank, reference.require, reference.trial
FLAG = 'STRATA_SYCL_DECODE_Q6_DPAS_DENSE'
MODES = {'canonical': '1', 'reuse-high': 'reuse-high'}
CALLS = (40, 14, 22, 5)
CAPTURE_PREFIX = 'strata verify Q6_DPAS_C4: '
CAPTURE = re.compile(r'^' + re.escape(CAPTURE_PREFIX) +
                     r'implementation=(canonical|reuse-high) calls=(\d+),(\d+),(\d+),(\d+)$', re.M)
CHECK = 'dflash2_decode_q6_high_plane_admission_v1'
CHECK_ROOT = bank.B / CHECK.replace('_', '-')
CHECK_ORDER = ('host', *MODES)
SPEED = 'dflash2_decode_q6_high_plane_speed_v1'
SPEED_ROOT = bank.B / SPEED.replace('_', '-')
ORDER = ('canonical', 'reuse-high', 'reuse-high', 'canonical', 'canonical', 'reuse-high')


def native():
    base = trial.reference.closed_jit_configuration()
    record = bank.previous.read(build.ROOT / 'record.json')
    receipt = build.check_launch(record)
    require(record['driver'] == base['driver'], 'require the coherent Q6 model build on the retained runtime')
    return dict(base, binary=record['binaries']['strata'], native_source_commit=record['native_source_commit'],
                native_build_sha256=bank.signature(receipt)), record


def environment(ctx, base, plan):
    env = reference.environment(ctx, base, dict(plan, arm='compact'))
    require(env.get(FLAG) == '1', 'preserve the current dense C4 caller settings')
    mode = '1' if plan['arm'] == 'host' else MODES[plan['arm']]
    return dict(env, **{FLAG: mode})


def same_environment(plans, environments):
    normalized = [{k: v.replace(plan['root'], '<case>') for k, v in env.items() if k != FLAG}
                  for plan, env in zip(plans, environments, strict=True)]
    require(all(env == normalized[0] for env in normalized), 'another execution setting changed between arms')


def captures(text, arm, reads):
    ledger = reference.replay_routes(text, 'compact', reads)
    headers = list(re.finditer(trial.primary.footer.HEADER, text, re.M))
    markers = list(CAPTURE.finditer(text))
    require(arm in MODES and text.count(CAPTURE_PREFIX) == len(markers) == sum(ledger['width4_captures'])
            and all(m[1] == arm and tuple(map(int, m.groups()[1:])) == CALLS for m in markers),
            'wrong implementation or dense C4 capture shape counts')
    start = 0
    for header, expected in zip(headers, ledger['width4_captures'], strict=True):
        require(sum(start <= m.start() < header.start() for m in markers) == expected,
                'dense C4 capture does not belong to the request')
        start = header.end()
    return ledger


def inspect(text, arm, requests):
    ledger = captures(text, arm, [r['read'] for r in requests])
    headers = list(re.finditer(trial.primary.footer.HEADER, text, re.M))
    require(all(tuple(map(int, m.groups())) ==
                (r['read'], 0, r['read'], r['generated'], r['accepted'], r['offered'])
                for m, r in zip(headers, requests, strict=True)), 'native and wire request extents differ')
    work = [list(map(int, m)) for m in re.findall(trial.primary.footer.COPY, text, re.M)]
    require(len(work) == len(requests) and all(n > 0 for n in ledger['width4_replays'])
            and ledger['width4_captures'] == [1, 1, 1], 'exercise all three actual C4 graph captures')
    checked = dict(ledger, expert_work=work)
    if arm == 'reuse-high':
        previous = bank.previous.read(CHECK_ROOT / 'record.json')['outcomes']['canonical']
        require(previous['passed'] and previous['ownership_closed']
                and reference.phase.matched_work(previous, dict(routes=checked, requests=requests))
                and checked['compact_replays'] == previous['routes']['compact_replays'],
                'short, long and short output, draft or replay work changed')
    return checked


def check(action):
    ctx = bank.basis.core.source.device.load_module('dflash2_q6_high_plane_check', reference.__file__)
    ctx.CHECK, ctx.CHECK_ROOT, ctx.ORDER = CHECK, CHECK_ROOT, CHECK_ORDER
    ctx.CHECK_PLAN = dict(reference.CHECK_PLAN, order=list(CHECK_ORDER),
        trial='Keep compact width four fixed in a short, long, short sequence. Select only the dense C4 kernel.',
        stop='Require matched outputs, accepted drafts, expert work and C4 replays before speed measurement.')
    ctx.build = build
    inherited_pins = ctx.pins
    ctx.pins = lambda template, revision: trial.reference.previous.context.pin_reader(
        lambda pinned: inherited_pins(template, pinned), (build.TRIAL,))(revision)
    ctx.native, ctx.environment, ctx.inspect = native, environment, inspect
    inherited_inputs = ctx.check_inputs

    def check_inputs(revision):
        prompt_reference = trial.reference.closed_jit_configuration()
        record, envs, base, payloads = inherited_inputs(revision, prompt_reference=prompt_reference)
        same_environment(record['cases'][1:], envs[1:])
        return record, envs, base, payloads

    ctx.check_inputs = check_inputs
    ctx.check(action)


def baseline():
    base, _ = native()
    row = reference.validation.committed(bank.RESULT, (CHECK,))
    require(row == bank.previous.read(CHECK_ROOT / 'record.json') and row['stage'] == 'closed'
            and row['complete'] and row['passed'] and row['ownership_closed'] and not row['active']
            and all(row[k] == base[k] for k in ('boot', 'driver', 'binary', 'native_source_commit', 'native_build_sha256'))
            and tuple(row['outcomes']) == CHECK_ORDER
            and all(p['passed'] and p['ownership_closed'] and p['native_exit_code'] == 0 and not p['fresh_faults']
                    for p in row['outcomes'].values())
            and reference.phase.matched_work(*(row['outcomes'][arm] for arm in MODES)),
            'require matched short, long and short execution on the exact build')
    return dict(base, q6_high_plane_admission_sha256=bank.signature(row),
                request_identities={trial.WORKLOAD: base['request_identities'][trial.WORKLOAD]})


def routes(text, samples, arm):
    frozen = bank.previous.read(SPEED_ROOT / 'record.json')
    checked = trial.reference.jit_routes(text, samples, (trial.WORKLOAD,), frozen['expert_ranking'])
    require(len(samples) == 5 and samples[-1].get('workload') == trial.WORKLOAD,
            'four official warmups before the long thinking request')
    ledger = captures(text, arm, [r['read_tokens'] for r in samples])
    require(ledger['width4_replays'][-1] > 0 and ledger['width4_captures'][-1] == 1,
            'the timed long request must replay its captured decode C4 route')
    checked[trial.WORKLOAD]['q6_capture_ledger'] = ledger
    return checked


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER)
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] for p in processes), 'require independent, normally closed model processes')
    pairs = [(processes[0], processes[1]), (processes[3], processes[2]), (processes[4], processes[5])]
    result = trial.paired.compare_workload(pairs, trial.WORKLOAD)
    same_replays = all(a['routes'][trial.WORKLOAD]['q6_capture_ledger'] ==
                       b['routes'][trial.WORKLOAD]['q6_capture_ledger'] for a, b in pairs)
    return dict(result, matched_C4_replays=same_replays,
                eligible_for_qualification=same_replays and result['eligible_for_qualification'])


def experiment():
    ctx = reference.speed.experiment()
    template = trial.reference.jit_experiment()
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.ORDER = SPEED, SPEED_ROOT, build.TRIAL, ORDER
    ctx.environment = lambda base, plan: environment(template, base, plan)
    inherited_current = ctx.current

    def current(row):
        same_environment(row['plans'], [ctx.environment(row, p) for p in row['plans']])
        return inherited_current(row)

    ctx.current = current
    ctx.pins = trial.reference.previous.context.pin_reader(ctx.pins, (build.TRIAL, build.THIS, reference.THIS,
        reference.phase.THIS, reference.phase.pilot.THIS, *reference.phase.model.SOURCES))
    ctx.baseline, ctx.routes, ctx.evidence_reader.decide = baseline, routes, decision
    ctx.protocol = dict(trial.SPEED_PLAN, order=list(ORDER),
        scope='Three counterbalanced process pairs on the 96K thinking-enabled code request. Both arms use compact width four.',
        route_policy='Switch only dense C4 high-plane loads. Verify actual capture shapes and per-request compact replay counts.',
        decision='Require matched work and outputs, lower decode time in every pair, and median paired prefill and TTFT time ratios at most one.')
    return ctx


if __name__ == '__main__':
    if sys.argv[1:2] == ['--check']:
        check(*sys.argv[2:])
    else:
        trial.primary.clock.main(experiment())
