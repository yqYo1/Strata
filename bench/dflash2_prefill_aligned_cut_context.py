"""Exercise an earlier compact cut through RESTORE, physical fill and STOP."""

import fcntl
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_aligned_cut_build as build
import dflash2_prefill_aligned_cut_route as route
import dflash2_prefill_aligned_cut_speed as speed
import dflash2_prefill_q8_value_context as physical
from prefill_workspace_admission import records


bank, basis, original, require = physical.bank, physical.basis, physical.original, physical.require
restore = original.restore
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_aligned_cut_context_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('ordinary', 'auto-full', 'fresh', 'parked', 'stop')
CAPACITY = route.CONTEXT
START, CUT = 65535, 98304
ROWS = CAPACITY - START - 1
STOP_READ = route.BOUNDARY_READ
STOP_SEND_ROWS = route.CHUNK
STATE = re.compile(r'^strata serve: STATE_HASH (.*)$', re.M)
SNAPSHOT = 'strata serve: SNAPSHOT_VERIFY '


def requests(arm, short):
    if arm == 'auto-full':
        for label, wire, accounting in original.requests('fresh', short):
            # Compare the post-fill reset with this controller's ordinary retry.
            yield ('retry' if label == 'a' else label), wire, accounting
        return
    if arm in ('ordinary', 'stop'):
        if arm == 'stop':
            ids = short + [256 + i % 16 for i in range(STOP_READ - len(short))]
            yield 'cancel', restore.protocol.wire(ids, 1), (STOP_READ, 0, 0)
        yield 'retry', restore.protocol.wire(short, original.RESET_OUTPUT), (len(short), original.RESET_OUTPUT, 0)
        return
    prefix = [i % original.TURN for i in range(START)]
    yield 'prefix', restore.protocol.wire(prefix, 1), (START, 1, 0)
    if arm == 'parked':
        yield 'switch', restore.protocol.wire(short, 1), (len(short), 1, 0)
    full = prefix + [256 + i % 16 for i in range(CAPACITY - START)]
    wire = b'CONSUME_FULL ' + ','.join(map(str, full)).encode() + b'\n'
    yield 'fill', wire, (CAPACITY, 0, START)


def runtime():
    native, seed = speed.basis()
    row = speed.baseline()
    screened = basis.validation.committed(bank.RESULT, (speed.BOUNDARY_KEY,))
    require(speed.timing.legacy.closed(screened) and screened['decision']['prefill_screen_passed']
            and screened['plan'] == speed.BOUNDARY_PLAN
            and all(screened[key] == row[key] for key in ('binary', 'native_build_sha256',
                                                         'native_source_commit', 'checks_sha256')),
            'complete the earlier-cut residency and timing comparison on this exact build')
    return native, dict(row, capacity_result_sha256=seed['capacity_result_sha256'],
                        boundary_result_sha256=bank.signature(screened)), row['native_build_sha256']


def stop_exchange(io, frozen, vocab, short):
    cancel, retry = requests('stop', short)
    original.terminal.ready(io)
    original.terminal.send_checked(io, cancel, frozen[0])
    require(io.line(600) == 'RESUME 0', 'STOP requires a fresh long request')
    for pos in range(route.CHUNK, CUT + 1, route.CHUNK):
        pp = io.line(900).split()
        require(len(pp) == 5 and pp[:3] == ['PP', str(pos), str(STOP_READ)],
                'unexpected publication before the earlier cut')
        if pos == STOP_SEND_ROWS:
            io.send(b'STOP\n')
    require(io.line(180) == 'REUSED 0', 'the cancelled request published beyond its first pass')
    done = io.line(180).split()
    require(len(done) == 15 and done[:3] == ['DONE', '0', str(STOP_READ)]
            and done[5:9] == ['cancel', '0', '0', '0'] and done[14] == str(CUT),
            'the earlier cut did not report a zero-output cancellation')
    return original.terminal.exchange(io, 'stop', frozen[1:], vocab, selected=(retry,))


def inspect_stop(log, responses, previous, pid, probe):
    first, retry = original.taps.REQUEST.finditer(log)
    require(tuple(map(int, first.groups())) == (STOP_READ, 0)
            and tuple(map(int, retry.groups())) == (original.RESET_READ, 0),
            'the native cancellation or retry extent changed')
    aborted = log[first.start():retry.start()]
    route.check_selection(aborted, 0, STOP_READ - 1, CUT, admitted=True)
    begin, = original.PASS_BEGIN.finditer(aborted)
    require(tuple(map(int, begin.groups())) == (0, CUT) and ' (cancelled)' in aborted
            and not any(marker in aborted for marker in (
                'strata serve: STATE_HASH L=', 'strata DFlash2: eager,', original.taps.AUDIT_PREFIX)),
            'STOP entered the second pass or published cancelled state')
    frame = aborted[begin.end():]
    generation = original.checked_loan(aborted)
    binding, = records(frame, 'strata prefill cache binding: ')
    require(binding == dict(generation=str(generation), parent_match='1', execution_distinct='1'),
            'the cancelled pass did not use the checked cache loan')
    retired = physical.resident_pass(frame, 0, CUT, direct=True)
    route.check_dispatch(frame, [(0, CUT)])
    kv = original.primary.suffix_kv(frame, dict(reused=0, read=CUT + 1))
    require(kv['mirror_D2H_bytes'] == CUT * 12 * original.KV.CELL_BYTES,
            'the cancelled pass did not complete its KV mirror')
    outcome = original.inspect(log[:first.start()] + log[retry.start():],
                               'ordinary', responses, previous, pid, probe)
    require(outcome['requests'] == previous['ordinary']['requests'],
            'the released cache or cancelled state changed the short retry')
    return dict(outcome, cancelled=dict(retired, kv=kv, generation=generation,
                                        stop_sent_after=STOP_SEND_ROWS, retry_from_zero=True))


def inspect(log, arm, responses, previous, pid, probe):
    proof = restore.validation.preload_evidence(log, pid)
    require(proof['loader'] == probe['loader']['path'] and not re.search(
        r'UR_RESULT_ERROR_|ZE_RESULT_ERROR_|cleanup failed|teardown uncertain|strata mtp: .*loaded|'
        r'conversation cache: (?:skip parking|discard invalid)', log), 'runtime or parking changed')
    if arm == 'ordinary':
        return original.inspect(log, arm, responses, previous, pid, probe)
    if arm == 'stop':
        return inspect_stop(log, responses, previous, pid, probe)
    markers = list(original.taps.REQUEST.finditer(log))
    states = list(STATE.finditer(log))
    require([(int(m[1]), int(m[2])) for m in markers] == [(res['prompt'], 0) for res in responses.values()],
            'native request markers differ from the checked restore workload')
    ends = [m.start() for m in markers[1:]] + [len(log)]
    for res, marker, state, end in zip(responses.values(), markers, states, ends, strict=True):
        require(marker.start() < state.start() < end, 'state publication belongs to another request')
        fields = dict(re.findall(r'(\w+)=([0-9a-f,-]+)', state[1]))
        require(set(fields) == set(restore.ACTIVE_STATE + restore.STALE_STATE)
                and int(fields['L']) == res['prompt'] and fields['mtp'] == '14650fb0739d0383',
                'target state extent or DFlash2 phase changed')
        res['state'] = {key: fields[key] for key in restore.ACTIVE_STATE}

    frame = log[markers[-1].start():]
    fill = responses['fill']
    require(fill['reused'] == START and fill['generated'] == 0
            and fill['publications'] == list(range(START + route.CHUNK, CAPACITY, route.CHUNK))
            and fill['generation'] == original.checked_loan(frame), 'restore suffix or final verifier commit differs')
    fill.update(route.resident_pair(frame, start=START, rows=ROWS, first_rows=CUT))
    bindings = records(frame, 'strata prefill cache binding: ')
    require(bindings == [dict(generation=str(fill['generation']), parent_match='1', execution_distinct='1')] * 2,
            'resident passes did not share the checked terminal cache loan')
    tap, = original.taps.read_fresh_tap_payloads(frame, (CAPACITY,))
    tap['layer_digests'] = {str(layer): digest for layer, digest in tap['layer_digests'].items()}
    fill['tap'] = tap

    outcome = dict(validation=proof, requests=responses)
    restore_boundary = log[states[-2].end():markers[-1].start()]
    if arm == 'parked':
        require(restore.capacity.one(restore_boundary,
            rf'^strata serve: conversation cache: restored ({START}) tokens \(live\) in [\d.]+ ms; parked=\d+ bytes=\d+$',
            'live RAM restore') == str(START), 'the intended prefix was not restored')
        snapshot, = records(restore_boundary, SNAPSHOT)
        require(snapshot['result'] == 'PASS' and snapshot['source'] == 'ram' and int(snapshot['upto']) == START
                and int(snapshot['main_layers']) == 12 and int(snapshot['running_bytes']) > 0
                and int(snapshot['main_bytes']) >= START * 12 * original.KV.CELL_BYTES
                and int(snapshot['draft'], 16) == 0
                and all(int(snapshot[key]) == 0 for key in ('cells', 'mode', 'resident', 'draft_bytes')),
                'restore lacks the complete KV and recurrent-state readback')
        outcome['snapshot'] = snapshot
        control = previous['fresh']['requests']
        require(all(responses['prefix'][key] == control['prefix'][key] for key in ('state', 'output_sha256'))
                and fill['state'] == control['fill']['state'] and fill['tap'] == control['fill']['tap'],
                'parking changed the same-prefix target state or DFlash2 handoff')
    else:
        require(SNAPSHOT not in log and 'strata serve: conversation cache: restored ' not in log,
                'live control unexpectedly restored a parked snapshot')
    return outcome


def experiment():
    ctx = physical.experiment()
    ctx.KEY, ctx.ROOT, ctx.ORDER = KEY, ROOT, ORDER
    ctx.RUNTIME_FIELDS += ('boundary_result_sha256',)
    route_source = Path(route.__file__).resolve().relative_to(bank.P).as_posix()
    ctx.SCRIPTS.extend((THIS, build.THIS, route_source, speed.THIS))
    ctx.runtime = runtime
    short = original.reset_prompt()
    ctx.requests = lambda arm: requests(arm, short)
    environment, command, exchange = ctx.environment, ctx.command, ctx.exchange
    inspect_full = ctx.inspect

    def diagnostic_command(row, arm):
        if arm == 'auto-full':
            return command(row, 'fresh')
        argv = command(row, arm)
        argv[argv.index('--turn-token') + 1] = '-1'
        return argv

    def diagnostic_environment(row, case):
        cut = 'auto' if case['arm'] == 'auto-full' else str(CUT)
        return dict(environment(row, case), **{speed.SELECTOR: cut})

    def inspect_case(log, arm, responses, previous, pid, probe):
        if arm != 'auto-full':
            return inspect(log, arm, responses, previous, pid, probe)
        outcome = inspect_full(log, 'fresh', responses, previous, pid, probe)
        fill = outcome['requests']['fill']
        require(fill['state']['L'] == str(CAPACITY) and fill['reused'] == fill['generated'] == 0,
                'the automatic cut did not reach the final physical slot from an empty prefix')
        return outcome

    ctx.command = diagnostic_command
    ctx.environment, ctx.inspect = diagnostic_environment, inspect_case
    ctx.exchange = lambda io, arm, frozen, vocab: (
        stop_exchange(io, frozen, vocab, short) if arm == 'stop' else exchange(io, arm, frozen, vocab))
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'use the pinned interpreter and one context stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment()
        ctx.prepare() if action == 'prepare' else ctx.run(action)
