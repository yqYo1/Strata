"""Exercise an earlier compact cut after live and parked target prefixes."""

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
ORDER = ('fresh', 'parked')
CAPACITY = route.CONTEXT
START, CUT = 65535, 98304
ROWS = CAPACITY - START - 1
STATE = re.compile(r'^strata serve: STATE_HASH (.*)$', re.M)
SNAPSHOT = 'strata serve: SNAPSHOT_VERIFY '


def requests(arm, short):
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


def inspect(log, arm, responses, previous, pid, probe):
    proof = restore.validation.preload_evidence(log, pid)
    require(proof['loader'] == probe['loader']['path'] and not re.search(
        r'UR_RESULT_ERROR_|ZE_RESULT_ERROR_|cleanup failed|teardown uncertain|strata mtp: .*loaded|'
        r'conversation cache: (?:skip parking|discard invalid)', log), 'runtime or parking changed')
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
    ctx.runtime, ctx.inspect = runtime, inspect
    short = original.reset_prompt()
    ctx.requests = lambda arm: requests(arm, short)
    environment, command = ctx.environment, ctx.command

    def diagnostic_command(row, arm):
        argv = command(row, arm)
        argv[argv.index('--turn-token') + 1] = '-1'
        return argv

    ctx.command = diagnostic_command
    ctx.environment = lambda row, case: dict(environment(row, case), **{speed.SELECTOR: str(CUT)})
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
