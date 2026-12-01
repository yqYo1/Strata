"""Cancel a real split prefill at its first published cut and verify reuse."""

import fcntl
import math
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_sweep_restore as restored
from native_request_protocol import RequestProtocol

bank, basis, require, trace = restored.bank, restored.basis, restored.require, restored.trace
validation = basis.validation
restore = restored.primary.restore
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_sweep_stop_v1'
ROOT = bank.B / KEY.replace('_', '-')
CUT = restored.CASES[0][1]
LIMITS = dict(wall=1800, cpu=8400, rss_cap=104 << 30, text_cap=16 << 20,
              file_cap=32 << 20, total_cap=256 << 20)


def inputs(revision):
    ctx = restored.experiment()
    base = bank.previous.read(ctx.ROOT / 'record.json')
    require(base['stage'] == 'closed' and base['complete'] and base['passed'] and not base['active']
            and base['ownership_closed'], 'complete the same-build live RESTORE comparison first')
    ctx.current(base)
    near, = (case for case in base['plans'] if case['name'] == 'near-split')
    control, = (case for case in base['plans'] if case['name'] == 'short-copy')
    probes = (base['outcomes']['near-split'], base['outcomes']['short-copy'])
    require(all(p['passed'] and p['ownership_closed'] and not p['fresh_faults'] for p in probes),
            'missing closed split dispatch or same-build short reference')
    ids = tuple(restore.workloads(long)[0][0] for long in (True, False))
    wires = tuple(restore.protocol.wire(tokens, 1) for tokens in ids)
    requests = [case['requests'][0] for case in (near, control)]
    require((len(ids[0]), len(ids[1])) == (253919, 32769) and ids[0][:len(ids[1])] == ids[1]
            and all(restore.signature_bytes(wire) == request['wire_sha256']
                    and len(wire) == request['wire_bytes'] and request['reused'] == 0
                    for wire, request in zip(wires, requests, strict=True)), 'request bodies changed')
    env = ctx.environment(base, dict(near, root=str(ROOT)))
    pins = restored.sweep.adapters.pin_reader(ctx.sources, (THIS,))(revision)
    plan = dict(source_commit=revision, sources_sha256=bank.signature(pins),
                restore_evidence_sha256=bank.signature(ctx.compact(base)),
                native_source_commit=base['native_source_commit'], binary=base['binary'],
                native_build_sha256=base['native_build_sha256'], command=near['command'],
                environment_sha256=bank.signature(env), requests=requests, stop_after=CUT,
                limits=LIMITS, scope='After exactly one fully published sweep, STOP, require checked refill and '
                'fresh recovery from the same token prefix. A later header proves that a second sweep started.')
    return plan, base, env, wires, probes[1]['requests'][0]


def send_request(io, wire):
    for position in range(0, len(wire), 256 << 10):
        io.send(wire[position:position + (256 << 10)])


def stop_at_cut(io, wire, tokens):
    send_request(io, wire)
    progress = RequestProtocol(tokens, 1)
    progress.feed(io.line(600))
    require(progress.resumed and progress.position == 0, 'cancelled prompt must start fresh')
    for position in range(trace.CHUNK, CUT + 1, trace.CHUNK):
        line = io.line(900)
        require(line.startswith('PP '), 'expected batched publication before STOP')
        progress.feed(line)
        require(progress.position == position, 'unexpected publication before STOP')
    io.send(b'STOP\n')
    require(io.line(180) == 'REUSED 0', 'cancelled request published work after the cut')
    done = io.line(180).split()
    require(len(done) == 15 and done[:3] == ['DONE', '0', str(tokens)]
            and done[5:9] == ['cancel', '0', '0', '0'] and done[14] == str(CUT)
            and all(v.isascii() and v.isdecimal() for v in done[9:13])
            and all(math.isfinite(float(done[i])) and float(done[i]) >= 0 for i in (3, 4, 13)),
            'unexpected cancel reason, clocks, draft counts or completed extent')
    return dict(prompt=tokens, read=CUT, reused=0, generated=0, publications=progress.progress_count,
                finish='cancel')


def check_trace(text, pid, probe, control):
    proof = validation.preload_evidence(text, pid)
    require(proof['loader'] == probe['loader']['path'] and not re.search(
        r'UR_RESULT_ERROR_|ZE_RESULT_ERROR_|teardown uncertain|cleanup failed|strata mtp: .*loaded', text),
        'unexpected runtime validation or drafter selection')
    start, retry = list(trace.taps.REQUEST.finditer(text))
    require(tuple(map(int, start.groups())) == (253919, 0) and tuple(map(int, retry.groups())) == (32769, 0),
            'wrong cancellation and retry requests')
    aborted, recovered = text[start.start():retry.start()], text[retry.start():]
    _, *passes = re.split(r'(?m)(?=^strata prefill layer sweep:)', aborted)
    headers = [trace.SWEEP.fullmatch(frame.splitlines()[0]) for frame in passes]
    require(1 <= len(headers) <= 2 and all(headers), 'missing or excess sweep starts before cancellation')
    for header, (position, rows) in zip(headers, restored.CASES):
        scope, extent, actual, count, host_rows = map(int, header.groups())
        require((scope, extent, actual, count) == (0, 253918, position, rows) and 0 < host_rows <= extent,
                'cancellation on an unexpected sweep route')
    first_pass = passes[0]
    layers = [(kind, tuple(map(int, fields))) for kind, fields in trace.trace_records(first_pass)
              if kind in ('start', 'end')]
    expected = [receipt for layer in range(trace.LAYERS)
                for receipt in (('start', (layer,)), ('end', (layer, CUT // trace.CHUNK)))]
    require(layers == expected and '(cancelled)' in aborted and 'strata serve: STATE_HASH L=' not in aborted
            and 'strata DFlash2: eager,' not in aborted and trace.taps.AUDIT_PREFIX not in aborted,
            'first pass did not complete or cancelled state was published')
    store = restore.require_store(first_pass, {'direct': False}, {'read': CUT + 1})
    kv = restored.primary.physical.verify_kv(first_pass, CUT)
    for phase in ('lend', 'refill'):
        restore.capacity.one(aborted, f'^strata loan audit: phase={phase} table_entries=24576 table_match=1 '
                             r'free_bytes=\d+ total_bytes=\d+$', f'cancel loan {phase}')
    lent = int(restore.capacity.one(aborted, r'^strata loan audit: phase=payload rows=1256 bytes=2575206400 '
                                    r'lent=(\d+) same_slots=1 payload_match=1$', 'cancelled loan payload refill'))
    require(0 < lent <= 1256 and aborted.index('phase=lend ') < aborted.index('strata prefill layer sweep:')
            < aborted.index('strata prefill attention bank:') < aborted.index('phase=payload ')
            < aborted.index('phase=refill ') and 'strata prefill layer sweep:' not in recovered
            and 'strata serve: conversation cache: restored ' not in recovered, 'retry used uncommitted work')
    state = restore.capacity.one(recovered, r'^strata serve: STATE_HASH (L=.*)$', 'recovered active state')
    hashes = dict(re.findall(r'(\w+)=([0-9a-f,-]+)', state))
    require({k: hashes[k] for k in restore.ACTIVE_STATE} == control['active_state'], 'cancelled state leaked into retry')
    payloads = trace.taps.read_fresh_tap_payloads(recovered, (32769,))
    digests = payloads[0]['layer_digests']
    require([digests[layer] for layer in trace.taps.LAYERS] == control['tap_digests'], 'retry tap payload changed')
    return dict(validation=proof, starts=len(headers), between_passes=len(headers) == 1,
                completed_layers=trace.LAYERS, store=store, kv=kv, lent_slots_refilled=lent, retry_state_match=True)


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    table = bank.previous.read(bank.RESULT)
    table[KEY] = row
    bank.stage.write(bank.RESULT, table)


def run(row, base, env, wires, control):
    cursor, = (line.removeprefix('-- cursor: ') for line in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15).splitlines()
        if line.startswith('-- cursor: '))
    outcome = dict(complete=False, host_probe_accepted=False)
    owner = restore.owner_module.Owner(ROOT / 'owned', lambda: bank.stage.write(
        ROOT / 'execution.json', dict(active=bool(owner.active), commands=owner.commands, outcome=outcome)))

    def interact(io, _entry):
        info = {}
        while (line := io.line(600)).startswith('INFO '):
            info.update(item.split('=', 1) for item in line.split()[1:] if '=' in item)
        require(line == 'READY 262144 stop' and all(info.get(k) == v for k, v in restore.INFO.items()),
                'unexpected context or decode placement')
        outcome['cancel'] = stop_at_cut(io, wires[0], 253919)
        send_request(io, wires[1])
        retry = RequestProtocol(32769, 1, base['vocab_size'])
        while retry.done is None:
            retry.feed(io.line(900))
        require(restore.signature(retry.tokens) == control['output_hash'], 'retry output differs from the fresh control')
        outcome['retry'] = dict(prompt=32769, read=32769, reused=0, generated=1, output_hash=control['output_hash'])
        io.send(b'QUIT\n')
        io.exit(90)

    try:
        entry, _, stderr = owner.run('stop', row['plan']['command'], env, bank.P, interaction=interact, **LIMITS)
        outcome['native_exit_code'] = entry['exit_code']
        require(restore.owner_module.closed(entry) and entry['exit_code'] == 0, 'native exit incomplete')
        outcome['trace'] = check_trace(stderr.read_text(), entry['pid'], base['native_validation_probe'], control)
        require(outcome['trace']['between_passes'], 'STOP reached an early second sweep instead of the outer cut')
        require(all(bank.sha(p) == h for p, h in base['drafter_assets'].items()), 'DFlash2 input changed')
        basis.comparison.shared.models.model_pins(base['configuration'], base['model_assets'], full=True)
        outcome.update(complete=True, host_probe_accepted=True)
    except Exception as error:
        outcome['error'] = repr(error)
    finally:
        validation.finish(outcome, owner, cursor, base['boot'])
        outcome['passed'] = outcome['passed'] and outcome.get('driver_after') == base['driver']
        row.update(stage='closed' if outcome['passed'] else 'failed', outcome=outcome, complete=outcome['complete'],
                   passed=outcome['passed'], active=bool(owner.active), ownership_closed=outcome['ownership_closed'])
        save(row)
    require(outcome['passed'], outcome.get('error') or 'cancellation postconditions failed')
    print('STOP at', CUT, 'and same-prefix fresh restart passed.', flush=True)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(action in ('prepare', 'run') and sys.executable == basis.reference.model.PYTHON,
            'use the pinned interpreter and one cancellation stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'fresh STOP experiment required')
            revision = validation.git('rev-parse', 'HEAD').decode().strip()
            plan, *_ = inputs(revision)
            for folder in ('cache', 'tmp'):
                (ROOT / folder).mkdir(parents=True, mode=0o700)
            save(dict(plan=plan, stage='prepared', active=False, ownership_closed=True,
                      complete=False, passed=False, speed_eligible=False))
        else:
            row = bank.previous.read(ROOT / 'record.json')
            require(row == validation.committed(bank.RESULT, (KEY,)) and row['stage'] == 'prepared'
                    and not row['active'] and row['ownership_closed'] and not (ROOT / 'execution.json').exists(),
                    'commit the frozen STOP plan and use a fresh owner')
            plan, base, env, wires, control = inputs(row['plan']['source_commit'])
            require(plan == row['plan'], 'frozen STOP inputs changed')
            run(row, base, env, wires, control)
