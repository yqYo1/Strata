"""Compare active and parked DFlash2 continuation on the same serving build."""

from array import array
import fcntl
import hashlib
import math
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_sweep_logits as logits
import dflash2_prefill_sweep_restore as restored
from native_request_protocol import nonnegative

bank, basis, require, trace = restored.bank, restored.basis, restored.require, restored.trace
restore = restored.primary.restore
validation = basis.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_sweep_resume_logits_v2'
ROOT = bank.B / KEY.replace('_', '-')
DUMP = 'STRATA_SYCL_VERIFY_LOGITS'
HEADER = struct.Struct('<qii')
PREVIOUS = 'dflash2_prefill_sweep_resume_logits_v1'
ARMS = {'copy-restored': ('near-copy', True), 'split-restored': ('near-split', True),
        'split-active': ('near-split', False), 'copy-active': ('near-copy', False)}
LIMITS = dict(wall=2400, cpu=18000, rss_cap=104 << 30, text_cap=16 << 20,
              file_cap=40 << 20, total_cap=256 << 20)
PLAN = dict(order=list(ARMS),
            scope='Four independent serving processes with paired active and RAM-restored continuation on each schedule.',
            compare='Send the original prefix and suffix wires in all cases. RESTORE inserts the original unrelated '
                    'request. Hold pre-exec settings fixed within each schedule except private paths.',
            gates='Require matched native reuse, absolute verifier position and anchor, one finite FP32 distribution '
                  'at each request anchor, all eight width-four switch prompt windows in parked arms, '
                  'verified KV/snapshot and actual output. Record prefix repeatability before attributing '
                  'a same-schedule suffix difference to parking. Record the separate cross-schedule differences.',
            limits='Greedy target-verifier diagnostic with one output per request and zero offered drafts. '
                   'State and distribution comparison does not qualify general task quality or throughput.',
            stop='Stop on changed inputs, unexpected route, invalid rows, ownership or driver failure, or new Xe fault.')


def capture(name):
    return ROOT / name / 'verifier.f32'


def inputs(revision):
    ctx = restored.experiment()
    live = bank.previous.read(ctx.ROOT / 'record.json')
    require(live['stage'] == 'closed' and live['complete'] and live['passed'] and not live['active']
            and live['ownership_closed'], 'finish the paired serving RESTORE gate')
    ctx.current(live)
    previous = validation.committed(bank.RESULT, (PREVIOUS,))
    require(previous['stage'] == 'failed' and not previous['active']
            and previous['outcomes']['copy-restored']['native_exit_code'] == -signal.SIGXFSZ
            and all(previous['plan'][key] == live[key] for key in ('native_source_commit', 'native_build_sha256', 'binary')),
            'require the preserved same-build V1 file-limit failure')
    readers = (THIS, logits.THIS, 'tools/sycl/native_request_protocol.py')
    sources = restored.sweep.adapters.pin_reader(ctx.sources, readers)(revision)
    cases, envs = {}, {}
    for name, (reference, parked) in ARMS.items():
        original, = (x for x in live['plans'] if x['name'] == reference)
        require(bank.signature(ctx.environment(live, original)) == original['environment_sha256'],
                'original serving environment changed')
        root = ROOT / name
        env = ctx.environment(live, dict(original, root=str(root)))
        require(DUMP not in env and logits.DUMP not in env, 'unexpected inherited verifier observer')
        env[DUMP] = str(capture(name))
        indices = (0, 1, 2) if parked else (0, 2)
        envs[name] = env
        cases[name] = dict(root=str(root), reference=reference, parked=parked, indices=list(indices),
                           direct=original['direct'], command=original['command'], environment_sha256=bank.signature(env),
                           requests=[original['requests'][i] for i in indices],
                           capture_bytes=capture_size(len(indices), live['vocab_size']))
    normal = {name: {k: v.replace(cases[name]['root'], '<case>') for k, v in env.items()}
              for name, env in envs.items()}
    for left, right in (('copy-active', 'copy-restored'), ('split-restored', 'split-active')):
        require(normal[left] == normal[right] and cases[left]['command'] == cases[right]['command']
                and cases[left]['requests'][0] == cases[right]['requests'][0]
                and cases[left]['requests'][-1] == cases[right]['requests'][-1],
                'parking control changed the serving environment or target requests')
    a, b = normal['copy-active'], normal['split-active']
    require(a.keys() == b.keys() and {k for k in a if a[k] != b[k]} == {restored.sweep.SELECTOR}
            and cases['copy-active']['command'] == cases['split-active']['command'], 'another setting changes across schedules')
    plan = dict(PLAN, native_source_commit=live['native_source_commit'], native_build_sha256=live['native_build_sha256'],
                binary=live['binary'], sources_sha256=bank.signature(sources), source_commit=revision,
                restore_sha256=bank.signature(ctx.compact(live)), prior_failure_sha256=bank.signature(previous),
                vocabulary=live['vocab_size'], limits=LIMITS, cases=cases)
    require(all(c['capture_bytes'] < LIMITS['file_cap'] for c in cases.values()), 'capture exceeds its file budget')
    return plan, live, envs, ctx


def interact(io, case, vocab):
    info = {}
    while (line := io.line(600)).startswith('INFO '):
        info.update(item.split('=', 1) for item in line.split()[1:] if '=' in item)
    require(line == 'READY 262144 stop' and all(info.get(k) == v for k, v in restore.INFO.items()),
            'unexpected native context or placement')

    results = []
    workloads = restore.workloads(True)
    for index, receipt in zip(case['indices'], case['requests'], strict=True):
        ids, reused = workloads[index]
        wire = restore.protocol.wire(ids, 1)
        require(reused == receipt['reused'] and len(ids) == receipt['prompt'] and receipt['max_new'] == 1
                and len(wire) == receipt['wire_bytes'] and restore.signature_bytes(wire) == receipt['wire_sha256'],
                'frozen request bytes changed')
        for offset in range(0, len(wire), 256 << 10):
            io.send(wire[offset:offset + (256 << 10)])
        require(io.line(900) == f'RESUME {reused}', 'unexpected start of reused prefix')
        progress = []
        while (line := io.line(900)).startswith('PP '):
            _, position, prompt, *times = line.split()
            require(prompt == str(len(ids)) and position.isdecimal() and len(times) == 2
                    and all(map(nonnegative, times)) and (progress[-1] if progress else reused) < int(position) < len(ids),
                    'unexpected prefill publication')
            progress.append(int(position))
        require(line == f'REUSED {reused}' and progress and progress[-1] == len(ids) - 1, 'incomplete prefill work')
        emitted = io.line(180).split()
        done = io.line(180).split()
        require(len(emitted) == 2 and emitted[0] == 'T' and emitted[1].isdecimal() and int(emitted[1]) < vocab
                and len(done) == 15 and done[:3] == ['DONE', '1', str(len(ids))]
                and done[5] in ('length', 'stop') and done[6:9] == ['0', '0', str(reused)]
                and done[14] == str(len(ids) - reused) and all(map(nonnegative, (done[3], done[4], done[13])))
                and all(x.isdecimal() for x in done[9:13]), 'unexpected output, draft or DONE work')
        results.append(dict(prompt=len(ids), reused=reused, read=len(ids)-reused, anchor=ids[-1],
                            output_id=int(emitted[1]), finish=done[5], publications=progress))
    io.send(b'QUIT\n')
    io.exit(90)
    return results


def capture_size(count, vocab):
    require(count in (2, 3), 'unexpected request count')
    width4 = 8 if count == 3 else 0
    return (count + width4) * HEADER.size + (count + 4 * width4) * 4 * (1 + vocab)


def read_window(stream, pos, tokens, vocab):
    width = len(tokens)
    header = stream.read(HEADER.size)
    require(header == HEADER.pack(pos, width, vocab), 'unexpected verifier position, width or vocabulary')
    anchors = stream.read(4 * width)
    require(anchors == struct.pack(f'<{width}i', *tokens), 'unexpected verifier input tokens')
    raw = stream.read(vocab * width * 4)
    values = array('f')
    values.frombytes(raw)
    require(len(values) == vocab * width and all(map(math.isfinite, values)), 'incomplete or nonfinite verifier window')
    return values, hashlib.sha256(header + anchors + raw).hexdigest()


def read_windows(path, requests, vocab):
    require(array('f').itemsize == 4 and sys.byteorder == 'little' and vocab > 1, 'expected little-endian FP32')
    require(path.stat().st_size == capture_size(len(requests), vocab), 'unexpected verifier capture extent')
    windows = []
    with path.open('rb') as stream:
        for index, req in enumerate(requests):
            if len(requests) == 3 and index == 1:
                switch, reused = restore.workloads(True)[1]
                require(len(switch) == req['prompt'] == 33 and reused == req['reused'] == 0
                        and switch[-1] == req['anchor'], 'unexpected switch request')
                for pos in range(0, 32, 4):
                    read_window(stream, pos, switch[pos:pos + 4], vocab)
            values, digest = read_window(stream, req['prompt'] - 1, [req['anchor']], vocab)
            best = max(range(vocab), key=values.__getitem__)
            require(best == req['output_id'], 'logged target argmax and native output differ')
            windows.append((values, digest))
        require(not stream.read(1), 'unexpected extra verifier row')
    return windows


def inspect(text, live, case, ctx, requests, pid):
    proof = validation.preload_evidence(text, pid)
    require(proof['loader'] == live['native_validation_probe']['loader']['path']
            and not re.search(r'UR_RESULT_ERROR_|ZE_RESULT_ERROR_|terminate called|teardown uncertain|'
                              r'cleanup failed|conversation cache: (?:discard invalid|skip parking)|^strata mtp: .*loaded',
                              text, re.M), 'runtime validation or serving state failure')
    reference = live['outcomes'][case['reference']]
    original = [reference['requests'][i] for i in case['indices']]
    split = case['reference'] == 'near-split'
    snapshots = re.findall(r'^strata serve: SNAPSHOT_VERIFY (.*)$', text, re.M)
    restores = re.findall(r'^strata serve: conversation cache: restored (\d+) tokens \((live|checkpoint)\)', text, re.M)
    expected_restore = [('253919', 'live')] if case['parked'] else []
    require(restores == expected_restore and len(snapshots) == len(restores), 'missing or unintended RAM restore')
    if snapshots:
        snapshot = dict(v.split('=', 1) for v in snapshots[0].split())
        ref = reference['restore_payload']
        require(snapshot.keys() == ref.keys()
                and all(snapshot[k] == ref[k] for k in ref if k not in ('main', 'running')), 'snapshot readback extent changed')
    states = list(re.finditer(r'^strata serve: STATE_HASH L=.*$', text, re.M))
    require(len(states) == len(requests), 'missing serving active-state fingerprints')
    start, checks = 0, []
    for index, state, req, old in zip(case['indices'], states, requests, original, strict=True):
        frame = text[start:state.start()]
        start = state.end()
        hashes = dict(re.findall(r'(\w+)=([0-9a-f,-]+)', state[0]))
        require(set(hashes) == set(restore.ACTIVE_STATE + restore.STALE_STATE) and int(hashes['L']) == req['prompt'],
                'active-state hash keys or absolute extent differ')
        active = {k: hashes[k] for k in restore.ACTIVE_STATE}
        is_split_prefix = split and index == 0
        require(frame.count('strata prefill layer sweep:') == 3 * int(is_split_prefix),
                'unexpected actual sweep count')
        if is_split_prefix:
            restored.split_initial(ctx, frame, case, req)
        else:
            restore.require_store(frame, {'direct': False}, req)
            if index == 0:
                restored.primary.physical.verify_kv(frame, req['read'] - 1, old['kv_stage'])
            if index == 2:
                restored.primary.suffix_kv(frame, req, old['kv_stage'])
        audit, = [m for line in frame.splitlines() if (m := trace.taps.AUDIT.fullmatch(line))]
        first = max(req['reused'], req['prompt'] - trace.taps.TAIL)
        rows = req['prompt'] - 1 - first
        require(tuple(map(int, audit.groups()[:3])) == (first, rows, trace.taps.WIDTH), 'absolute tap tail changed')
        taps = list(audit.groups()[3:])
        require(f'strata DFlash2: eager, prompt_tail_rows={rows} cold_prefix=0 ' in frame, 'target ingestion changed')
        checks.append(dict(active=active, taps=taps,
                           reference_state=active == old['active_state'], reference_taps=taps == old['tap_digests'],
                           reference_output=restore.signature([req['output_id']]) == old['output_hash'],
                           reference_finish=req['finish'] == old['finish']))
    return dict(validation=proof, verified_restore=bool(restores), states=checks)


def compare_pair(arms, windows, left, right, request_index):
    a, b = (arms[k] for k in (left, right))
    la, lb = (windows[k][request_index] for k in (left, right))
    sa, sb = (arm['states'][request_index] for arm in (a, b))
    return dict(exact_distribution=la[1] == lb[1],
                states_changed=[k for k, v in sa['active'].items() if v != sb['active'][k]],
                tap_digests_changed=sum(x != y for x, y in zip(sa['taps'], sb['taps'], strict=True)),
                logits=logits.compare_logits(la[0], lb[0]))


def summary(outcomes, vocabulary):
    windows = {}
    for name, result in outcomes.items():
        actual = read_windows(capture(name), result['requests'], vocabulary)
        require([h for _, h in actual] == result['window_sha256'], 'retained logit row changed')
        windows[name] = actual
    pairs = {}
    for a, b in (('copy-active', 'copy-restored'), ('split-active', 'split-restored'),
                 ('copy-active', 'split-active'), ('copy-restored', 'split-restored')):
        prefix = compare_pair(outcomes, windows, a, b, 0)
        pairs[f'{a}/{b}'] = dict(prefix=prefix, suffix=compare_pair(outcomes, windows, a, b, -1),
                               prefix_repeatable=prefix['exact_distribution'] and not prefix['states_changed']
                               and prefix['tap_digests_changed'] == 0)
    return pairs


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    table = bank.previous.read(bank.RESULT)
    table[KEY] = row
    bank.stage.write(bank.RESULT, table)


def prepare():
    require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'inspect any previous attempt')
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    plan, *_ = inputs(revision)
    ROOT.mkdir(mode=0o700)
    for name in ARMS:
        for folder in ('tmp', 'cache'):
            (ROOT / name / folder).mkdir(mode=0o700, parents=True)
    save(dict(plan=plan, stage='prepared', outcomes={}, ownership_closed=True, active=False,
              passed=False, complete=False, speed_eligible=False))


def run(name):
    row = bank.previous.read(ROOT / 'record.json')
    earlier = tuple(ARMS)[:list(ARMS).index(name)]
    require(row == validation.committed(bank.RESULT, (KEY,)) and row['stage'] in ('prepared', 'running')
            and row['ownership_closed'] and not row['active'] and tuple(row['outcomes']) == earlier
            and all(o['passed'] for o in row['outcomes'].values()), 'exact frozen plan and completed previous arms required')
    plan, live, envs, ctx = inputs(row['plan']['source_commit'])
    require(plan == row['plan'], 'serving inputs changed')
    root = ROOT / name
    require(not (root / 'execution.json').exists() and not capture(name).exists(), 'inspect previous owner')
    cursor, = (line.removeprefix('-- cursor: ') for line in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15).splitlines()
        if line.startswith('-- cursor: '))
    outcome = dict(complete=False, host_probe_accepted=False)
    owner = restore.owner_module.Owner(root / 'owned', lambda: bank.stage.write(
        root / 'execution.json', dict(active=bool(owner.active), commands=owner.commands, outcome=outcome)))
    case = plan['cases'][name]
    try:
        def exchange(io, _entry):
            outcome['requests'] = interact(io, case, plan['vocabulary'])

        entry, _, stderr = owner.run(name, case['command'], envs[name], bank.P, interaction=exchange, **LIMITS)
        outcome['native_exit_code'] = entry['exit_code']
        require(restore.owner_module.closed(entry) and entry['exit_code'] == 0, 'native exit or ownership failed')
        requests = outcome['requests']
        outcome.update(inspect(stderr.read_text(), live, case, ctx, requests, entry['pid']))
        outcome['window_sha256'] = [h for _, h in read_windows(capture(name), requests, plan['vocabulary'])]
        if name == list(ARMS)[-1]:
            outcome['contrasts'] = summary(dict(row['outcomes'], **{name: outcome}), plan['vocabulary'])
            require(all(bank.sha(p) == h for p, h in live['drafter_assets'].items()), 'DFlash2 assets changed')
            basis.comparison.shared.models.model_pins(live['configuration'], live['model_assets'], full=True)
        require(inputs(plan['source_commit'])[0] == plan, 'frozen inputs changed during native execution')
        outcome.update(complete=True, host_probe_accepted=True)
    except BaseException as error:
        outcome['error'] = repr(error)
    finally:
        validation.finish(outcome, owner, cursor, live['boot'])
        passed = outcome['passed'] = outcome['passed'] and outcome.get('driver_after') == live['driver']
        row['outcomes'][name] = outcome
        done = passed and name == list(ARMS)[-1]
        row.update(stage='closed' if done else 'running' if passed else 'failed', complete=done,
                   passed=done, active=bool(owner.active), ownership_closed=outcome['ownership_closed'])
        owner.persist()
        save(row)
    require(passed, outcome.get('error') or 'inspect the verifier continuation diagnostic')
    print(name, 'verified native continuation windows', len(outcome['window_sha256']), flush=True)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(action in ('prepare', *ARMS) and sys.executable == basis.reference.model.PYTHON,
            'use the pinned interpreter and one planned serving diagnostic stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        prepare() if action == 'prepare' else run(action)
