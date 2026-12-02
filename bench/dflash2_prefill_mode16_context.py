"""Check physical context and a parked full image through the mode-16 server."""

import fcntl
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_qsa_overlay as overlay
import dflash2_primary_restore as primary
import dflash2_tap_payloads as taps
import prefill_terminal_server as terminal
from check_dflash2_model import request_ids

bank, basis, require = overlay.bank, overlay.basis, overlay.require
restore, speed = terminal.restore, overlay.speed
KV, one = primary.physical.kv, speed.workspace.one
CAPACITY, CUT, CHECKPOINT, TURN = taps.CAPACITY, 131072, 253918, 4095
PREVIOUS_KEY = 'dflash2_prefill_mode16_server_context_v1'
KEY = 'dflash2_prefill_mode16_server_context_v2'
TAP_KV_KEY = 'dflash2_prefill_tap_kv_server_context_v1'
CONTEXT_REFERENCE = '73e3ea57a457eb7816648b0ea83630100c914b8b'
KV_REUSE = 'STRATA_SYCL_PREFILL_KEEP_KV_STAGE'
SHORT_REFERENCE = '63c0c6353737c2fb4dc5ade7b1d6aa68da59531d'
RESET_READ, RESET_OUTPUT = 82, 16
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('ordinary', 'fresh', 'parked', 'stop')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PASS_BEGIN = re.compile(r'^strata prefill two-pass begin: start=(\d+) rows=(\d+)$', re.M)


def reset_prompt():
    previous = basis.validation.committed(bank.RESULT, (PREVIOUS_KEY,))
    failure = previous['outcomes']['ordinary']
    require(previous['stage'] == 'failed' and not previous['active']
            and not failure['passed'] and failure['native_exit_code'] == -15
            and failure['fresh_faults'] == [], 'preserve the first control rejection')
    reference = bank.previous.historic(SHORT_REFERENCE, 'dflash2_primary_tap_payload_v2')
    require(overlay.reference.closed(reference, 'closed'), 'recover the closed DFlash2 short control')
    target = basis.validation.committed(bank.RESULT, (overlay.VALIDATED_OVERLAY_KEY,))
    prompt = request_ids(Path(target['configuration']['tokenizer']))
    recorded = reference['plan']['cases']['smoke']['wire'][0]
    measured = reference['outcomes']['smoke']['requests'][0]
    require(recorded == dict(read=RESET_READ, output=32, sha256=prompt['wire_sha256'])
            and measured['accepted'] > RESET_OUTPUT and measured['generated'] == 32
            and measured['prompt'] == len(prompt['ids']) == RESET_READ
            and prompt['ids'][0] != 0 and TURN not in prompt['ids'],
            'recover the same proved speculative prompt without a checkpoint marker')
    return prompt['ids']


def requests(arm, short):
    def gen(label, ids, count, reuse=0):
        return label, restore.protocol.wire(ids, count), (len(ids), count, reuse)

    full = [i % TURN for i in range(CAPACITY)]
    full[CHECKPOINT] = full[-1] = TURN
    wire = b'CONSUME_FULL ' + ','.join(map(str, full)).encode() + b'\n'
    retry = gen('retry', short, RESET_OUTPUT)
    reset_a = gen('a', short, RESET_OUTPUT)
    reset_b = gen('b', short, RESET_OUTPUT)
    if arm == 'ordinary':
        yield 'ordinary-zero', restore.protocol.wire([2, 17], 0), 'ERR bad request: max_new'
        yield 'ordinary-terminal', wire, (
            'ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>')
        yield 'reserve', restore.protocol.wire(full, 1), (
            'ERR prompt (262144 tokens) + max_new (1) exceeds the context (262144)')
        yield reset_a
        yield reset_b
        yield retry
        return
    if arm == 'stop':
        ids = short + full[len(short):CHECKPOINT + 1]
        yield 'cancel', restore.protocol.wire(ids, 1), (len(ids), 0, 0)
        yield retry
        return
    yield 'short-terminal', b'CONSUME_FULL 2,17\n', (
        'ERR CONSUME_FULL requires exactly 262144 input tokens and physical context')
    yield 'fill', wire, (CAPACITY, 0, 0)
    yield reset_a
    if arm == 'parked':
        yield 'reject-parked', wire, terminal.PREFIX_ERROR
        yield gen('restore-full', full[:CHECKPOINT] + [401, 402, 403], 1, CHECKPOINT)
        yield reset_b


def command(row, arm):
    args = restore.argv(dict(row, configuration=dict(row['configuration'], args=row['validated_dflash2_args'])))
    if arm in ('fresh', 'parked'):
        args[0] = row['diagnostic']['path']
    checkpoint_options = (('--turn-token', TURN if arm == 'parked' else -1),
                          ('--prompt-cache-root', speed.CHUNK if arm == 'parked' else 0),
                          ('--tail-role-token', -1))
    for name, value in checkpoint_options:
        require(args.count(name) <= 1, 'ambiguous checkpoint option: ' + name)
        if name in args:
            args[args.index(name) + 1] = str(value)
        else:
            args.extend((name, str(value)))
    return args


def environment(row, case):
    env = speed.environment(row, dict(root=case['root'], index=0, arm='retain'))
    require(env['STRATA_SYCL_CACHE_SCRATCH_LEASE'] == env['STRATA_SYCL_PREFILL_SAME_QUEUE'] == '1'
            and env['STRATA_COMMIT_SYNC'] == '1' and env['EnableDirectSubmission'] == '0'
            and env['UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD'] == '1', 'checked SYCL runtime settings changed')
    return primary.native_environment(row, dict(env, STRATA_TRACE='1', STRATA_STATE_HASH='1',
        STRATA_SNAPSHOT_VERIFY='1', STRATA_SNAPSHOT_FULL_CAPTURE='1', STRATA_SYCL_CACHE_LOAN_AUDIT='1',
        STRATA_DFLASH2_TAP_PAYLOAD_AUDIT='1', STRATA_SYCL_PREFILL_SPLIT_HOST_RESIDUAL='2',
        STRATA_SYCL_PREFILL_QSA_PREFIX_OVERLAY='1'))


def resident_pass(text, start, rows, *, direct):
    residual = one(text, 'strata prefill: layer-major candidate, ')
    mode = one(text, 'strata MoE window configuration: ')
    bank_owner = one(text, 'strata MoE expert bank: ')
    admission = one(text, 'strata MoE accumulator admission: ')
    split = one(text, 'strata MoE split admission: ')
    layout = one(text, 'strata MoE long workspace complete: ')
    completion = one(text, 'strata MoE split complete: ')
    alias = one(text, 'strata prefill QSA prefix overlay: ')
    store = one(text, 'strata prefill attention bank: ')
    chunks = (rows + speed.CHUNK - 1) // speed.CHUNK
    alias_bytes = ((start + rows + 3) // 4 * 4) * 2056
    workspace = overlay.mode16_workspace(rows)
    fixed_bytes = workspace['fixed_bytes']
    free_bytes = int(admission['free_gpu_bytes'])
    require(all(residual[k] == str(v) for k, v in dict(tokens=rows, chunk=speed.CHUNK,
            residual_dtype='bf16', residual_element_bytes=2, residual_gpu_rows=rows,
            residual_gpu=rows * 20480, residual_host=0).items())
            and mode['requested_mode'] == mode['effective_mode'] == '16'
            and mode['maximum_rows'] == str(rows)
            and bank_owner['requested_slots'] == bank_owner['effective_slots'] == str(speed.SLOTS)
            and bank_owner['staged'] == '1' and bank_owner['residual_gpu_rows'] == str(rows),
            'a pass did not use the planned mode16 resident geometry')
    require(alias == dict(active='1', shared_bytes=str(alias_bytes))
            and overlay.qsa_prefix_bytes(text) == alias_bytes
            and int(split['tail_payload_bytes']) == workspace['tail_payload'] >= alias_bytes
            and int(split['extra_allocation_bytes']) == workspace['extra'] and split['active'] == '1'
            and admission['rows'] == admission['gpu_prefix_rows'] == layout['rows'] == completion['rows'] == str(rows)
            and int(admission['fixed_including_headroom_bytes']) == fixed_bytes <= free_bytes
            and layout['guards'] == '3_checked' and completion['guard'] == 'checked'
            and layout['final_drain'] == completion['final_drain'] == 'checked'
            and split['decode_changed'] == layout['decode_changed'] == completion['decode_changed'] == '0'
            and store == dict(requested=str(int(direct)), pieces=str(48 * chunks),
                              direct=str(48 * chunks if direct else 0),
                              requested_D2D_bytes=str(0 if direct else 48 * rows * 20480)),
            'a pass did not use the checked alias, guard, or selected store')
    return dict(start=start, rows=rows, alias_bytes=alias_bytes, admitted_bytes=fixed_bytes,
                available_bytes=free_bytes, store_D2D_bytes=int(store['requested_D2D_bytes']))


def checked_pass(text, start, rows, generation, *, reuse_tapped=False):
    result = resident_pass(text, start, rows, direct=True)
    binding = one(text, 'strata prefill cache binding: ')
    require(binding == dict(generation=str(generation), parent_match='1', execution_distinct='1'),
            'a pass used a different cache loan')
    edges = [line for line in text.splitlines() if line.startswith('strata trace: layer-major layer ')]
    chunks = (rows + speed.CHUNK - 1) // speed.CHUNK
    require(len(edges) == 96 and all(
        (a := KV.LAYER_START.fullmatch(edges[2 * layer])) and int(a[1]) == layer
        and (b := KV.LAYER_END.fullmatch(edges[2 * layer + 1])) and tuple(map(int, b.groups())) == (layer, chunks)
        for layer in range(48)), 'a pass skipped or reordered layer work')
    kv = primary.suffix_kv(text, dict(reused=start, read=rows + 1), reuse_tapped=reuse_tapped)
    require(kv['mirror_D2H_bytes'] == rows * 12 * KV.CELL_BYTES, 'a pass lost KV mirror bytes')
    return dict(result, kv=kv)


def checked_loan(frame):
    loan = re.findall(r'^strata cache loan: phase=(masked|ready) generation=(\d+) chunk=8192 '
                      r'first=(\d+) lent=(\d+) decode_ready=(\d)$', frame, re.M)
    require(len(loan) == 2 and [m[0] for m in loan] == ['masked', 'ready']
            and loan[0][1:4] == loan[1][1:4] and [m[-1] for m in loan] == ['0', '1']
            and int(loan[0][1]) > 0 and int(loan[0][3]) > 0
            and sum(map(int, loan[0][2:4])) == int(restore.INFO['expert_slots']),
            'the cache loan did not return to decode')
    return int(loan[0][1])


def full_request(frame, arm, response, *, reuse_tapped=False):
    batched = CHECKPOINT if arm == 'parked' else CAPACITY - 1
    read = list(re.finditer(r'^strata trace: read (\d+) tokens \(batched\) in [\d.]+ ms$', frame, re.M))
    require([int(m[1]) for m in read] == ([batched, CAPACITY - 1 - batched] if arm == 'parked' else [batched]),
            'actual server batching differs')
    batched_frame = frame[:read[0].start()]
    lead = one(batched_frame, 'strata prefill two-pass: ')
    require(lead == dict(active='1', start='0', first=str(CUT), second=str(batched - CUT)),
            'request did not select the two-pass route')
    starts = list(PASS_BEGIN.finditer(batched_frame))
    spans = [(0, CUT), (CUT, batched - CUT)]
    require([tuple(map(int, m.groups())) for m in starts] == spans, 'absolute pass ranges differ')
    generation = checked_loan(frame)
    require(response['generation'] == generation, 'terminal commit observed another loan')
    end = [starts[1].start(), len(batched_frame)]
    passes = [checked_pass(batched_frame[begin.end():finish], start, rows, generation, reuse_tapped=reuse_tapped)
              for begin, finish, (start, rows) in zip(starts, end, spans, strict=True)]
    result = dict(passes=passes, tap=taps.read_fresh_tap_payloads(frame, (CAPACITY,))[0])
    if arm == 'parked':
        suffix = primary.suffix_kv(frame[read[0].end():read[1].start()],
                                   dict(reused=batched, read=CAPACITY - batched))
        require(suffix['mirror_D2H_bytes'] == (CAPACITY - batched - 1) * 12 * KV.CELL_BYTES,
                'the last batched suffix lost KV mirror bytes')
        result['suffix_kv'] = suffix
    return result


def exchange(native_exchange, io, arm, frozen, vocab, short, *, stop_at_rows=CUT):
    if arm != 'stop':
        return native_exchange(io, arm, frozen, vocab)
    require(stop_at_rows in range(speed.CHUNK, CUT + 1, speed.CHUNK), 'invalid STOP publication position')
    cancel, retry = requests(arm, short)
    terminal.ready(io)
    terminal.send_checked(io, cancel, frozen[0])
    prompt = cancel[2][0]
    require(io.line(600) == 'RESUME 0', 'STOP check requires a fresh long prompt')
    for pos in range(speed.CHUNK, CUT + 1, speed.CHUNK):
        pp = io.line(900).split()
        require(len(pp) == 5 and pp[:3] == ['PP', str(pos), str(prompt)], 'wrong first-pass publication extent')
        if pos == stop_at_rows:
            io.send(b'STOP\n')
    require(io.line(180) == 'REUSED 0', 'publication continued after STOP')
    done = io.line(180).split()
    require(len(done) == 15 and done[:3] == ['DONE', '0', str(prompt)]
            and done[5:9] == ['cancel', '0', '0', '0'] and done[14] == str(CUT),
            'cancelled request changed output, reuse or the reported position')
    return native_exchange(io, arm, frozen[1:], vocab, selected=(retry,))


def stop_receipt(log, *, reuse_tapped=False):
    first, retry = list(taps.REQUEST.finditer(log))
    require(tuple(map(int, first.groups())) == (CHECKPOINT + 1, 0)
            and tuple(map(int, retry.groups())) == (RESET_READ, 0), 'STOP or retry request extent differs')
    aborted = log[first.start():retry.start()]
    lead = one(aborted, 'strata prefill two-pass: ')
    require(lead == dict(active='1', start='0', first=str(CUT), second=str(CHECKPOINT - CUT)),
            'cancelled request missed the planned two-pass route')
    span, = PASS_BEGIN.finditer(aborted)
    require(tuple(map(int, span.groups())) == (0, CUT)
            and ' (cancelled)' in aborted and 'strata serve: STATE_HASH L=' not in aborted
            and 'strata DFlash2: eager,' not in aborted and taps.AUDIT_PREFIX not in aborted,
            'STOP was not between passes or published cancelled state')
    receipt = dict(checked_pass(aborted[span.end():], 0, CUT, checked_loan(aborted), reuse_tapped=reuse_tapped),
                   output_tokens=0, retry_from_zero=True)
    return receipt, retry.start()


def inspect(log, arm, responses, previous, pid, probe, *, reuse_tapped=False):
    proof = restore.validation.preload_evidence(log, pid)
    require(proof['loader'] == probe['loader']['path'] and not re.search(
        r'UR_RESULT_ERROR_|ZE_RESULT_ERROR_|cleanup failed|teardown uncertain|strata mtp: .*loaded|'
        r'conversation cache: (?:skip parking|discard invalid)', log), 'runtime, backend or parking changed')
    outcome = dict(validation=proof, requests=responses)
    if arm == 'stop':
        outcome['cancelled'], retry_start = stop_receipt(log, reuse_tapped=reuse_tapped)
        log = log[retry_start:]
    states = list(re.finditer(r'^strata serve: STATE_HASH L=.*$', log, re.M))
    start = 0
    for (label, res), state in zip(responses.items(), states, strict=True):
        frame, start = log[start:state.start()], state.end()
        fields = dict(re.findall(r'(\w+)=([0-9a-f,-]+)', state[0]))
        minimum = res['prompt'] + max(res['generated'] - 1, 0)
        extra = int(restore.INFO['spec']) - 1 if res['generated'] > 1 else 0
        require(set(fields) == set(restore.ACTIVE_STATE + restore.STALE_STATE)
                and minimum <= int(fields['L']) <= min(CAPACITY, minimum + extra)
                and fields['mtp'] == '14650fb0739d0383', 'incomplete target-only state publication')
        res['state'] = {k: fields[k] for k in restore.ACTIVE_STATE}
        if label == 'fill':
            res.update(full_request(frame, arm, res, reuse_tapped=reuse_tapped))
        elif label == 'restore-full':
            require(res['reused'] == CHECKPOINT and
                    restore.capacity.one(frame, rf'^strata serve: conversation cache: restored ({CHECKPOINT}) tokens '
                        r'\(checkpoint\) in [\d.]+ ms; parked=\d+ bytes=\d+$', 'full-image checkpoint') == str(CHECKPOINT),
                    'wrong restored checkpoint')
            snap = dict(p.split('=', 1) for p in restore.capacity.one(
                frame, r'^strata serve: SNAPSHOT_VERIFY (.*)$', 'full-image readback').split())
            require(snap['result'] == 'PASS' and snap['source'] == 'ram' and int(snap['upto']) == CAPACITY
                    and int(snap['main_layers']) == 12 and int(snap['main_bytes']) >= 12 * CAPACITY * KV.CELL_BYTES
                    and int(snap['running_bytes']) > 0 and int(snap['draft'], 16) == 0
                    and all(int(snap[k]) == 0 for k in ('cells', 'mode', 'resident', 'draft_bytes')),
                    'full parked image or target-only snapshot changed')
            res['snapshot'] = snap
        else:
            require('strata cache loan: phase=masked' not in frame
                    and (f'strata prefill policy: requested=throughput route=cache-window '
                         f'tokens={RESET_READ - 1} chunk=8192') in frame,
                    'short reset did not use the decode layout')
            if label == 'retry':
                tap = taps.read_fresh_tap_payloads(frame, (RESET_READ,))[0]
                tap['layer_digests'] = {str(layer): digest for layer, digest in tap['layer_digests'].items()}
                res['tap'] = tap
            if arm != 'ordinary':
                require(res == previous['ordinary']['requests'][label], 'short recovery request changed: ' + label)
    return outcome


def runtime():
    native = bank.previous.read(overlay.TWO_PASS_BUILD_ROOT / 'record.json')
    require(overlay.reference.closed(native, 'built'), 'complete the owned two-pass build first')
    overlay.build_context(two_pass=True).check(native)
    row = overlay.reference.baseline()
    return native, row, bank.signature(bank.builder.compact(native))


def parity_fields(outcome):
    # Normalize tap layer keys to match the serialized reference. Check each
    # pass's exact reload and reuse counts separately in checked_pass.
    fields = json.loads(json.dumps({name: outcome[name] for name in ('requests', 'cancelled') if name in outcome}))
    passes = [p for request in fields['requests'].values() for p in request.get('passes', ())]
    if 'cancelled' in fields:
        passes.append(fields['cancelled'])
    for p in passes:
        del p['available_bytes'], p['kv']['reloaded_pages'], p['kv']['reused_pages']
    return fields


def configure_tap_kv(ctx):
    import dflash2_prefill_tap_kv_build as build

    reference = bank.previous.historic(CONTEXT_REFERENCE, KEY)
    require(overlay.reference.closed(reference, 'closed') and reference['order'] == list(ORDER)
            and reference == basis.validation.committed(bank.RESULT, (KEY,)),
            'recover the exact closed mode-16 controls')
    ctx.KEY, ctx.ROOT = TAP_KV_KEY, bank.B / TAP_KV_KEY.replace('_', '-')
    ctx.SCRIPTS.extend((build.THIS, overlay.build.THIS))

    def tap_runtime():
        native = bank.previous.read(build.ROOT / 'record.json')
        require(overlay.reference.closed(native, 'built')
                and native['two_pass_build_sha256'] == reference['build_sha256'],
                'complete the candidate build projected from the measured context controls')
        build.check_retained(native)
        return native, overlay.reference.baseline(), bank.signature(bank.builder.compact(native))

    def tap_inspect(log, arm, responses, previous, pid, probe):
        outcome = inspect(log, arm, responses, previous, pid, probe, reuse_tapped=True)
        require(parity_fields(outcome) == parity_fields(reference['outcomes'][arm]),
                'KV reuse changed the state, tap, snapshot, or completed work: ' + arm)
        return dict(outcome, mode16_reference=CONTEXT_REFERENCE)

    ctx.environment = lambda row, case: dict(environment(row, case), **{KV_REUSE: 'dflash2-taps'})
    ctx.inspect, ctx.runtime = tap_inspect, tap_runtime


def experiment(*, reuse_tapped=False):
    short = reset_prompt()
    ctx = basis.core.source.device.load_module('mode16_terminal_server', terminal.__file__)
    ctx.KEY, ctx.ROOT, ctx.ORDER = KEY, ROOT, ORDER
    ctx.RUNTIME_FIELDS = (*terminal.RUNTIME_FIELDS, 'validated_dflash2_args', 'dflash2_assets',
                          'python_selected')
    ctx.SCRIPTS = [THIS, overlay.THIS, primary.THIS, speed.THIS, *terminal.SCRIPTS, 'bench/sycl',
                   'data/expert-profile.bin', 'tools/strata_tokenizer.py']
    ctx.requests, ctx.command, ctx.environment = lambda arm: requests(arm, short), command, environment
    ctx.inspect, ctx.runtime = inspect, runtime
    native_exchange = ctx.exchange
    ctx.exchange = lambda io, arm, frozen, vocab: exchange(native_exchange, io, arm, frozen, vocab, short)
    if reuse_tapped:
        configure_tap_kv(ctx)
    return ctx


if __name__ == '__main__':
    action, *options = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *ORDER)
            and options in ([], ['--tap-kv']),
            'use the pinned interpreter and select one physical-context stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment(reuse_tapped=bool(options))
        ctx.prepare() if action == 'prepare' else ctx.run(action)
