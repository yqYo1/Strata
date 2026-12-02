"""Qualify live DFlash2 RESTORE after the three-pass long prefill."""

import fcntl
from pathlib import Path
import re
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_prefill_sweep_context as sweep
import dflash2_primary_restore as primary

bank, basis, require, trace = sweep.bank, sweep.basis, sweep.require, sweep.trace
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_sweep_live_restore_v1'
ORDER = (*primary.ORDER, 'near-split')
CASES = ((0, 98304), (98304, 98304), (196608, 57310))
PLAN = dict(order=list(ORDER),
            scope='Repeat the original live A/B/A+suffix inputs on the sweep build. '
                  'Compare the ordinary and split 253919-token prefix with the same copy writer and audit.',
            gates='Check three actual passes, unchanged loan generation, absolute KV positions, tap coverage, '
                  'exact in-arm parked snapshot readback and unrelated short-request state. '
                  'Record cross-arm active-state and tap hash differences for numerical follow-up.',
            stop='Stop on lost or reordered state, a missing receipt, runtime or ownership failure, or new Xe fault.')


def admitted_build():
    native, probe = sweep.admitted_build()
    row = basis.validation.committed(bank.RESULT, (sweep.CONTEXT,))
    require(row['stage'] == 'closed' and row['passed'] and row['complete'] and not row['active']
            and row['ownership_closed'] and row['binary'] == native['binaries']['strata_full_context_diagnostic'],
            'finish physical qualification on this build')
    for name in ('full-copy', 'full-split'):
        arm = row['outcomes'][name]
        require(arm['passed'] and arm['final_slot_consumed'] and not arm['fresh_faults'], 'physical fill failed')
    return native, probe


def case_environment(env, case):
    require(sweep.SELECTOR not in env and sweep.AUDIT not in env, 'unexpected inherited sweep selectors')
    return dict(env, **{sweep.SELECTOR: str(int(case['name'] == 'near-split')), sweep.AUDIT: '1'})


def split_initial(ctx, frame, case, request):
    require((request['reused'], request['read']) == (0, 253919), 'split request extent changed')
    prefix, *segments = re.split(r'(?m)(?=^strata prefill layer sweep:)', frame)
    require(not re.search(r'(?m)^strata prefill: layer-major candidate,', prefix), 'worked before the split')
    passes, outer_rows = [], None
    for (start, rows), segment in zip(CASES, segments, strict=True):
        scope = trace.SWEEP.fullmatch(segment.splitlines()[0])
        require(scope, 'missing sweep header')
        begin, total, pos, count, original_host_rows = map(int, scope.groups())
        require((begin, total, pos, count) == (0, request['read'] - 1, start, rows)
                and 0 < original_host_rows <= total and outer_rows in (None, original_host_rows), 'sweep extent differs')
        outer_rows = original_host_rows
        completed = [(int(v[0]), int(v[1])) for kind, v in trace.trace_records(segment) if kind == 'end']
        chunks = (rows + trace.CHUNK - 1) // trace.CHUNK
        require(completed == [(layer, chunks) for layer in range(trace.LAYERS)], 'incomplete sweep layers')
        passes.append(dict(start=start, rows=rows, store=ctx.require_store(segment, case, {'read': rows + 1}),
                           kv=primary.physical.verify_kv(segment, rows, start=start)))
    return dict(passes=passes, original_host_rows=outer_rows)


def inspect_dflash2_frames(ctx, log, requests, split):
    frames = re.split(r'(?m)^strata serve: STATE_HASH L=.*$', log)
    require(len(frames) == len(requests) + 1 and trace.taps.AUDIT_PREFIX not in frames[-1], 'unexpected final tap')
    for i, (frame, request) in enumerate(zip(frames[:-1], requests, strict=True)):
        split_frame = split and i == 0
        require(frame.count('strata prefill layer sweep:') == (3 if split_frame else 0), 'unexpected sweep dispatch')
        payloads = [m for line in frame.splitlines() if (m := trace.taps.AUDIT.fullmatch(line))]
        require(frame.count(trace.taps.AUDIT_PREFIX) == len(payloads) == 1, 'one complete tap payload required')
        payload, = payloads
        first = max(request['reused'], request['prompt'] - trace.taps.TAIL)
        width = trace.taps.WIDTH
        rows = request['prompt'] - 1 - first
        require(tuple(map(int, payload.groups()[:3])) == (first, rows, width)
                and rows == request['draft_tail']['rows'], 'incorrect absolute tap range')
        request['tap_digests'] = list(payload.groups()[3:])
        if i == 1:
            require('strata loan audit: phase=lend ' not in frame and 'strata loan audit: phase=payload ' not in frame,
                    'unrelated short request changed expert placement')
            continue
        generations = [int(v) for v in re.findall(
            r'^strata prefill cache binding: generation=([1-9]\d*) parent_match=1 execution_distinct=1$', frame, re.M)]
        require(len(generations) == (3 if split_frame else 1) and len(set(generations)) == 1,
                'all passes must use the same active scratch loan with private expert banks')
        for phase in ('lend', 'refill'):
            ctx.capacity.one(frame, f'^strata loan audit: phase={phase} table_entries=24576 table_match=1 '
                             r'free_bytes=\d+ total_bytes=\d+$', f'expert table {phase}')
        lent = int(ctx.capacity.one(frame, r'^strata loan audit: phase=payload rows=1256 bytes=2575206400 '
                                    r'lent=(\d+) same_slots=1 payload_match=1$', 'checked cached experts'))
        require(0 < lent <= 1256, 'missing cache ownership proof')
        request['loan'] = dict(generation=generations[0], passes=len(generations), lent=lent)


def compare(result, control):
    snapshot = ('upto', 'source', 'main_layers', 'main_bytes', 'running_bytes', 'draft_bytes')
    require(all(result['restore_payload'][k] == control['restore_payload'][k] for k in snapshot),
            'near-context restore payload extent changed')
    differences = []
    for i, (a, b) in enumerate(zip(result['requests'], control['requests'], strict=True)):
        require(all(a[k] == b[k] for k in ('prompt', 'read', 'reused', 'publications')) and
                a.get('loan', {}).get('lent') == b.get('loan', {}).get('lent'), 'matched request work differs')
        state = [k for k, value in a['active_state'].items() if value != b['active_state'][k]]
        taps = [layer for layer, left, right in zip(trace.taps.LAYERS, a['tap_digests'], b['tap_digests'], strict=True)
                if left != right]
        output_match = a['output_hash'] == b['output_hash']
        require(i != 1 or (not state and not taps and output_match and a['finish'] == b['finish']), 'prior sweep changed the unrelated short request')
        differences.append(dict(state_domains=state, tap_layers=taps,
                                output_match=output_match, finish_match=a['finish'] == b['finish']))
    return differences


def experiment():
    live = sweep.adapters.cloned_controller(primary, KEY)
    live.THIS, live.PLAN = THIS, PLAN
    live.physical = SimpleNamespace(**vars(primary.physical))
    live.physical.KEY = sweep.CONTEXT
    live.physical.checks = SimpleNamespace(**vars(primary.physical.checks))
    live.physical.checks.build = admitted_build
    ctx = live.experiment(additional_near_cases=('near-split',), case_environment=case_environment,
                          split_initial=split_initial)
    ctx.sources = sweep.adapters.pin_reader(ctx.sources, (*sweep.CONTROLLERS, THIS, primary.THIS))
    baseline = ctx.inspect

    def inspect(log, row, case, requests, pid):
        result = baseline(log, row, case, requests, pid)
        split = case['name'] == 'near-split'
        inspect_dflash2_frames(ctx, log, requests, split)
        if split:
            result['comparison'] = compare(result, row['outcomes']['near-copy'])
        return result

    ctx.inspect = inspect
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'use the pinned interpreter and a planned restore stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment()
        ctx.prepare() if action == 'prepare' else ctx.run(action)
