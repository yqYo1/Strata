"""Verify the executed compact prefill passes for an explicit split."""

import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_q8_value_context as physical
from prefill_workspace_admission import one, records


require, timing = physical.require, physical.timing
CHUNK = timing.CHUNK
MIN_PASS_ROWS = 11 * CHUNK + 1
MAX_PASS_ROWS = 16 * CHUNK
CONTEXT = 262144
CAPACITY_CUTS = (131072, 114688)
CAPACITY_READ = 233600
BOUNDARY_CUTS = (131072, 98304)
BOUNDARY_READ = 196609


def prefix_bytes(end):
    return ((end + 3) // 4 * 4) * 1032


def check_selection(frame, start, rows, first_rows, *, admitted):
    active = str(int(admitted))
    executed = one(frame, 'strata prefill two-pass: ')
    require(executed == dict(active=active, start=str(start), first=str(first_rows), second=str(rows - first_rows)),
            'the selected two-pass cut differs from the comparison case')
    admission = one(frame, 'strata prefill Q8 V pair: ')
    require(admission['storage'] == 'compact' and admission['admitted'] == active
            and int(admission['prefix_first']) == prefix_bytes(start + first_rows)
            and int(admission['prefix_second']) == prefix_bytes(start + rows)
            and 0 < int(admission['prefix_second']) <= min(int(admission['free']), int(admission['max_alloc'])),
            'the selected compact working prefix differs from the actual request range')


def check_dispatch(frame, extents):
    dispatch = records(frame, 'strata prefill Q8 V dispatch: ')
    expected = [(layer, position, length, (length + CHUNK - 1) // CHUNK)
                for position, length in extents for layer in range(3, 48, 4)]
    require([tuple(int(entry[key]) for key in ('layer', 'start', 'rows', 'chunks'))
             for entry in dispatch] == expected, 'the timed request skipped or reordered a Q8 extent')


def resident_pair(frame, *, start, rows, first_rows):
    """Read one request frame. The expected cut comes from the committed case."""
    tail = rows - first_rows
    require(start >= 0 and start + rows <= CONTEXT and first_rows % CHUNK == 0
            and all(MIN_PASS_ROWS <= length <= MAX_PASS_ROWS for length in (first_rows, tail)),
            'invalid expected aligned split geometry')
    offsets = [(start, first_rows), (start + first_rows, tail)]
    check_selection(frame, start, rows, first_rows, admitted=True)

    _, *pass_frames = re.split(r'(?m)(?=^strata MoE split admission:)', frame)
    passes = []
    for text, (position, length) in zip(pass_frames, offsets, strict=True):
        owner = physical.resident_pass(text, position, length, direct=True)
        kv = timing.legacy.clean_kv(text, position, length)
        bank = one(text, 'strata MoE expert bank complete: ')
        uploads = int(bank['uploads'])
        upload_bytes = int(bank['requested_H2D_bytes'])
        require(uploads > 0 and upload_bytes > 0 and bank['final_drain'] == 'checked' and bank['total_slots'] == '32',
                'the pass did not retire the planned expert bank')
        passes.append(dict(owner, kv=kv, expert_uploads=uploads, expert_requested_H2D_bytes=upload_bytes,
                           remaining_bytes=owner['available_bytes'] - owner['admitted_bytes']))

    check_dispatch(frame, offsets)
    return dict(cut=first_rows, passes=passes, checked_qsa_rows=12 * rows)


def spilled_request(frame, rows, first_rows):
    check_selection(frame, 0, rows, first_rows, admitted=False)
    present = one(frame, 'strata prefill Q8 V owner: ')
    split = one(frame, 'strata MoE split admission: ')
    workspace = one(frame, 'strata MoE long workspace: ')
    residual = one(frame, 'strata prefill: layer-major candidate, ')
    gpu_rows, host_bytes = int(residual['residual_gpu_rows']), int(residual['residual_host'])
    require(present['storage'] == 'compact' and present['start'] == '0'
            and int(present['rows']) == rows and int(present['prefix_bytes']) == prefix_bytes(rows)
            and present['overlay'] == '0'
            and split['active'] == '0' and split['decode_changed'] == '0'
            and int(split['rows']) == int(residual['tokens']) == rows
            and workspace['requested_window'] == '16' and workspace['effective_window'] == '10'
            and workspace['admission'] == 'ordinary_fallback' and workspace['decode_changed'] == '0'
            and int(residual['chunk']) == CHUNK and residual['residual_dtype'] == 'bf16'
            and 0 <= gpu_rows < rows and host_bytes == (rows - gpu_rows) * 20480
            and int(residual['residual_gpu']) == gpu_rows * 20480,
            'the fixed cut did not use the expected compact ordinary spill route')
    check_dispatch(frame, [(0, rows)])
    return dict(cut=first_rows, passes=[dict(start=0, rows=rows, residual_gpu_rows=gpu_rows,
        residual_host_bytes=host_bytes, kv=timing.legacy.clean_kv(frame, 0, rows))], checked_qsa_rows=12 * rows)


def timed_route(frame, *, read, first_rows, resident):
    rows = read - 1
    if resident:
        result = resident_pair(frame, start=0, rows=rows, first_rows=first_rows)
    else:
        result = spilled_request(frame, rows, first_rows)
    request = list(map(int, timing.legacy.capacity.one(frame, timing.clock.footer.HEADER, 'native request footer')))
    copied = list(map(int, timing.legacy.capacity.one(frame, timing.clock.footer.COPY, 'decode expert footer')))
    tap = one(frame, 'strata DFlash2: eager, ')
    require(request[:3] == [read, 0, read] and 1 <= request[3] <= 24 and 0 <= request[4] <= request[5]
            and copied[:6] == [0] * 6
            and 0 < copied[6] <= copied[7] and frame.count('strata prefill heads: target detached ') == 1
            and tap['prompt_tail_rows'] == '2046' and tap['cold_prefix'] == '0'
            and int(tap['vram_bytes']) > 0, 'the counted fresh request or DFlash2 handoff differs')
    return dict(result, native_request=request, decode_cpu=copied[6:], drafter_bytes=int(tap['vram_bytes']))


def capacity_route(frame, first_rows):
    require(first_rows in CAPACITY_CUTS, 'use a planned 233600-token cut')
    return timed_route(frame, read=CAPACITY_READ, first_rows=first_rows, resident=True)


def boundary_route(frame, first_rows):
    require(first_rows in BOUNDARY_CUTS, 'use a planned 196609-token cut')
    return timed_route(frame, read=BOUNDARY_READ, first_rows=first_rows, resident=first_rows == BOUNDARY_CUTS[1])
