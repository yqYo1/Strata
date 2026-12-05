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


def prefix_bytes(end):
    return ((end + 3) // 4 * 4) * 1032


def resident_pair(frame, *, start, rows, first_rows):
    """Read one request frame. The expected cut comes from the committed case."""
    tail = rows - first_rows
    require(start >= 0 and start + rows <= CONTEXT and first_rows % CHUNK == 0
            and all(MIN_PASS_ROWS <= length <= MAX_PASS_ROWS for length in (first_rows, tail)),
            'invalid expected aligned split geometry')
    offsets = [(start, first_rows), (start + first_rows, tail)]
    executed = one(frame, 'strata prefill two-pass: ')
    require(executed == dict(active='1', start=str(start), first=str(first_rows), second=str(tail)),
            'the selected two-pass cut differs from the comparison case')
    admission = one(frame, 'strata prefill Q8 V pair: ')
    require(admission['storage'] == 'compact' and admission['admitted'] == '1'
            and int(admission['prefix_first']) == prefix_bytes(start + first_rows)
            and int(admission['prefix_second']) == prefix_bytes(start + rows)
            and 0 < int(admission['prefix_second']) <= min(int(admission['free']), int(admission['max_alloc'])),
            'the selected compact working prefix differs from the actual request range')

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

    dispatch = records(frame, 'strata prefill Q8 V dispatch: ')
    expected = [(layer, position, length, (length + CHUNK - 1) // CHUNK)
                for position, length in offsets for layer in range(3, 48, 4)]
    require([tuple(int(entry[key]) for key in ('layer', 'start', 'rows', 'chunks'))
             for entry in dispatch] == expected, 'the timed request skipped or reordered a Q8 extent')
    return dict(cut=first_rows, passes=passes, checked_qsa_rows=12 * rows)


def capacity_route(frame, first_rows):
    require(first_rows in CAPACITY_CUTS, 'use a planned 233600-token cut')
    result = resident_pair(frame, start=0, rows=CAPACITY_READ - 1, first_rows=first_rows)
    request = list(map(int, timing.legacy.capacity.one(frame, timing.clock.footer.HEADER, 'native request footer')))
    copied = list(map(int, timing.legacy.capacity.one(frame, timing.clock.footer.COPY, 'decode expert footer')))
    tap = one(frame, 'strata DFlash2: eager, ')
    require(request[:3] == [CAPACITY_READ, 0, CAPACITY_READ] and copied[:6] == [0] * 6
            and 0 < copied[6] <= copied[7] and frame.count('strata prefill heads: target detached ') == 1
            and tap['prompt_tail_rows'] == '2046' and tap['cold_prefix'] == '0'
            and int(tap['vram_bytes']) > 0, 'the counted fresh request or DFlash2 handoff differs')
    return dict(result, native_request=request, decode_cpu=copied[6:], drafter_bytes=int(tap['vram_bytes']))
