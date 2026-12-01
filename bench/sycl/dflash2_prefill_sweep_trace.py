"""Verify dispatch and DFlash2 tap coverage for a standalone 262144-token fill."""

import argparse
import json
from pathlib import Path
import re

import dflash2_tap_payloads as taps
from prefill_kv_stage_trace import LAYER_END, LAYER_START, require

CHUNK = 8192
LAYERS = 48
ROW_BYTES = taps.WIDTH * 4 * 2  # Four BF16 hidden-channel rows per token.
FULL = taps.CAPACITY - 1
SLICES = ((0, 98304), (98304, 98304), (196608, 65535))
SWEEP = re.compile(r'strata prefill layer sweep: request_start=(\d+) request_rows=(\d+) '
                   r'start=(\d+) rows=(\d+) original_host_rows=(\d+)')
RESIDUAL = re.compile(r'strata prefill: layer-major candidate, tokens=(\d+) chunk=(\d+) '
                      r'residual_dtype=bf16 residual_element_bytes=2 residual_total=(\d+) '
                      r'residual_gpu_rows=(\d+) residual_gpu=(\d+) residual_host=(\d+) '
                      r'residual_staging=0 layer_cache=\d+; .*')
INGEST = re.compile(r'strata DFlash2: eager, prompt_tail_rows=(\d+) cold_prefix=0 vram_bytes=([1-9]\d*)')
FINAL = (f'strata FULL_CONTEXT consumed_position={taps.CAPACITY} prompt_tokens={taps.CAPACITY} '
         'output_tokens=0 window_width=1 commit_count=1 commit_wait=PASS refill_drain=PASS')
TRACE_RECORDS = {
    'strata prefill layer sweep:': ('sweep', SWEEP),
    'strata prefill: layer-major candidate,': ('residual', RESIDUAL),
    taps.AUDIT_PREFIX: ('tap payload', taps.AUDIT),
    'strata DFlash2: eager,': ('ingestion', INGEST),
}


def trace_records(stderr):
    for line in stderr.splitlines():
        for prefix, (name, pattern) in TRACE_RECORDS.items():
            if line.startswith(prefix):
                match = pattern.fullmatch(line)
                require(match, f'malformed {name} receipt')
                yield name, match.groups()
                break
        else:
            if line.startswith('strata trace: layer-major layer '):
                start, end = LAYER_START.fullmatch(line), LAYER_END.fullmatch(line)
                require(start or end, 'malformed layer extent')
                yield ('start', start.groups()) if start else ('end', end.groups())


def full_context_trace(stdout, stderr, *, split):
    """Return compact observed extents and tap digests, failing on incomplete evidence."""
    outputs = re.findall(r'^output[ \t]*:(.*)$', stdout, re.M)
    require([s for s in stdout.splitlines() if s.startswith('strata FULL_CONTEXT ')] == [FINAL]
            and len(outputs) == 1 and not outputs[0].strip(),
            'missing checked physical final slot or unexpected output')
    records = iter(trace_records(stderr))

    def take(expected):
        name, values = next(records, ('end of trace', ()))
        require(name == expected, f'expected {expected}, found {name}')
        return values

    placements, original_host_rows = [], None
    for start, rows in SLICES if split else ((0, FULL),):
        if split:
            scope, extent, position, count, outer_host_rows = map(int, take('sweep'))
            require((scope, extent, position, count) == (0, FULL, start, rows)
                    and 0 < outer_host_rows <= FULL
                    and original_host_rows in (None, outer_host_rows), 'incorrect absolute sweep extent or admission')
            original_host_rows = outer_host_rows
        count, chunk, total, gpu_rows, gpu_bytes, host_bytes = map(int, take('residual'))
        require((count, chunk, total) == (rows, CHUNK, rows * ROW_BYTES) and 0 <= gpu_rows <= rows
                and gpu_bytes == gpu_rows * ROW_BYTES and gpu_bytes + host_bytes == total,
                'incorrect residual row or byte accounting')
        if not split:
            original_host_rows = rows - gpu_rows
            require(original_host_rows > 0, 'ordinary control did not exercise host spill')
        chunks = (rows + CHUNK - 1) // CHUNK
        for layer in range(LAYERS):
            require(tuple(map(int, take('start'))) == (layer,), 'layer started out of order')
            require(tuple(map(int, take('end'))) == (layer, chunks), 'layer or chunk coverage differs')
        placements.append(dict(start=start, rows=rows, gpu_rows=gpu_rows, host_bytes=host_bytes, chunks=chunks))
    payload = take('tap payload')
    first, rows, width = map(int, payload[:3])
    ingest_rows, vram_bytes = map(int, take('ingestion'))
    require((first, rows, width, ingest_rows) == (taps.CAPACITY - taps.TAIL, taps.TAIL - 1,
                                                taps.WIDTH, taps.TAIL - 1), 'DFlash2 tap tail or ingestion differs')
    require(next(records, None) is None, 'unexpected extra prefill or DFlash2 receipt')
    return dict(batched_rows=FULL, final_slot_consumed=True, original_host_rows=original_host_rows,
                passes=placements, tap=dict(first=first, rows=rows, width=width, vram_bytes=vram_bytes,
                                            layer_digests=dict(zip(taps.LAYERS, payload[3:], strict=True))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stdout', type=Path)
    parser.add_argument('stderr', type=Path)
    parser.add_argument('--split', action='store_true')
    args = parser.parse_args()
    try:
        sizes = [p.stat().st_size for p in (args.stdout, args.stderr)]
        require(min(sizes) > 0 and sum(sizes) <= 64 << 20, 'expected a bounded native capture')
        result = full_context_trace(args.stdout.read_text(), args.stderr.read_text(), split=args.split)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
