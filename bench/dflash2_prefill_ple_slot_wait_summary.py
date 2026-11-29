"""Summarize one traced, fresh PLE full-window request."""
import re

WINDOW = re.compile(r"tokens_per_chunk=(\d+) window_chunks=(\d+)")
PUBLISHER = re.compile(r"chunk=(\d+) begin_ns=(\d+) end_ns=(\d+)")
CONSUMER = re.compile(r"offset=(\d+) begin_ns=(\d+) end_ns=(\d+)")
RELEASE = re.compile(r"next_offset=(\d+) host_slot=([01]) begin_ns=(\d+) end_ns=(\d+)")
QUEUE = re.compile(r"chunk=(\d+) pending=(\d+) buffered=(\d+) free=(\d+) "
                   r"unissued=(\d+) next_read_chunk=(-1|\d+)")


def read_records(frame, label, pattern):
    prefix = f"strata prefill PLE record {label}: "
    fields = []
    for line in frame.splitlines():
        if not line.startswith(prefix):
            continue
        match = pattern.fullmatch(line[len(prefix):])
        if match is None:
            raise ValueError(f"invalid {label} record")
        fields.append(tuple(map(int, match.groups())))
    if len(fields) != frame.count(prefix):
        raise ValueError(f"interleaved {label} records")
    return fields


def check_intervals(rows, *, allow_empty=False):
    previous_end = 0
    for begin, end in rows:
        if allow_empty and begin == end == 0:
            continue
        if begin <= 0 or end < begin or begin < previous_end:
            raise ValueError("unordered, invalid, or overlapping stage intervals")
        previous_end = end


def overlap(left, right):
    return max(0, min(left[1], right[1]) - max(left[0], right[0]))


def summarize(frame, read_tokens):
    # Existing native route checks require fresh input and exactly this window.
    windows = read_records(frame, "window", WINDOW)
    if len(windows) != 1 or read_tokens < 2:
        raise ValueError("expected one completed whole-request record window")
    chunk_tokens, chunk_count = windows[0]
    if chunk_tokens < 1:
        raise ValueError("invalid chunk size")
    offsets = list(range(0, read_tokens - 1, chunk_tokens))
    if len(offsets) != chunk_count:
        raise ValueError("window does not cover the known request")
    publisher = read_records(frame, "publisher", PUBLISHER)
    consumer = read_records(frame, "consumer clock", CONSUMER)
    release = read_records(frame, "slot release", RELEASE)
    queues = read_records(frame, "queue", QUEUE)
    if len(queues) != chunk_count or [r[0] for r in queues] != list(range(chunk_count)):
        raise ValueError("queue snapshots do not cover the ordered window")
    slots = queues[0][1] + queues[0][3]
    previous_unissued = queues[0][4]
    for index, pending, buffered, free, unissued, next_chunk in queues:
        if buffered > pending or pending + free != slots or unissued > previous_unissued:
            raise ValueError("software slot accounting does not reconcile")
        if (unissued == 0 and next_chunk != -1) or (unissued > 0 and not index < next_chunk < chunk_count):
            raise ValueError("the next unissued read does not follow the published chunk")
        previous_unissued = unissued
    if [r[0] for r in publisher] != list(range(chunk_count)):
        raise ValueError("publisher did not report every ordered chunk")
    if [r[0] for r in consumer] != offsets:
        raise ValueError("consumer offsets differ from the full window")
    if [r[:2] for r in release] != [(offset, i & 1) for i, offset in enumerate(offsets[1:], 1)]:
        raise ValueError("host-slot release order changed")

    publishing = [r[1:] for r in publisher]
    consuming = [r[1:] for r in consumer]
    retiring = [r[2:] for r in release]
    check_intervals(publishing, allow_empty=True)
    check_intervals(consuming)
    check_intervals(retiring)
    if publishing[0] != (0, 0):
        raise ValueError("first host slot was not initially available")
    for index, (r, p) in enumerate(zip(retiring, publishing[1:], strict=True), 1):
        if not consuming[index - 1][1] <= r[0] <= r[1] <= consuming[index][0]:
            raise ValueError("caller clocks do not bracket the slot release")
        if p != (0, 0) and not r[1] <= p[1] <= consuming[index][1]:
            raise ValueError("publisher wait ends outside the expected dependency")

    return {
        "read_tokens": read_tokens,
        "chunks": chunk_count,
        "blocked_publisher_chunks": sum(begin > 0 for begin, _ in publishing),
        "publisher_wait_ns": sum(end - begin for begin, end in publishing),
        "caller_exposed_ns": sum(end - begin for begin, end in consuming),
        "upload_retirement_wait_ns": sum(end - begin for begin, end in retiring),
        "publisher_wait_with_unissued_work_ns": sum(
            p[1] - p[0] for p, q in zip(publishing, queues, strict=True) if q[4] > 0
        ),
        "publisher_wait_with_buffered_completions_ns": sum(
            p[1] - p[0] for p, q in zip(publishing, queues, strict=True) if q[2] > 0
        ),
        "matched_lease_retirement_overlap_ns": sum(
            overlap(p, r) for p, r in zip(publishing[1:], retiring, strict=True)
        ),
        "publisher_caller_wait_overlap_ns": sum(
            overlap(p, c) for p in publishing for c in consuming
        ),
        "per_chunk": [
            {"offset": offset, "publisher_wait_ns": p[1] - p[0],
             "caller_exposed_ns": c[1] - c[0], "software_pending": q[1],
             "returned_unscattered": q[2], "free_slots": q[3],
             "unissued_reads": q[4], "next_read_chunk": q[5]}
            for offset, p, c, q in zip(offsets, publishing, consuming, queues, strict=True)
        ],
    }
