"""Exercise exact serial PP segments, checkpoint forks and relayout boundaries."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import suffix_trial as trial
from suffix_trial import LOCK, ROOT, live, git, check

PAIRS = ((1024, 1025), (1025, 1024), (2048, 2049), (2049, 2048), (1551, 1293), (1293, 1551))
FORCE = [17, 42, 7, 8]
WIRE = "a10f82c0ffe6c29758928670344b2f23fe59f9291de83e68f851bc5a6d6aca07"


def fixed(pair, index):
    # Non-chat IDs, distinct first ID across cases. Exactly one turn checkpoint.
    left, right = pair
    ids = [50001 + index] + [13 + ((i * 17 + index * 59) % 81031) for i in range(left + right)]
    ids[left] = 248045
    branch = ids[:]
    branch[left + 1] += 1
    return ids, branch


def matches_keys(data, profile, count):
    records = re.findall(rb"^ROWKEYS (\w+)((?: \d+)+)$", data, re.M)
    if len(records) != data.count(b"ROWKEYS ") or len(records) != 2 * count:
        return False
    n = profile.slots(live.BUDGET)
    reference = [l * 256 + e for l, e in profile.ranks[:n]]
    return all(
        tag == (b"return" if i % 2 else b"lend") and list(map(int, keys.split())) == reference
        for i, (tag, keys) in enumerate(records)
    )


def counters(data, pattern):
    # findall returns bytes for one capture and a tuple for several.
    return [tuple(map(int, match.groups())) for match in re.finditer(pattern, data, re.M)]


def validate(data, profile, reads):
    events = re.findall(rb"^ROWCP (\w+) (\d+)$", data, re.M)
    start = reads[0][0]
    length = start if start else reads[0][1]
    check(
        events == [(b"mount" if start else b"keep", str(length).encode())],
        ("automatic turn checkpoint", events, reads),
    )
    print("turn checkpoint", events, flush=True)
    positions = [
        (int(a), int(b), k.decode()) for a, b, k in re.findall(rb"^ROWREAD (\d+) (\d+) (\w+)$", data, re.M)
    ]
    check(positions == reads, ("segment routes", positions, reads))
    layer = [(a, b - a) for a, b, k in reads if k == "layer"]
    check(
        not re.search(rb"^(Q4 swap |ROW(VICTIM|PUBLISHED|ADJACENT) )", data, re.M), "a static slot changed"
    )
    if not layer:
        check(matches_keys(data, profile, 0), "unexpected slot trace")
        check(not re.search(rb"^ROW(OWNERS|KEPT|REFILL|COPY) ", data, re.M), "unexpected slot proof")
        trial.dispatch(data, profile, reads)
        return

    def rows(p):
        return counters(data, p)

    qsa = rows(rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ")
    check(qsa == [(5, n, n * 10, n * 10) for _, n in layer], "one sweep for each admitted interval")
    boundaries = rows(rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$")
    check(matches_keys(data, profile, len(boundaries)) and boundaries, "rank order")
    # A swapped pair in the actual returned map must be rejected.
    changed, edits = re.subn(
        rb"^ROWKEYS return (\d+) (\d+) ", rb"ROWKEYS return \2 \1 ", data, count=1, flags=re.M
    )
    check(edits == 1 and not matches_keys(changed, profile, len(boundaries)), "rank negative control")
    work = rows(rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=\d+ valid=1$")
    bridge = rows(rb"^ROWBRIDGE (\d+) (\d+)$")
    spans = rows(rb"^ROWPPARENA (\d+) (\d+) (\d+)$")
    uploads = rows(rb"^ROWUPLOAD (\d+) (\d+) (\d+)$")
    check(len(layer) == len(work) == len(bridge) == len(spans) == len(uploads), "sweep coverage")
    check(rows(rb"^ROWPLANES (\d+) (\d+)$") == [(7, n * 8 * 40) for _, n in layer], "routed rows")
    current = None
    width = chunk = 0
    calls = 0
    owners = []
    slots = refilled = capacity = 0
    for i, (pos, n) in enumerate(layer):
        target = 1024 if n <= 2048 else 2048
        if not current or n > width or chunk != target:
            check(calls < len(boundaries), "missing relayout")
            current = boundaries[calls]
            calls += 1
            width, chunk = n, target
            refilled += current[1] - current[0]
        config = profile.audit(live.BUDGET, current, [bridge[i]], [spans[i]], [work[i]])
        check(uploads[i] == (2, 40, config["sent"]), "upload identity")
        owners.append((current[0], 0))
        slots += config["loan"]
        capacity += config["capacity"]
    for pattern, expected in (
        (rb"^ROWOWNERS (\d+) (\d+)$", owners),
        (rb"^ROWKEPT (\d+)$", [(x[0],) for x in boundaries]),
        (rb"^ROWREFILL (\d+) (\d+)$", [(x[1] - x[0], x[3]) for x in boundaries]),
        (rb"^ROWCOPY checked=(\d+)$", [(profile.total,)] * len(layer)),
    ):
        observed = rows(pattern)
        check(observed == expected, ("slot or file audit", pattern, observed, expected))
    (report,) = re.findall(trial.PP, data, re.M)
    # The fixture has at most two consecutive layer intervals. Relayout
    # calls refill_one directly, so the outer refill trace and Q4 plan
    # include only the final loan (including a return before verify).
    check(len(reads) <= 2 and 1 <= calls == len(boundaries) <= len(layer), "seam shape")
    first, end, *_ = boundaries[-1]
    outer = end - first
    internal = sum(b[1] - b[0] for b in boundaries[:-1])
    trace = rows(rb"^strata trace: refilled (\d+) slots on (\d+) stage\(s\) in ")
    check(trace == [(outer, 1)] and refilled == outer + internal, ("refill trace", trace, outer))
    print("physical slots", refilled, "relayout", internal, "outer", outer, flush=True)
    # slots/capacity count each use. A retained allocation is refilled once.
    want = (len(layer), layer[-1][0], sum(n for _, n in layer), width, chunk, slots, capacity, outer)
    check(
        report[3] == b"layer"
        and tuple(map(int, report[:3] + report[4:])) == want,
        ("placement", report, want),
    )
    print("seam", reads, "loans", boundaries, "submitted", work, "account", want, flush=True)


def proof(_, ids, overlay, *, work, mode, items, verify_worker=trial.verify, configure=None,
          check_frame=validate):
    verify_worker(work)
    with trial.connect(work, mode, inspect_slots=True, configure=configure) as context:

        def part(a, b):
            return (a, b, "layer" if b - a > (1024 if mode else 2048) else "verify")

        for i, ((a, b), (joint, branch)) in enumerate(zip(PAIRS, items, strict=True)):
            print("pair", mode, i, a, b, flush=True)

            def issue(x, resume):
                slices = [] if resume else [part(0, a)]
                slices.append(part(a, a + b))
                return trial.step(context, x, FORCE, resume, slices, validate=check_frame)

            anchor = issue(joint, 0)
            other = issue(branch, a)
            check(anchor[0] != other[0], "branch must reach the target")
            restored = issue(joint, a)
            trial.repeat([anchor], [restored])
    verify_worker(work)


def main():
    source = Path(__file__).resolve()
    stage = os.environ["STRATA_SEAM_PHASE"]
    check(stage in ("pin", "proof"), "seam phase")
    work = Path(os.environ["STRATA_ROW_SUFFIX"]).resolve(strict=True) if stage == "proof" else None

    def verify():
        trial.verify(work)
        check(
            source.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(source.relative_to(ROOT))),
            "seam controller",
        )

    verify()
    trace = b"ROWKEPT 1355\nROWREFILL 663 1258858496\nROWCOPY checked=19524485120\nROWKEPT 0\n"
    check(
        counters(trace, rb"^ROWKEPT (\d+)$") == [(1355,), (0,)]
        and counters(trace, rb"^ROWREFILL (\d+) (\d+)$") == [(663, 1258858496)]
        and counters(trace, rb"^ROWCOPY checked=(\d+)$") == [(19524485120,)]
        and counters(trace.replace(b"1355", b"1356"), rb"^ROWKEPT (\d+)$") != [(1355,), (0,)],
        "single and paired slot counters",
    )
    items = [fixed(pair, i) for i, pair in enumerate(PAIRS)]
    wire = json.dumps([items, FORCE], separators=(",", ":")).encode()
    actual = hashlib.sha256(wire).hexdigest()
    print("seam prompts", len(wire), actual, flush=True)
    if stage == "pin":
        return
    check(actual == WIRE, "seam prompts")

    def runs(run):
        for mode in (1, 0):
            verify()
            run(live.packed.ORIGINAL, test=proof, work=work, mode=mode, items=items)
            verify()

    live.main(runs)


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("short PP seams")

    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(3900)
        main()
