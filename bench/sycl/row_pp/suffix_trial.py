"""Validate Unbound short layer-major PP separately from timing or adoption."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import suffix_build as build
import suffix_cases as fixture
import teacher
from dual_unit import live, LOCK, ROOT, git, check, digest
from placement import regular

REVISION = "13c8a67447cc74ad342db17d864c86f929abd42b"
PRODUCTS = {
    "generate.cpp": [1035335, "fa3035cab8d3eab64fa530c7a20ce87c9d4d2a27080373afe43c3471ec596501"],
    "generate.o": [2423696, "3397c3d2cd46d9c140f0b9548614da78444eeb52175118370b7c57e205d79ce5"],
    "strata": [167967088, "e95fb4263b46fcfd5e75474252a2364a09066912c5c48f5d0d650ff88fb06e63"],
}
WIRE = "facc7e40678cacd1020a7db8b0f27a34d9697992e270af20bc4ad02064101a4d"
V = 248320
STRIDE = V * 4
WINDOW = (
    rb"^strata qwen4 decode window: position=(\d+) generated=(\d+) width=(\d+) "
    rb"accepted=(\d+) committed=(\d+)$"
)
PP = (
    rb"^Q4 prefill calls=(\d+) begin=(\d+) count=(\d+) route=(\w+) width=(\d+) chunk=(\d+) "
    rb"slots=(\d+) capacity=(\d+) refilled=(\d+)$"
)
BYTE = lambda a: hashlib.sha256(a).hexdigest()


def verify(work):
    check(
        sys.flags.isolated
        and sys.dont_write_bytecode
        and len(sys.argv) == 2
        and git(ROOT, "rev-parse", "HEAD").decode().strip() == sys.argv[1],
        "controller",
    )
    for path in (
        Path(__file__).resolve(),
        HERE / "suffix_score.py",
        HERE / "teacher.py",
        HERE / "suffix_cases.py",
        HERE.parent / "row_service.py",
        HERE / "residency.py",
    ):
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))), path)
    if work is not None:
        build.identity(work, REVISION, PRODUCTS)
    else:
        build.render()


def dispatch(frame, profile, reads, *, chunk=1024, upload=2):
    actual = [
        (int(a), int(b), r.decode()) for a, b, r in re.findall(rb"^ROWREAD (\d+) (\d+) (\w+)$", frame, re.M)
    ]
    check(reads == actual, ("dispatch", reads, actual))
    layer = [(a, b) for a, b, k in reads if k == "layer"]
    (report,) = re.findall(PP, frame, re.M)
    if not layer:
        check(
            report == (b"0", b"0", b"0", b"none", b"0", b"0", b"0", b"0", b"0")
            and not re.search(rb"^(Q4 loan |ROW(SWEEP|UPLOAD|BRIDGE|PLANES|PPARENA) )", frame, re.M),
            ("no loan", report),
        )
        return
    ((a, b),) = layer
    n = b - a

    def find(pattern):
        return live.numbers(frame, pattern)

    (boundary,) = find(rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$")
    traffic = find(rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=\d+ valid=1$")
    check(len(traffic) == 1, "single sweep")
    plan = profile.audit(
        live.BUDGET,
        boundary,
        find(rb"^ROWBRIDGE (\d+) (\d+)$"),
        find(rb"^ROWPPARENA (\d+) (\d+) (\d+)$"),
        traffic,
    )
    expect = (upload, 40, plan["sent"]) if upload else (0, 0, 0)
    check(
        upload in (0, 2) and find(rb"^ROWUPLOAD (\d+) (\d+) (\d+)$") == [expect]
        and find(rb"^ROWPLANES (\d+) (\d+)$") == [(7, n * 8 * 40)],
        "direct transfer and coverage",
    )
    check(
        report[3] == b"layer"
        and tuple(map(int, report[:3] + report[4:]))
        == (1, a, n, n, chunk, plan["loan"], plan["capacity"], plan["loan"]),
        ("short window", report, n),
    )


def aligned(raw, windows, n, count):
    chosen = bytearray()
    used = 0
    for pos, generated, t, accepted, committed in windows:
        check(
            generated == len(chosen) // STRIDE
            and pos == n - 1 + generated
            and 1 <= committed == accepted + 1 <= t <= count - generated,
            ("window", windows),
        )
        chosen.extend(raw[used * STRIDE : (used + committed) * STRIDE])
        used += t
    check(
        0 < used <= 2 * count - 1 and len(raw) == STRIDE * used and len(chosen) == STRIDE * count,
        ("logit coverage", used, len(raw)),
    )
    return bytes(chosen)


def step(context, ids, labels, resume, reads, *, validate=dispatch):
    session, scores, follow, profile = context
    scores.seek(0)
    scores.truncate()
    temp = follow.with_suffix(".new")
    check(not temp.exists() and not follow.exists(), "stale labels")
    count = len(labels)
    check(count in (1, 4) and all(0 <= x < 248045 for x in labels), "label set")
    payload = " ".join(map(str, labels))
    temp.write_text(payload + "\n")
    temp.replace(follow)
    try:
        lines, _ = session.read(b"ROWEND", f"GEN {count} temperature=0 " + ",".join(map(str, ids)))
        frame = session.frame()
        check(
            not follow.exists()
            and re.findall(rb"^ROWLABELS (.*)$", frame, re.M) == [f"{count} {payload}".encode()],
            "forced labels",
        )
    finally:
        follow.unlink(missing_ok=True)
    n = len(ids)
    (done,) = [s.split() for s in lines if s.startswith(b"DONE ")]
    check(
        lines[-1].split() == done
        and done[5] == b"length"
        and int(done[1]) == count
        and int(done[2]) == n == int(done[14]) + resume
        and int(done[8]) == resume
        and [int(s.split()[1]) for s in lines if s.startswith(b"T ")] == labels,
        ("forced output", done, labels),
    )
    for kind in (b"REUSED ", b"RESUME "):
        check([int(s.split()[1]) for s in lines if s.startswith(kind)] == [resume], ("reuse", resume))
    validate(frame, profile, reads)
    windows = live.numbers(frame, WINDOW)
    check(
        (int(done[6]), int(done[7])) == (sum(w[3] for w in windows), sum(w[2] - 1 for w in windows)),
        "draft accounting",
    )
    scores.seek(0)
    values = aligned(scores.read(8 * STRIDE), windows, n, count)
    (state,) = re.findall(rb"^strata serve: STATE_HASH L=(.*)$", frame, re.M)
    (gdn,) = re.findall(rb"^strata serve: STATE_HASH_GDN (.*)$", frame, re.M)
    length, fields = state.split(maxsplit=1)
    pairs = dict(pair.split(b"=", 1) for pair in fields.split())
    check(int(length) == n + count - 1 and len(gdn.split()) == 30, "accepted state")
    committed = b" ".join(pairs[k] for k in (b"gdn", b"ple", b"tail", b"pooled", b"kv", b"ple_prev"))
    live.clocks(frame)
    fixed = BYTE(committed + b" " + gdn)
    print(
        "labels",
        n,
        resume,
        labels,
        windows,
        "state",
        fixed,
        "all",
        BYTE(state + gdn),
        "scores",
        BYTE(values),
        flush=True,
    )
    # Bind each actual committed row (not a rejected draft) to its input
    # prefix, target, absolute position and bytes before returning it.
    identity = []
    for j in range(count):
        prefix = json.dumps(ids + labels[:j], separators=(",", ":")).encode()
        identity.append([BYTE(prefix), n - 1 + j, labels[j], BYTE(values[j * STRIDE : (j + 1) * STRIDE])])
    return values, fixed, windows, identity


@contextmanager
def connect(work, mode, *, inspect_slots=False, trace=None, upload=2):
    args, child = live.options(work, live.packed.ORIGINAL, False, True)
    # Isolate PP numerics from placement history in this forced-label diagnostic.
    args.extend(["--adapt-every", "0"])
    for key in (
        "STRATA_ROW_CHECK_POLICY",
        "STRATA_ROW_CHECK_SLOTS",
        "STRATA_ROW_CHECK_COPY",
        "STRATA_QWEN4_DECODE_ROUTES",
    ):
        if inspect_slots and key in ("STRATA_ROW_CHECK_COPY", "STRATA_ROW_CHECK_SLOTS"):
            check(child[key] == "1", "slot proof options")
        else:
            del child[key]
    check(
        child["STRATA_TRACE"] == child["STRATA_QWEN4_DECODE_WINDOWS"] == "1"
        and child["STRATA_QWEN4_DECODE_BUDGET"] == "3"
        and child["STRATA_ROW_PLANES"] == "7",
        "diagnostic trace settings",
    )
    with (
        tempfile.TemporaryDirectory() as folder,
        os.fdopen(os.memfd_create("short-scores"), "w+b", buffering=0) as scores,
    ):
        follow = Path(folder) / "labels"
        child.update(
            STRATA_ROW_CHECK_LOGITS_FD=str(scores.fileno()),
            STRATA_FOLLOW=str(follow),
            STRATA_ROW_PP_SUFFIX=str(mode),
        )
        if trace == 1:
            check(upload in (0, 2) and mode in (1, 3) and not inspect_slots, "short host route check")
            check(child["STRATA_ROW_PP_BCS"] == "2" and "STRATA_ROW_SLAB" not in child, "initial copies")
            child.update(STRATA_ROW_EDGE="1", STRATA_ROW_PP_BCS=str(upload))
        elif trace is not None:
            check(trace in (2, 3) and mode == 3 and not inspect_slots and upload == 2, "short diagnostics")
            child.update(STRATA_ROW_EDGE="2", STRATA_ROW_SLAB=str(trace))
        profile = live.ColdProfile(live.PROFILE, mixed=False)
        with live.worker(args, child, (scores.fileno(),)) as (session, boot):
            yield session, scores, follow, profile


def prefix(context, mode, c, count):
    ids, base = c["ids"], c["resume"]
    answer = base + c["span"]
    if base:
        step(context, ids[:base], [42], 0, [(0, base - 1, "verify")])
    return step(
        context,
        ids,
        c["labels"][:count],
        base,
        [(base, answer, "layer" if mode else "verify"), (answer, len(ids) - 1, "verify")],
    )


def run(_, unused, overlay, *, work, mode, probes, historical=None, count=4):
    verify(work)
    records = []
    print("arm", mode, len(probes), count, flush=True)
    with connect(work, mode) as context:
        if historical:
            boundary = historical.index(248045, 1)
            check(boundary == 28 and historical.count(248045) == 2, "checkpoint split")
            for idx, n in enumerate(teacher.ANSWER_ROWS[:5]):
                first = [] if idx else [(0, boundary, "verify")]
                records.append(
                    step(
                        context,
                        historical[: n + 1],
                        historical[n + 1 : n + 2],
                        boundary if idx else 0,
                        first + [(boundary, n, "layer" if mode else "verify")],
                    )
                )
        for c in probes:
            print("document", c["path"], flush=True)
            records.append(prefix(context, mode, c, count))
    verify(work)
    return records


def repeat(old, new):
    check(len(old) == len(new), "repeat count")
    for k, ((a, u, x, kx), (b, v, y, ky)) in enumerate(zip(old, new, strict=True)):
        if a != b:
            i = next(i for i, (p, q) in enumerate(zip(a, b, strict=True)) if p != q)
            print("first difference", k, divmod(i // 4, V), x, y, flush=True)
        check(a == b and u == v and x == y and kx == ky, ("non-repeatable", k, u, v, x, y))


def score(wire, records):
    ledger = json.dumps(
        [[m, i, keys] for m in (0, 1) for i, (_, _, _, keys) in enumerate(records[m])],
        separators=(",", ":"),
    ).encode()
    packet = (
        wire + b"\n" + ledger + b"\n" + b"".join(scores for m in (0, 1) for scores, _, _, _ in records[m])
    )
    check(len(packet) == len(wire) + len(ledger) + 2 + 2 * 120 * STRIDE, "teacher packet")
    python = Path.home() / ".local/share/strata-sycl/quality-venv/bin/python"
    check(digest(python) == "6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410", "python")
    env = dict(
        HOME=str(Path.home()),
        PATH="/usr/bin:/bin",
        LANG="C.UTF-8",
        HF_HUB_OFFLINE="1",
        OPENBLAS_NUM_THREADS="1",
        NUMBA_NUM_THREADS="6",
        OMP_NUM_THREADS="6",
        ROW_PACKET_SHA=BYTE(packet),
        ROW_INPUT_SHA=WIRE,
    )
    print("score payload", env["ROW_PACKET_SHA"], flush=True)
    subprocess.run(
        [python, "-IB", HERE / "suffix_score.py", sys.argv[1]],
        env=env,
        input=packet,
        check=True,
        timeout=14400,
    )


def main():
    phase = os.environ["STRATA_SUFFIX_PHASE"]
    check(phase in ("pin", "pilot", "labels"), "phase")
    work = Path(os.environ["STRATA_ROW_SUFFIX"]).resolve(strict=True) if phase != "pin" else None
    verify(work)
    git(ROOT, "merge-base", "--is-ancestor", fixture.SOURCE, sys.argv[1])
    git(ROOT, "merge-base", "--is-ancestor", teacher.ANSWER_SOURCE, sys.argv[1])
    # Pin uses just the tokenizer. The full live.main guard checks
    # both expert files, Engram, the draft and all pack assets once
    # before the first worker and checks for drift at each boundary.
    from observe import PACK

    ready = live.assets(check_only=True)[0]
    check(ready == PACK / "ready.json", "pack index")
    expected = json.loads(ready.read_bytes())["sha256"]
    for filename in ("tokenizer.json", "vocab.json", "merges.txt", "token_type.json"):
        rel = "pack/tokenizer/" + filename
        check(digest(PACK / rel) == expected[rel], rel)
    _, tok = regular(True)
    wire = fixture.cases(tok, lambda spec: git(ROOT, "show", spec), check)
    old = teacher.answer_wire(tok, lambda spec: git(ROOT, "show", spec), check)
    check(BYTE(old) == teacher.ANSWER_SHA, "legacy case")
    print("corpus", len(wire), BYTE(wire), flush=True)
    verify(work)
    if phase == "pin":
        return
    check(BYTE(wire) == WIRE, "corpus identity")
    docs = json.loads(wire)

    def sessions(exercise):
        def collect(mode, cases, **kwargs):
            return exercise(live.packed.ORIGINAL, test=run, work=work, mode=mode, probes=cases, **kwargs)

        if phase == "pilot":
            case = json.loads(old)["ja"]
            anchor = collect(1, [], historical=case)
            for _ in range(3):
                repeat(anchor, collect(1, [], historical=case))
            shapes = [docs[i] for i in (0, 11, 22, 3, 15, 9)]
            for arm in (1, 0):
                base = collect(arm, shapes, count=1)
                forced = collect(arm, shapes)
                for i, (one, four) in enumerate(zip(base, forced, strict=True)):
                    check(one[0] == four[0][:STRIDE], ("first row", arm, i))
            print("forced diagnostic passed", flush=True)
            return
        records = {}
        for arm in (1, 0, 0, 1):
            data = collect(arm, docs)
            if arm in records:
                repeat(records[arm], data)
            else:
                records[arm] = data
        verify(work)
        score(wire, records)

    live.main(sessions)
    verify(work)


if __name__ == "__main__":

    def timeout(*_):
        raise TimeoutError("short PP trial")

    signal.signal(signal.SIGALRM, timeout)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.alarm(20000)
        main()
        signal.alarm(0)
