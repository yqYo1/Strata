"""Compare PP weight retention under fixed routing, state and first-use generation."""

import fcntl
import os
from pathlib import Path
import statistics
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dense_build as build
import fitted_proof as fitted
from fitted_proof import LOCK, ROOT, check, cold, live, mid, unit

OPTION = "STRATA_ROW_PP_DENSE"
FILES = fitted.FILES + tuple(str(Path(p).resolve().relative_to(ROOT)) for p in (__file__, fitted.__file__))
REVISION = "6fcbb66406cee7a9cc2b1b78d9aeadd8b264433f"
PRODUCTS = {
    "generate.cpp": [
        1035632,
        "725cddfb95d92f220e186fcc1a9d08e820154cc337345627f3aee6dd31ac551a"
    ],
    "generate.o": [
        2427224,
        "ebf57b7506531a108d14ea44533ace85438256041d2c6f53a860561314b7b3dc"
    ],
    "prefill.cpp": [
        557128,
        "2ccc3efd56467b5edd14d7909b312fa3494b90f1787f29a7ed8738446a802ecf"
    ],
    "prefill.o": [
        1563856,
        "d325467837dfa5cf8966374b3479eec48adce5b571aa234ae1143e32a975ccae"
    ],
    "qsa_prompt_attn_esimd.dp.cpp": [
        63082,
        "9b408a9b82d8f9e279e89b9a206084b487e31a6c1b4ef2912d1cc64eeb2ca17d"
    ],
    "qsa_prompt_attn_esimd.dp.o": [
        1362816,
        "05930d5cd6b4e2b72338fb6b75655fdbea69f695abcfc94fd27c5d196c083764"
    ],
    "strata": [
        172477032,
        "2a85cc5c4d4e9b608cefcd7f1fcb13ceb8b2c8c1663ed8cd59954fca9e5ded0e"
    ]
}


def work():
    return Path(os.environ["STRATA_ROW_DENSE"]).resolve(strict=True)


def guard():
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    build.identity(work(), REVISION, PRODUCTS)
    fitted.shift.verify_dispatch(work())


def select(child, mask):
    check(mask in range(8) and OPTION not in child and "STRATA_ROW_PP_BANKS" not in child,
          "PP projection override")
    child[OPTION] = str(mask)


def counts(data, mask, lengths):
    history = live.numbers(data, rb"^ROWPPDENSE (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    check(len(history) == len(lengths) == data.count(b"ROWPPDENSE "), "PP projection visits")
    avoided = [
        (90, 64 * 30),  # GDN input, gate and output
        (40, 52 * 10),  # Q, K, V and output
        (120, 6 * 40),  # shared expert
    ]

    def expected(col, bits):
        return sum(item[col] for i, item in enumerate(avoided) if bits & (1 << i))
    for row, length in zip(history, lengths, strict=True):
        n = (length + 2047) // 2048
        check(row == (mask if n > 1 else 0, length, n, n * expected(0, 7), n * expected(1, 7) << 20,
                      (n-1) * expected(0, mask), (n-1) * expected(1, mask) << 20),
              ("projection dispatch", row))
        print("projection", *row, flush=True)


def tail(_, ids, overlay, *, mask):
    guard()
    check(overlay == live.packed.ORIGINAL and len(ids) == 4101, "tail inputs")
    args, child = cold.arguments(work(), True)
    fitted.configure(args, child, 0, 5, False, expected=work(), limited=True)
    select(child, mask)
    profile = fitted.ColdProfile(live.PROFILE)
    wire = cold.request()
    text = [int(t) for t in wire.split()[-1].split(",")]
    check(len(text) == 32769 and text[mid.MID] != text[-5], "tail source")
    with live.worker(args, child) as (session, startup):
        fitted.pp_link.public.boot(startup, profile)
        outcome, data = mid.turns.generation(session, text[:mid.MID+1] + text[-5:], 0, 1)
        reads = re.findall(rb"^ROWREAD (.*)$", data, re.M)
        check(reads == [b"0 16385 layer", b"16385 16389 verify"], ("tail segmentation", reads))
        check(data.count(b"ROWCOPY checked=19524485120\n") == 2, "tail copies")
        counts(data, mask, (16384, 1))
    guard()
    return outcome


def sessions(run):
    seen = {}

    def budget():
        check(signal.getitimer(signal.ITIMER_REAL)[0] > 1600, "probe budget")

    for mask in (0, 7):
        budget()
        result = run(live.packed.ORIGINAL, test=tail, mask=mask)
        check(result == seen.setdefault("tail", result), "one-chunk fallback")
        print("tail verified", mask, flush=True)

    for action, mask in (
        ("fresh", 0), ("all", 7), ("limited", 7),
        *(("ordinary", n) for n in (0, 1, 3, 2, 6, 7, 5, 4)),
        ("layer_stop", 7), ("drain_stop", 7), ("decode_stop", 7),
    ):
        budget()
        mode = 0 if action == "fresh" else 2
        print("projection check", action, mask, flush=True)
        frame = run(live.packed.ORIGINAL, test=fitted.probe, action=action, mode=mode, kernel=5,
                    projection=sys.modules[__name__], mask=mask)
        for k, value in zip(("target", "branch", "prefix"), frame, strict=True):
            if value is not None:
                check(value == seen.setdefault(k, value), k + " changed")
        print("projection passed", action, mask, flush=True)
    check(set(seen) == {"tail", "target", "branch", "prefix"}, "verification coverage")


def utilization():
    ticks = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    stalls = [int(re.search(r"total=(\d+)", Path("/proc/pressure", k).read_text())[1])
              for k in ("cpu", "io", "memory")]
    return [sum(ticks), sum(ticks) - ticks[3] - ticks[4], *stalls]


def sample(_, ids, overlay, *, mask):
    guard()
    check(overlay == live.packed.ORIGINAL and len(ids) == 4101, "screen inputs")
    args, child = cold.arguments(work(), False)
    fitted.configure(args, child, 2, 5, False, expected=work())
    select(child, mask)
    profile = fitted.ColdProfile(live.PROFILE)
    with live.worker(args, child) as (session, startup):
        fitted.pp_link.public.boot(startup, profile)
        receipts = []
        start = utilization()
        try:
            _, data, elapsed = cold.cold(session, cold.request(), profile, False, (32764,), witness=receipts)
        finally:
            print("host total/busy ticks + CPU/IO/RAM stall us", os.sysconf("SC_CLK_TCK"),
                  [a-b for a, b in zip(utilization(), start, strict=True)], flush=True)
        fitted.coverage(data, 2, 5, False, 32764)
        counts(data, mask, (32764,))
        ((_, phases, _),) = receipts
        pp, refill, gap, tg = [p[0] for p in phases]
        check(elapsed == pp + refill, "phase sum")
        print("PP trial", mask, pp, refill, gap, tg, flush=True)
    guard()
    return elapsed


def screen(run):
    cycle = (0, 1, 3, 2, 6, 7, 5, 4)
    results = []
    for order in (cycle, cycle[::-1]):
        block = {}
        for mask in order:
            check(signal.getitimer(signal.ITIMER_REAL)[0] > 1200, "screen budget")
            block[mask] = run(live.packed.ORIGINAL, test=sample, mask=mask)
        results.append(block)
    for bit in (1, 2, 4):
        delta = [b[v | bit] - b[v] for b in results for v in range(8) if not v & bit]
        print("PP conditional", bit, delta, statistics.median(delta), flush=True)
    for mask in range(1, 8):
        delta = [b[mask] - b[0] for b in results]
        print("PP paired", mask, delta, statistics.mean(delta), flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP projection coverage")

    timed = sys.argv[2:] == ["--screen"]
    if timed:
        sys.argv.pop()
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(18000)
        guard()
        live.main(screen if timed else sessions)
        guard()
        signal.alarm(0)
        print("PP projection complete", "screen" if timed else "coverage", flush=True)
