"""Cold, cache-enabled G25 QSA PP replay. No change to TG dispatch."""

import fcntl
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qk_build as build
import live_mixed as live
import pp_cold as cold
from run import ROOT, LOCK, check, git
from row_pp.residency import ColdProfile

REVISION = "c387f42dd3eb7cb2cb104ee0274172691dbe73b1"
PRODUCTS = {
    "qsa_prompt_attn_esimd.dp.cpp": [
        56625,
        "8d67bff7abe6e598a7a1ffbba433d48531989df81d2cfb9ff181df793d457b8b",
    ],
    "qsa_prompt_attn_esimd.dp.o": [
        830984,
        "430f002957c95886b3594dcde5724b73636d5bbdcc6a5515ac06aa5cdecd6758",
    ],
    "strata": [169103512, "11ee1407c3a4ff0b53975d90a0cc65f30c788b1dd708a60cb8d11a2582e5be4f"],
}


def arguments(work, tiles, audit):
    args, child = cold.arguments(work, audit)
    check(not any(k.startswith("STRATA_ROW_PP_QK_") for k in child), "inherited QK")
    child["STRATA_ROW_PP_QK_TILES"] = str(tiles)
    if audit and tiles:
        child["STRATA_ROW_PP_QK_AUDIT"] = "1"
    return args, child


def coverage(visits):
    # Count full 32-key ranges per lane before testing gather contiguity.
    # Each chunk runs twice per query (two KV heads), separately at ten
    # layers. Incomplete ranges take the reference path by construction.
    counts = []
    for start, length, offset in ((0, 16384, 0), (16384, 16380, 80)):
        observed = [0] * 4
        possible = [0] * 4
        for chunk in range(8):
            first = start + 2048 * chunk
            n = min(2048, start + length - first)
            widths = range(first + 1, first + n + 1)
            ranges = [2 * sum((min(w, 2051) // 32 + 3 - t) // 4 for w in widths) for t in range(4)]
            for layer in range(10):
                _, rows, *hits = visits[offset + layer * 8 + chunk]
                check(rows == n and len(hits) == 4, "QK rows")
                for t, (hit, total) in enumerate(zip(hits, ranges)):
                    check(
                        0 < hit <= total and (first or hit == total),
                        ("QK count", layer, first, t, hit, total),
                    )
                    observed[t] += hit
                    possible[t] += total
        print("coverage", start, observed, possible, flush=True)
        check(all(5 * h >= p for h, p in zip(observed, possible)), "insufficient full-range reuse")
        counts.extend(observed)
    return tuple(counts), tuple(r[1:] for r in visits)  # Tag is verified separately for each arm.


def verify_route(frame, tiles, audit):
    records = live.numbers(frame, rb"^ROWQTILES (\d+) (\d+) (\d+)$")
    visits = live.numbers(frame, rb"^ROWQVISITS (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    chunks = [2048] * 80 + ([2048] * 7 + [2044]) * 10
    required = [(tiles, n, int(audit and bool(tiles))) for n in chunks]
    check(records == required, "chunks")
    if audit and tiles:
        check(
            [(v, n) for v, n, *_ in visits] == [(tiles, n) for n in chunks]
            and all(all(0 < c <= n * 2 * 16 for c in hits) for _, n, *hits in visits),
            "fast path coverage",
        )
    else:
        check(not visits, "unexpected audit")
    return coverage(visits) if visits else ()


def sample(work, wire, tiles, audit):
    print("start", work, tiles, int(audit), flush=True)
    args, child = arguments(work, tiles, audit)
    profile = ColdProfile(live.PROFILE)
    with live.worker(args, child) as (session, boot):
        build.pp_link.public.boot(boot, profile)
        state, frame, elapsed = cold.cold(session, wire, profile, audit, (16384, 16380))
        count = verify_route(frame, tiles, audit)
        print("trial", tiles, int(audit), count[0] if count else (), elapsed, flush=True)
        return state, count, elapsed


def main():
    work = Path(os.environ["STRATA_ROW_TILES"]).resolve(strict=True)
    check(REVISION and PRODUCTS and work != build.BASE, "unpinned trial")

    def verify():
        for f in (__file__, cold.__file__):
            path = Path(f).resolve()
            check(
                path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
                "controller",
            )
        build.identity(work, REVISION, PRODUCTS)

    verify()
    wire = cold.request()
    stamps = live.packed.inputs()
    stamps.update({p: live.packed.stamp(p) for p in live.assets(check_only=True)})
    live.assets()

    def guard():
        verify()
        check(
            cold.request() == wire and all(live.packed.stamp(p) == t for p, t in stamps.items()),
            "input drift",
        )

    expected = None
    visits = None
    pp = {t: [] for t in (0, 1, 2, 4)}
    orders = ((True, (0, 1, 2, 4)), (False, (0, 1, 2, 4, 4, 2, 1, 0)))
    for audit, series in orders:
        for t in series:
            guard()
            start = int(time.time())
            result, count, elapsed = sample(work, wire, t, audit)
            guard()
            journal = subprocess.check_output(
                ["journalctl", "-k", "--since", f"@{start}", "--quiet", "--no-pager"], text=True, timeout=30
            )
            check(
                len(journal) < 8 << 20
                and not re.search(
                    r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)",
                    journal,
                    re.I,
                ),
                "kernel events",
            )
            if audit:
                if t == 0:
                    expected = result
                if t == 1:
                    visits = count
                check(
                    expected and result == expected and (not t or count == visits and min(count[0]) > 0),
                    "state or coverage",
                )
            else:
                pp[t].append(elapsed)
    print("paired PP us", pp, flush=True)
    for t in (1, 2, 4):
        print("faster", t, [s for s in pp if all(a < b for a, b in zip(pp[t], pp[s]))], flush=True)


if __name__ == "__main__":

    def expired(_signum, _frame):
        raise TimeoutError("bounded QK replay")

    signal.signal(signal.SIGALRM, expired)
    signal.alarm(7100)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
