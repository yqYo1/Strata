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
import score_build as build
import live_mixed as live
import pp_cold as cold
from run import ROOT, LOCK, check, git
from row_pp.residency import ColdProfile

REVISION = "0217131f78af242d388099a7e3defd2fbcd9bc51"
PRODUCTS = {
    "qsa_prompt_attn_esimd.dp.cpp": [51862, "a7e68a66ebae6b41bfa399178515e23eaeb9fc41e2bb0afa09e5323e40b77f8d"],
    "qsa_prompt_attn_esimd.dp.o": [959608, "5ea8b581f38df7616f6be23a2d0c0a5aea8739ecc56a0d4f074b26be7fa91d2b"],
    "strata": [170303952, "fa694dda2e65128242942f5fd856341cf1eba377f1f7971466ac1bce06351bac"],
}


def arguments(work, layout, audit):
    args, child = cold.arguments(work, audit)
    check(not any(k.startswith("STRATA_ROW_PP_SCORE_") for k in child), "inherited SCORE")
    child["STRATA_ROW_PP_SCORE_LAYOUT"] = str(layout)
    if audit and layout:
        child["STRATA_ROW_PP_SCORE_AUDIT"] = "1"
    return args, child


def verify_route(frame, layout, audit):
    records = live.numbers(frame, rb"^ROWSCORELAYOUT (\d+) (\d+) (\d+)$")
    chunks = [2048] * 80 + ([2048] * 7 + [2044]) * 10
    required = [(layout, n, int(audit and bool(layout))) for n in chunks]
    check(
        records == required and frame.count(b"ROWSCORELAYOUT ") == 160 and b"ROWSCOREFAIL" not in frame,
        "SCORE paired LV2 checks",
    )
    return sum(n for _, n, _ in records) * 16 * 256


def sample(work, wire, layout, audit):
    print("start", work, layout, int(audit), flush=True)
    args, child = arguments(work, layout, audit)
    profile = ColdProfile(live.PROFILE)
    with live.worker(args, child) as (session, boot):
        build.pp_link.public.boot(boot, profile)
        state, frame, elapsed = cold.cold(session, wire, profile, audit, (16384, 16380))
        count = verify_route(frame, layout, audit)
        print("trial", layout, int(audit), count, elapsed, flush=True)
        return state, count, elapsed


def main():
    work = Path(os.environ["STRATA_ROW_SCORE"]).resolve(strict=True)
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
    pp = {t: [] for t in range(8)}
    orders = ((True, range(8)), (False, (*range(8), *reversed(range(8)))))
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
                check(
                    expected and result == expected and count == 32764 * 10 * 16 * 256, "state or coverage"
                )
            else:
                check(expected is not None, "prior audit")
                pp[t].append(elapsed)
    print("paired PP us", pp, flush=True)
    for t in range(1, 8):
        print("faster", t, [s for s in pp if all(a < b for a, b in zip(pp[t], pp[s]))], flush=True)


if __name__ == "__main__":

    def expired(_signum, _frame):
        raise TimeoutError("bounded SCORE replay")

    signal.signal(signal.SIGALRM, expired)
    signal.alarm(10200)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
