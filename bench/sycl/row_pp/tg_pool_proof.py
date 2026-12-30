"""Check TG dispatch and every CPU output against a fresh whole-expert run."""

from collections import Counter
import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tg_pool_build as build
import fitted_proof as fitted
from fitted_proof import LOCK, ROOT, check, cold, live, unit

OPTION = "STRATA_ROW_TG_POOL"
FILES = fitted.FILES + (str(Path(__file__).resolve().relative_to(ROOT)),)
REVISION = "2dc0782e4181f14bc9442895b37182c87efb1f52"
PRODUCTS = {
    "engine_host.cpp": [
        15004,
        "b431d4e7a9a007bde287248861838ecd835636c0ccfe59941ed8c356341b2619"
    ],
    "engine_host.o": [
        131864,
        "ba75bb6dd3a81b2d258102cb5abd0e8d92470c6d86e2d7be20fed5ae76850a36"
    ],
    "generate.cpp": [
        1036335,
        "29d3ff07db9b9232b749c16b41acb39c60653006182d1d67f36391d3286b4cef"
    ],
    "generate.o": [
        2434472,
        "4c9343f13fb9d84aa33fa22bfac6e3a39869b863d35d8408cef297093b62e607"
    ],
    "prefill.cpp": [
        551241,
        "858ee332d4e014fc5fda3d1f6cb6528ba8d3239b6f1b251663d950988ffa146d"
    ],
    "prefill.o": [
        1555328,
        "ed2a53ca8d5e3b865bdf3fbd9a178956c71c90181b28c27fb6abdaa552bfca18"
    ],
    "qsa_prompt_attn_esimd.dp.cpp": [
        63082,
        "9b408a9b82d8f9e279e89b9a206084b487e31a6c1b4ef2912d1cc64eeb2ca17d"
    ],
    "qsa_prompt_attn_esimd.dp.o": [
        1362800,
        "1bf0b6216d051d441f1c11008d4a81d2d12dcb27232429e68b66ad89137d7ed6"
    ],
    "strata": [
        172477344,
        "356e6d779183d3e88d71adafabb96dfeee4646b8db58153f8eed1091b71522bc"
    ]
}


def work():
    return Path(os.environ["STRATA_ROW_WAVE"]).resolve(strict=True)


def guard():
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    build.identity(work(), REVISION, PRODUCTS)
    fitted.shift.verify_dispatch(work())


def configure(args, child, mask, audit):
    check(mask in (0, 1, 2, 3) and not set(child).intersection((
        OPTION, "STRATA_ROW_POOL_CHECK", "STRATA_ROW_TG_TAIL", "STRATA_ROW_EMPTY",
        "STRATA_ROW_SHORT", "STRATA_ROW_ROUTE_FILE", "STRATA_VERIFY_EAGER",
    )), "TG policy override")
    fitted.configure(args, child, 2, 5, False, expected=work())
    child[OPTION] = str(mask)
    if audit:
        child["STRATA_ROW_POOL_CHECK"] = "1"


def totals(frame, mask, audit):
    rows = live.numbers(frame, rb"^ROWTGPOOL" + rb" (\d+)" * 11 + rb"$")
    check(len(rows) == frame.count(b"ROWTGPOOL ") and rows, "TG policy summary")
    for row in rows:
        m, observed, windows, calls, jobs, entries, pairs, extra, a, b, c = row
        check((m, observed) == (mask, int(audit)) and 0 < calls <= 40 * windows
              and calls <= jobs <= entries <= 64 * calls and jobs + extra <= entries
              and 0 <= pairs <= extra and pairs <= calls and a+b+c <= calls
              and bool(pairs) == bool(extra) == bool(mask & 1)
              and bool(a+b+c) == bool(mask & 2), ("TG activity", row))
    check(audit or (b"ROWPOOL " not in frame and b"ROWTGSHAPE " not in frame), "replay active")
    print("TG batches", *rows, flush=True)
    return rows


def audit_routes(frame, mask, routes):
    replays, shapes = [], []
    calls = jobs = entries = pairs = extra = 0
    tail = Counter()
    hist = Counter()
    for i, (layer, width, items) in enumerate(routes):
        freq = Counter(x for x in (int(v, 16) for v in items.split()) if x < 256)
        n, rows = len(freq), sum(freq.values())
        if not n:
            continue
        # The initial four-row PP verifier has the same replay check but
        # must generate no TG observer rows and must keep whole jobs.
        tasks = n
        if i >= 40:
            if mask & 1 and n > 3:
                tasks = sum((v+1)//2 for v in freq.values())
            last = tasks % 6
            if not mask & 2 or tasks <= 6 or last > 3:
                last = 0
            shapes.append((int(layer), n, rows, tasks, last, int(tasks > n or last > 0)))
            hist[min(n, 13)] += 1
            calls += 1
            jobs += n
            entries += rows
            pairs += int(tasks > n)
            extra += tasks - n
            tail[last] += 1
        replays.append((n, tasks, rows))
    check(len(routes) == 51*40 and int(routes[0][1]) == 4, "PP and TG extent")
    check(live.numbers(frame, rb"^ROWPOOL (\d+) (\d+) (\d+)$") == replays
          and len(replays) == frame.count(b"ROWPOOL "), "independent CPU outputs")
    check(live.numbers(frame, rb"^ROWTGSHAPE" + rb" (\d+)" * 6 + rb"$") == shapes
          and len(shapes) == frame.count(b"ROWTGSHAPE "), "TG layer dispatch")
    expected = (mask, 1, 50, calls, jobs, entries, pairs, extra, tail[1], tail[2], tail[3])
    check(totals(frame, mask, True) == [expected], "TG totals")
    print("TG jobs 1..12,13+", *(hist[k] for k in range(1,14)), "replayed rows",
          sum(r[2] for r in replays), flush=True)


def sample(_, ids, overlay, *, mask):
    guard()
    check(overlay == live.packed.ORIGINAL and len(ids) == 4101, "audit fixtures")
    args, child = cold.arguments(work(), True)
    configure(args, child, mask, True)
    profile = fitted.ColdProfile(live.PROFILE)
    with os.fdopen(os.memfd_create("tg-prefix"), "w+b") as dump:
        child["STRATA_ROW_PP_MID_FD"] = str(dump.fileno())
        with live.worker(args, child, (dump.fileno(),)) as (session, startup):
            fitted.pp_link.public.boot(startup, profile)
            state, data, _ = cold.cold(session, cold.request(), profile, True, (32764,))
            fitted.coverage(data, 2, 5, False, 32764)
            audit_routes(data, mask, state[2][1])
        check(dump.tell() == 66179112, "checkpoint extent")
        dump.seek(0)
        check(hashlib.sha256(dump.read()).hexdigest() ==
              "9bc2feaed2963aa3be6a3676642f7f34856ed85ed411ef487a7cbaf63f7c5555", "midpoint")
    guard()
    return state


def sessions(run):
    control = None
    for mask in (0, 1, 2, 3):
        check(signal.getitimer(signal.ITIMER_REAL)[0] > 1200, "TG audit budget")
        print("audit", mask, flush=True)
        result = run(live.packed.ORIGINAL, test=sample, mask=mask)
        if not mask:
            control = result
        check(result and result == control, "TG audit handoff")


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("TG pool audit")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(9200)
        guard()
        live.main(sessions)
        guard()
        signal.alarm(0)
        print("TG pool audit complete", flush=True)
