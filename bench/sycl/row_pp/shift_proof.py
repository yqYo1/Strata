"""Cross-check every eligible attention pass and its normal downstream state."""

import fcntl
from pathlib import Path
import re
import signal
import sys
import os

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shift_build as build
import bytes_proof as base
from bytes_proof import LOCK, ROOT, check, live, pp_link, unit

OPTION = "STRATA_ROW_PP_SHIFT"
ORDER = (
    (False, 5, 1),
    (True, 5, 1),
    (True, 0, 0),
    (True, 1, 0),
    (True, 2, 0),
    (True, 3, 0),
    (True, 4, 0),
    (True, 5, 0),
)
FILES = tuple(
    str(p.resolve().relative_to(ROOT)) for p in (Path(__file__), Path(base.__file__), Path(base.cold.__file__))
)

REVISION = "bf5b23bb3d71e96811262d54a8187c93a4738d53"
PRODUCTS = {
    "generate.cpp": [1033057, "d72f21cb978aca8bc66ac889d0d3d865b62dd7ddb2a779947186b32c8b0f6627"],
    "generate.o": [2413416, "5606ee80f502aa9ac7094fb983e6e8a3c75806f4188dea22ed88a9ef67d41871"],
    "prefill.cpp": [549724, "e9605d8c7ce81cba32ae8419c058a696f28aa5731d6e166cc9f7a09e848b4133"],
    "prefill.o": [1549160, "c88365a62655eb913758487dbddcd6cc2ae8160bb2b0066a466a490dbba52e58"],
    "qsa_prompt_attn_esimd.dp.cpp": [63082, "9b408a9b82d8f9e279e89b9a206084b487e31a6c1b4ef2912d1cc64eeb2ca17d"],
    "qsa_prompt_attn_esimd.dp.o": [1362816, "7e2c41f38ef6f90a4506c9ec646cc9111227abc7dad4e6f83e7a71c01ff1a26a"],
    "strata": [172458872, "14de1fd6fcc0d4ff05238cae7818c691515eee43fc4deed3e189e69e96ae3ebb"],
}


def work():
    return Path(os.environ["STRATA_ROW_SHIFT"]).resolve(strict=True)


def guard():
    # Check all of the inherited controller functions separately from
    # the exact worker recipe. The older linear image is no longer needed.
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    path = work()
    build.identity(path, REVISION, PRODUCTS)
    verify_dispatch(path)


def verify_dispatch(path):
    src = (path / pp_link.QSA.name).read_text()
    caller = (path / "prefill.cpp").read_text()
    check(
        all(len(re.findall(rf"launch<2,\s*2,\s*true,\s*{v}>\(\*st,\s*b,\s*nb\);", src)) == 1
            for v in build.VARIANTS)
        and f'choice(option("{OPTION}", \'5\'))' in caller
        and "for (unsigned i = 1; i < choice; ++i)" in caller
        and "output, n, variant(mask)" in caller
        and "pools.v_q = mask == 1 ? view<0>(q, value) : view<2>(q, value);" in caller
        and (pp_link.BASE / pp_link.QSA.name).read_text() == unit.sources()[pp_link.QSA],
        "unverified dispatch",
    )


def shift_coverage(data, full, lengths):
    check(b"ROWPPHOST " not in data and b"ROWPPKV " not in data, "unexpected PP host observation")
    records = live.numbers(data, rb"^ROWPVSHIFT (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    check(len(records) == data.count(b"ROWPVSHIFT "), "malformed PP tile counts")
    if not full:
        check(not records, "PP coverage leaked")
        return
    slots = {}
    start = 0
    expected = []
    for window in lengths:
        for layer in range(3, 40, 4):
            for c in range(0, window, 2048):
                expected.append((layer, start + c, min(window - c, 2048)))
        start += window
    check(len(records) == len(expected), "partial PP tile counts")
    for key, row in zip(expected, records, strict=True):
        layer, p0, n, aligned, one, two, three, broken, worst, unordered = row
        check(row[:3] == key, ("coverage order", row))
        count = sum(min(2051, p0 + i + 1) // 32 for i in range(n))
        check(sum(row[3:8]) == count and worst <= 64 and unordered <= n and
              worst <= broken <= worst*n, ("PP tile total", row))
        if p0 == 0:
            check(aligned == count and unordered == 0, "dense rows")
        extent = (start, p0, n)
        stats = slots.setdefault(extent, [0] * 8)
        for j, v in enumerate((aligned, one, two, three, broken, unordered, 1)):
            stats[j] += v
        stats[-1] = max(stats[-1], worst)
    for key, row in sorted(slots.items()):
        check(row[6] == 10, "coverage of QSA layers")
        print("PP phase counts", *key, *row, flush=True)
    if start > 4096:
        totals = [sum(x[i] for x in slots.values()) for i in range(6)]
        print("PP full tiles", *totals, "worst", max(x[-1] for x in slots.values()), flush=True)
        check(sum(totals[1:4]) > 0, "no realignment opportunities at this length")


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP step validation")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(10800)
        guard()
        live.main(lambda run: base.validate(run, protocol=sys.modules[__name__]))
        guard()
        signal.alarm(0)
        print("shifted PP proof complete", flush=True)
