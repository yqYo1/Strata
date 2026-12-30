"""Compare independent PP scratch addresses and unchanged routing and target state."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bank_build as build
import bytes_proof as base
from bytes_proof import LOCK, ROOT, check, live, unit

OPTION = "STRATA_ROW_PP_BANKS"
# Direct, generic and compressed byte products on the short fixture.
# Long first-use follows with only the production compressed products.
ORDER = (
    (False, 0, 1), (False, 1, 1), (False, 2, 1), (False, 3, 1),
    (True, 0, 0), (True, 1, 0), (True, 3, 0), (True, 2, 0),
)
FILES = tuple(str(Path(p).resolve().relative_to(ROOT)) for p in (__file__, base.__file__, base.cold.__file__))
REVISION = "0e922dbd1f3b1f7465a7636f2d8372bfaa3f87fb"
PRODUCTS = {
    "generate.cpp": [1033057, "d72f21cb978aca8bc66ac889d0d3d865b62dd7ddb2a779947186b32c8b0f6627"],
    "generate.o": [2413416, "d2c25822cd2336c378b8b2941d2239900331a649b6bdf0f6bbccc605ec570b1a"],
    "late_prefill.hpp": [7743, "a2f39d7a73fec27ea0c82d442500ff0bed0146d59984979cb408d6c2bcfb141f"],
    "prefill.cpp": [511286, "affc90141f1920e61eb5c79428e4fb873a633a15e9172fae008334c8498c5b62"],
    "prefill.o": [1428088, "56a775b5f3169293710d6ffbb9f81e041e74b70b9ba2a126b4ca53f227771948"],
    "strata": [168258272, "153beba1f9e159e0b5db99f9293a5372b8c3bffc6abb3ed216a651d09a479aeb"],
    "sweep.cpp": [23128, "0e16a7460cc8610ad1dff0ec9055391f762fceb08b996c04d8ef8594aa133a77"],
    "sweep.o": [957728, "5f6a572d03f79d321ffe8f65c22543026c61bab091d6d4ad5975b4c4bd2489bb"],
}


def work():
    return Path(os.environ["STRATA_ROW_BANKS"]).resolve(strict=True)


def guard():
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    build.identity(work(), REVISION, PRODUCTS)


def product_coverage(data, mask, planes, lengths, observed):
    # Size charged by Sweep::allocate. Borrowed pointers remain in the
    # existing layer-major loan and never belong in this counter.
    check(mask in range(4) and planes in (7, 8), "unexpected product")
    entries = live.numbers(data, rb"^ROWPPBANK (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    totals = list(map(int, re.findall(
        rb"^ROWSWEEP mode=5 layers=40 sent=\d+ reused=\d+ allocated=(\d+) valid=1$", data, re.M
    )))
    check(len(entries) == len(totals) == data.count(b"ROWPPBANK ") == len(lengths), "PP product coverage")
    for entry, n, allocated in zip(entries, lengths, totals, strict=True):
        level, rows, groups, large, largest, bank = entry
        size = 256 * 1939456 + 40 * 2560 * 4 + 1088 * 51264 + n * 2368 + 8192 * 8 + 4
        own = 0 if mask & 2 else 64 << 20
        charged = own + ((64 << 20) + 4 + (256 if own else 0) if planes == 8 else 0)
        check((level, rows) == (mask, n) and bank == own
              and allocated == size + charged, ("PP memory", entry, allocated, size + charged))
        check(groups >= 40 and 0 < large <= groups and largest == 16,
              ("expect groups with all roles", entry))
        shape = groups, large, largest
        check(shape == observed.setdefault(("groups", n), shape), "PP group drift")
        print("banks", mask, planes, n, *shape, bank, allocated, flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP product coverage")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(10800)
        guard()
        live.main(lambda run: base.validate(run, protocol=sys.modules[__name__]))
        guard()
        signal.alarm(0)
        print("PP bank coverage complete", flush=True)
