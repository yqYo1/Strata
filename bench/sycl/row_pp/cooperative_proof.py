"""Cross-check every eligible attention pass and its normal downstream state."""

import fcntl
from pathlib import Path
import re
import signal
import sys
import os

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cooperative_build as build
import bytes_proof as base
from bytes_proof import LOCK, ROOT, check, live, pp_link, unit

OPTION = "STRATA_ROW_PP_STEPS"
ORDER = (
    (False, 6, 1),
    (True, 6, 1),
    (True, 0, 0),
    (True, 1, 0),
    (True, 2, 0),
    (True, 3, 0),
    (True, 4, 0),
    (True, 5, 0),
    (True, 6, 0),
)
FILES = tuple(
    str(p.resolve().relative_to(ROOT)) for p in (Path(__file__), Path(base.__file__), Path(base.cold.__file__))
)

REVISION = "332bceb079363b29e0476d5932af4850bc92b3dc"
PRODUCTS = {
    "prefill.cpp": [
        542595,
        "419c1248e4a3dbaa8ad519ff23522e1ffb506af09f9a8466d8cfc3c8bf16653d"
    ],
    "prefill.o": [
        1537496,
        "879691b3533754c618b2a4e569f9bd3c89039de131cdc049801df783efc069a8"
    ],
    "qsa_prompt_attn_esimd.dp.cpp": [
        59002,
        "23f7413cf3206fba5636d029dbbe9bb4c68185bc18d56117a3488cdf99446f9b"
    ],
    "qsa_prompt_attn_esimd.dp.o": [
        1246248,
        "b883414d5baeb7c10be2bb2fbcbff21b0a03c5e80bb4affd4c10f2a141e90f88"
    ],
    "strata": [
        171548632,
        "361d6ede30265ac53b34963568eaf6ea56570d04c8fd89a83a64fadc372cb787"
    ]
}


def work():
    return Path(os.environ["STRATA_ROW_STEPS"]).resolve(strict=True)


def guard():
    # Check all of the inherited controller functions separately from
    # the exact worker recipe. The older linear image is no longer needed.
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    path = work()
    build.identity(path, REVISION, PRODUCTS)
    src = (path / pp_link.QSA.name).read_text()
    caller = (path / "prefill.cpp").read_text()
    check(
        all(len(re.findall(rf"launch<2,\s*2,\s*true,\s*{v}>\(\*st,\s*b,\s*nb\);", src)) == 1
            for v in build.VARIANTS)
        and f'choice(option("{OPTION}", \'6\'))' in caller
        and "for (unsigned i = 1; i < choice; ++i)" in caller
        and "output, n, variant(mask)" in caller
        and "pools.v_q = mask == 1 ? view<0>(q, value) : view<2>(q, value);" in caller
        and (pp_link.BASE / pp_link.QSA.name).read_text() == unit.sources()[pp_link.QSA],
        "unverified dispatch",
    )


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
