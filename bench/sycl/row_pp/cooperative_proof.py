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

REVISION = "6bc8a0770f0e899b1e7bb458514ad288cb06513f"
PRODUCTS = {
    "prefill.cpp": [
        542791,
        "7e867c7451fa807ddc9bc96b7a9d0a74a83915c425a2d96031ee6b8a7dd2dab1"
    ],
    "prefill.o": [
        1537496,
        "6bb2dea667e8e06aaafbf4e9fd8bf6030fa005fafb68835e3aa0de16da51c591"
    ],
    "qsa_prompt_attn_esimd.dp.cpp": [
        59002,
        "23f7413cf3206fba5636d029dbbe9bb4c68185bc18d56117a3488cdf99446f9b"
    ],
    "qsa_prompt_attn_esimd.dp.o": [
        1246248,
        "40104195f570e143bd073cf4e3ad5fa0d13edc6313e32d883bfd405cae886cb7"
    ],
    "strata": [
        171548632,
        "df86472c1a94d9bc461de451176c3c18ba4d32d890788d566d8f9db1bab23615"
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
        and caller.count("Prefix::pitch &&") == 2
        and "static_assert(pitch == 268435712);" in caller
        and "Prefix::pitch && cap == 2051 &&" in caller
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
