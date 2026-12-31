"""Numerical and exchange checks of the real PP mixer and late-selected serial TG."""

import fcntl
import os
from pathlib import Path
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import upmix_build as build
import victim_proof as base
from victim_proof import LOCK, ROOT, check, git, public

FILES = base.FILES + (str(Path(__file__).resolve().relative_to(ROOT)),)
REVISION = "3cd77b7e189b6314357df03893c4a8921c1f442f"
PRODUCTS = {
    "dflash2.dp.cpp": [
        72399,
        "0e267e7a198ee87707cf2014240b60a92aedaa4270697ee505f9129e4ab935bb"
    ],
    "dflash2.dp.o": [
        1218616,
        "841c5b9bf03bd577b4164fdc0cdd192118b876af03722e8f8b70d74c4a203b65"
    ],
    "expert_source.cpp": [
        194528,
        "988fb91ad61853ba61b915e5a92bde38cbbb528a1f4f9d6879948978638a1bbc"
    ],
    "expert_source.o": [
        480688,
        "36c62fc99f2b88d5672a38bfdc0dbfcadc0fe532174db225618ccb785854b3cd"
    ],
    "generate.cpp": [
        1037858,
        "048d81072018be8c4e2dab9682299fcf34b9b0e16fa09c323e0500f6acf0877d"
    ],
    "generate.o": [
        2449824,
        "59b3f4451f1e3dc42c474143f94aa8a93df32e50531e0324514699f876d52974"
    ],
    "prefill.cpp": [
        553473,
        "b9ce3f9faeab678ba45d500324e7645c1f902b69fb1e058306a88cec844ae6ef"
    ],
    "prefill.o": [
        1620776,
        "8c064140f25150a8acf263c9bfb51b0fc06421025fc472bfce6c5a2a6b50f53c"
    ],
    "qsa_prompt_attn_esimd.dp.cpp": [
        63082,
        "9b408a9b82d8f9e279e89b9a206084b487e31a6c1b4ef2912d1cc64eeb2ca17d"
    ],
    "qsa_prompt_attn_esimd.dp.o": [
        1362816,
        "9e67128a8852b4244058994dea1ef6a766ad29fa8f8f456904ffcf0c913e15fc"
    ],
    "strata": [
        172680320,
        "33b3be09330acec0f3dfc93b9810d6e135d2a07654d9cbf6329853e2c491942e"
    ]
}
CHECKS = tuple((t, mode) for mode in (0, 1, 2, 3, 4, 7) for t in ("summary", "ja"))
HISTORY = {
    "summary": "c158e3def73777d62dcd9442f5b9648bbddd85914a59fa49df25c2ada08eae86",
    "ja": "4cad48ccbb874ccf30f05e5f1d97a624d7931c4ab4891180599a30f7aac3b4b8",
}


def work():
    return Path(os.environ["STRATA_ROW_MIX_WORKER"]).resolve(strict=True)


def guard():
    for path in FILES:
        check((ROOT / path).read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + path), path)
    build.identity(work(), REVISION, PRODUCTS)
    base.fitted.shift.verify_dispatch(work())


def counts(data, mode, audit, sweeps):
    rows = public.live.numbers(data, rb"^ROWMIX" + rb" (\d+)"*7 + rb"$")
    check(len(rows) == len(sweeps) == data.count(b"ROWMIX ") and b"ROWMIXDIFF" not in data,
          ("PP mixer observations", rows[:4]))
    for r, (pos, n) in zip(rows, sweeps, strict=True):
        complete = 80*(n//2048)
        check(n > 0 and r == (mode, int(audit), pos, n, complete, 80*int(n%2048 != 0),
                               complete if audit else 0), ("PP mixer usage", r, pos, n))
    print("PP mixer", mode, int(audit), len(rows), sum(r[4] for r in rows),
          sum(r[5] for r in rows), sum(r[6] for r in rows), flush=True)


class Stage(base.Stage):
    protocol = sys.modules[__name__]

    def __init__(self, code, task, proof, reference):
        check(code in (0, 1, 2, 3, 4, 7), "PP mix configuration")
        super().__init__(code & 4, task, proof, reference)
        self.mix, self.compare = code & 3, bool(proof and code & 3)

    def configure(self, args, child):
        super().configure(args, child)
        check(self.mask == 0 and not any(k.startswith(("STRATA_ROW_PP_MIX", "STRATA_ROW_TRACE_CHUNKS",
            "STRATA_GR_UNFUSED", "STRATA_PREFILL_BF16X2")) for k in child), "unexpected PP override")
        child.update(STRATA_ROW_PP_MIX=str(self.mix), STRATA_ROW_PP_MIX_CHECK=str(int(self.compare)))

    def failed_request(self, key):
        if self.log.is_file() and self.log.stat().st_size <= 32 << 20:
            data = self.log.read_bytes().replace(key.encode(), b"<key>")
            for line in data.splitlines():
                if (line.startswith((b"ROWMIX", b"ROWVICTIMS", b"ERR ", b"FATAL ")) or
                    b"PP channel" in line or b"exception" in line.lower()):
                    print("PP mixer failure", line[:300], flush=True)
        super().failed_request(key)

    def evidence(self, data):
        counts(data, self.mix, self.compare, [(0, 32765)])
        super().evidence(data)
        if self.proof:
            check(self.reference[self.task] == HISTORY[self.task], "previous publication history")


def run(cases, proof, extra=None):
    class Checked(Stage):
        def verify(self):
            if extra:
                extra()
            super().verify()

    guard()
    public.live.main(lambda series: base.series(series, cases, proof, policy=Checked))
    guard()


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP mix numerical checks")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(12500)
        run(CHECKS, True)
        signal.alarm(0)
        print("PP mix checks complete", flush=True)
