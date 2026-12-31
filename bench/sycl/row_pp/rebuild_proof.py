"""Compare warm Qwen4 PP history with the original live ring and complete HTTP turns."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rebuild_build as build
import upmix_rebuild as diag
from upmix_rebuild import LOCK, ROOT, check, git, proof

FILES = proof.FILES + (str(Path(__file__).resolve().relative_to(ROOT)),
                       str(diag.SOURCE.relative_to(ROOT)))
REVISION = "596d01d51d57ea93a9b7896096cad0883fb72faa"
PRODUCTS = {
    "dflash2.cpp": [
        62615,
        "83c6e5bd9eb431c53d6066fbbf1c001b4fdfbb1e7b67bc9d721a7e1cdda58f8f"
    ],
    "dflash2.dp.cpp": [
        72399,
        "0e267e7a198ee87707cf2014240b60a92aedaa4270697ee505f9129e4ab935bb"
    ],
    "dflash2.dp.o": [
        1218624,
        "1cb3e437c8b97e42aef88cdb6d9239d91e0c48f243de0106385fdf66753253f9"
    ],
    "dflash2.o": [
        311552,
        "92857ee2b36f3ab9a256d0a12fa05287b8acbda391c0e6d5efc6fe91463b9482"
    ],
    "expert_source.cpp": [
        194528,
        "988fb91ad61853ba61b915e5a92bde38cbbb528a1f4f9d6879948978638a1bbc"
    ],
    "expert_source.o": [
        480696,
        "83006b36be2bc8850b63da6a5e3dad2abdd9cecec1cbc9ad58ec59b98cec7f38"
    ],
    "generate.cpp": [
        1037858,
        "048d81072018be8c4e2dab9682299fcf34b9b0e16fa09c323e0500f6acf0877d"
    ],
    "generate.o": [
        2449832,
        "ec9151177250f699fb46c94ba428adad48866667f1ccd76f34df461322f588b0"
    ],
    "prefill.cpp": [
        553473,
        "b9ce3f9faeab678ba45d500324e7645c1f902b69fb1e058306a88cec844ae6ef"
    ],
    "prefill.o": [
        1620776,
        "3e13241adbfb0b0013f6f37b8a326ba74b6e31e6fb9847a050c03115da695c2b"
    ],
    "qsa_prompt_attn_esimd.dp.cpp": [
        63082,
        "9b408a9b82d8f9e279e89b9a206084b487e31a6c1b4ef2912d1cc64eeb2ca17d"
    ],
    "qsa_prompt_attn_esimd.dp.o": [
        1362824,
        "76a604266fa735d891cb8f0eed45a8331cb9c68137a07ea3635ed2249bd4961f"
    ],
    "strata": [
        172702120,
        "5fe443110f53292a54463c6da94d23240764e306e5d0c027c32b3504dcc3db07"
    ]
}
OPTION = "STRATA_ROW_PP_HISTORY"


def work():
    return Path(os.environ["STRATA_ROW_REBUILD_WORKER"]).resolve(strict=True)


def guard(full=False):
    for path in FILES:
        check((ROOT / path).read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + path), path)
    build.identity(work(), REVISION, PRODUCTS, render_all=full)
    proof.base.fitted.shift.verify_dispatch(work())


def calls(mode, n):
    panels = (n + 127) // 128
    return panels, 5 * panels, 5 * (panels if mode >= 3 else (n + 7) // 8)


def check_replay(data, mode, audit):
    rows = proof.public.live.numbers(data, rb"^ROWRESTORE" + rb" (\d+)" * 6 + rb"$")
    print("replay", mode, rows, flush=True)
    check(data.count(b"ROWRESTORE ") == 1 and b"ROWRESTOREDIFF" not in data
          and b"PP history error" not in data and b"the ring starts over" not in data,
          "unexpected replay status")
    check(rows == [(mode, 2043, *(calls(mode, 2043) if mode else (0, 0, 0)), int(audit))],
          "live history panel dispatch")
    checked = proof.public.live.numbers(data, rb"^ROWRESTOREOK" + rb" (\d+)" * 7 + rb"$")
    expected = [(m, n, *calls(m, n), 5 * 2 * 2064 * 256, 2064)
                for m in range(1, 5) for n in (9, 16, *range(127, 136), 2043)] if audit else []
    check(len(checked) == data.count(b"ROWRESTOREOK ") and checked == expected,
          ("ring proof", len(checked), checked[:1], checked[-1:]))
    notice = re.findall(diag.NOTICE, data, re.M)
    check(len(notice) == data.count(b"context rows of the window rebuilt ") == 1
          and notice[0][0] == b"2043" and float(notice[0][1]) > 0, "PP history clock")
    print("replay-checked", len(checked), "last-ms", float(notice[0][1]), flush=True)


class Replay(proof.Stage):
    protocol = sys.modules[__name__]

    def __init__(self, mode, task, audit, reference):
        # Keep the fitted mixer and late TG lease fixed for every task.
        super().__init__(7, task, audit, reference)
        self.restore = mode
        check(0 <= mode <= 4 and (not audit or mode == 4), "rebuild setting")

    def configure(self, args, child):
        super().configure(args, child)
        check(not any(k.startswith((OPTION, "STRATA_DF2_RING", "STRATA_DF2_GEMM4",
                                    "STRATA_QWEN4_DF2_PREFILL")) for k in child),
              "unexpected PP history option")
        child[OPTION] = str(self.restore)
        child[OPTION + "_CHECK"] = str(int(self.proof))
        if self.proof:
            child["STRATA_DF2_RING_STATS"] = "1"

    def failed_request(self, key):
        if self.log.is_file() and self.log.stat().st_size < 32 << 20:
            for line in self.log.read_bytes().replace(key.encode(), b"<key>").splitlines():
                if line.startswith((b"ROWRESTOREDIFF ", b"PP history error", b"ROWRESTORE ")):
                    print("history failure", line[:200], flush=True)
        super().failed_request(key)

    def evidence(self, data):
        check_replay(data, self.restore, self.proof)
        if self.proof:
            diag.history(data, self.task)
        else:
            check(b"strata dflash2 ring:" not in data, "verbose timing")
        super().evidence(data)


def run(cases, audit, extra=None):
    class Checked(Replay):
        def verify(self):
            if extra:
                extra()
            super().verify()

    guard(full=True)
    proof.public.live.main(lambda series: proof.base.series(series, cases, audit, policy=Checked))
    guard(full=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP history proof")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(6000)
        run((("summary", 4), ("ja", 4)), True)
        signal.alarm(0)
        print("PP history proof complete", flush=True)
