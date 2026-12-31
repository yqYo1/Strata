"""Validate the serial TG victim bank, release boundary, rank stages and cache reuse."""

import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import victim_build as build
import fitted_proof as fitted
import bytes_time as linear
from bytes_time import LOCK, ROOT, check, git, public

FILES = tuple(dict.fromkeys(fitted.FILES + tuple(
    str(Path(m.__file__).resolve().relative_to(ROOT))
    for m in (fitted, linear, linear.suite, linear.row_long, sys.modules[__name__])
)))
REVISION = "0b00833102b6d01235c1d0f37f647d5c55c566a9"
PRODUCTS = {
    "dflash2.dp.cpp": [
        72399,
        "0e267e7a198ee87707cf2014240b60a92aedaa4270697ee505f9129e4ab935bb"
    ],
    "dflash2.dp.o": [
        1218624,
        "d8b4b7a0ee76bbf3cba82d5b8e680e505234478a005fde90ffe493050762a5e3"
    ],
    "expert_source.cpp": [
        194528,
        "988fb91ad61853ba61b915e5a92bde38cbbb528a1f4f9d6879948978638a1bbc"
    ],
    "expert_source.o": [
        480696,
        "92a5f1c5c3690f5dc7eca8ac911fa9d735d962e4b0b12fd29f51260f6da77ce1"
    ],
    "generate.cpp": [
        1037735,
        "95a77387ad190a7f28989492cab0b60050bb80a4b8b9a16fad42e091cb6d067c"
    ],
    "generate.o": [
        2448912,
        "64ee1b210977f80b1013468587dd3ce565857c2342280be9da7ff98f1abe8cc6"
    ],
    "prefill.cpp": [
        551241,
        "858ee332d4e014fc5fda3d1f6cb6528ba8d3239b6f1b251663d950988ffa146d"
    ],
    "prefill.o": [
        1555328,
        "8eab6035132b3dad6f1185204f6dd1e618553af2bc1aeb0ba146b1405fbdbcf5"
    ],
    "qsa_prompt_attn_esimd.dp.cpp": [
        63082,
        "9b408a9b82d8f9e279e89b9a206084b487e31a6c1b4ef2912d1cc64eeb2ca17d"
    ],
    "qsa_prompt_attn_esimd.dp.o": [
        1362824,
        "721075e81395640f8f612fefc538f4ace07d6ccae94b5d57cd44f47bbc5c9a9f"
    ],
    "strata": [
        172570496,
        "ede332bb89f107a80f56142b3eb02a58809e1fe1f450ae0ae8926f0bebfca96a"
    ]
}

# Rows measured on 93701f0641. Windows, accepted, offered and,
# per request, main publications, copy payload, hits, entries,
# avoided CPU passes and the corresponding logical bytes.
BASE = {
    "summary": (906, 1170, 1917, (
        (3355, 5936285696, 25429, 32174, 26532, 50109964288),
        (3220, 5665284096, 31919, 40486, 33351, 63024736256),
    )),
    "ja": (1023, 1224, 2002, (
        (3465, 6139140096, 18646, 23126, 19440, 36694556672),
        (3376, 5964693504, 28150, 35188, 29274, 55362678784),
    )),
}
RANK = "STRATA_ROW_TG_RANK"
FIFO = "STRATA_ROW_TG_VICTIMS"
AUDIT = (("summary", 0), ("summary", 4), ("summary", 8), ("summary", 7),
         ("ja", 0), ("ja", 7))


def work():
    return Path(os.environ["STRATA_ROW_VICTIM_WORKER"]).resolve(strict=True)


def guard():
    for path in FILES:
        check((ROOT / path).read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + path), path)
    build.identity(work(), REVISION, PRODUCTS)
    fitted.shift.verify_dispatch(work())


def publications(data, task, reference):
    # The promotions and their precise order must not change. Include
    # requests that reuse a prompt with an already adapted main cache.
    pub = public.live.numbers(data, rb"^ROWPUBLISHED (\d+) (\d+) (\d+)$")
    adj = public.live.numbers(data, rb"^ROWADJACENT (\d+) (\d+)$")
    tables = public.live.numbers(data, rb"^Q4 residency checked entries=(\d+) occupied=(\d+)$")
    check(adj and tables == [(10240, 2018)] * len(adj) and
          len(pub) == sum(t[0] for t in BASE[task][3]), "main publications")
    at = 0
    for n, checked in adj:
        batch = pub[at:at+n]
        check(0 < n <= 96 and len({s for s, _, _ in batch}) == n and
              len({k for _, k, _ in batch}) == n and checked == sum(s < 2017 for s, _, _ in batch),
              "main slot group")
        for slot, key, size in batch:
            check(slot < 2018 and key < 10240 and size == (1677312 if key < 1280 else 1939456),
                  "main slot geometry")
        at += n
    h = hashlib.sha256(repr((pub, adj)).encode("ascii")).hexdigest()
    print("publications", task, len(adj), len(pub), h, flush=True)
    check(at == len(pub) and reference.setdefault(task, h) == h, "different main cache trajectory")


class Stage(linear.Stage):
    protocol = sys.modules[__name__]
    option = RANK
    levels = (0, 1, 2, 3)
    pp_lengths = (32765,)

    def __init__(self, code, task, proof, reference):
        super().__init__(code & 3)
        self.task, self.proof, self.reference = task, proof, reference
        self.lease = code >> 2
        check(0 <= code < 8 or (proof and code == 8), "TG options")

    def configure(self, args, child):
        super().configure(args, child)
        check(child[RANK] == str(self.mask) and not set(child).intersection({
            FIFO, "STRATA_ROW_POOL_CHECK", "STRATA_ROW_TG_TAIL", "STRATA_ROW_TG_POOL",
            "STRATA_QWEN4_RES_CHECK", "STRATA_QWEN4_DECODE_ROUTES", "STRATA_POOL_SPIN_US",
            "STRATA_DF2_NO_PROMPT_CTX", "STRATA_QWEN4_DECODE_EXCHANGE", "STRATA_ROW_GROUPED_SLOTS",
        }), "TG settings")
        fitted.configure(args, child, 2, 5, False, expected=self.protocol.work())
        child[FIFO] = str(self.lease)
        self.audit = self.proof
        if self.proof:
            child.update(STRATA_ROW_CHECK_SLOTS="1", STRATA_QWEN4_RES_CHECK="1")

    def evidence(self, data):
        fitted.coverage(data, 2, 5, False, 32765)
        ranks = public.live.numbers(data, rb"^ROWDF2TOP (\d+) (\d+) (\d+)$")
        logs = public.live.numbers(data, rb"^ROWVICTIMS" + rb" (\d+)"*12 + rb"$")
        w, accepted, offered, turns = BASE[self.task]
        print("dispatch", self.task, self.mask, self.lease, len(ranks), sorted(set(ranks)), flush=True)
        check(0 < len(ranks) and (self.mask, 248320, 7) in ranks and
              all(m == self.mask and n == 248320 and 1 <= t <= 7 for m, n, t in ranks),
              "drafter selection dispatch")
        check(len(logs) == data.count(b"ROWVICTIMS ") == 2, "TG lease count")
        drafts = public.live.numbers(data, rb"^strata serve: prompt .* drafts accepted (\d+) of (\d+),")
        check(drafts == [(accepted, offered)]*2, ("both draft counts", drafts))
        for i, (log, expect) in enumerate(zip(logs, turns, strict=True)):
            print("victims", self.task, i, *log, flush=True)
            action, windows, batches, copied, verified, size, live, groups, entries, passes, saved, clear = log
            check((action, windows) == (self.lease, w), "window count")
            if not action:
                check(not any(log[2:]), "disabled path")
                continue
            check(0 < batches <= w-64 and 0 < live <= w-64 and
                  0 < copied <= expect[0] and verified == (copied if self.proof else 0) and
                  copied*1677312 <= size <= copied*1939456 and clear > 0, "copy totals")
            if action == 1:
                check(size == expect[1] and
                      (groups, entries, passes, saved) == (expect[2:] if self.proof else (0,)*4),
                      ("replayed TG victim demand", expect))
            else:
                check(self.proof and 0 < groups < expect[2] and size < expect[1] and
                      live < 256 and 0 < saved < expect[5], "early release")
        if self.proof:
            publications(data, self.task, self.reference)
        else:
            check(not re.search(rb"^(?:ROWPUBLISHED |ROWADJACENT |Q4 residency checked )", data, re.M),
                  "audit escaped into timing")


def series(run, cases, proof, *, policy=Stage):
    seen, reference = {}, {}
    blocks = linear.Blocks()
    for j, (task, code) in enumerate(cases, 1):
        check(signal.getitimer(signal.ITIMER_REAL)[0] > 2300, "deadline")
        print("factor", int(proof), j, task, code, flush=True)
        t = time.monotonic()
        run(public.live.packed.ORIGINAL, test=linear.trial, mode=code, task=task, seen=seen,
            blocks=blocks, stage=lambda m: policy(m, task, proof, reference))
        print("finished", int(proof), j, task, code, time.monotonic()-t, flush=True)
    check(len(seen) == 4 and len(blocks.witness) == 4 and blocks.count == len(cases)*4,
          "two full traces per task")
    check(set(reference) == (set(BASE) if proof else set()), "audit coverage")


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("TG victim verification")
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(11000)
        guard()
        public.live.main(lambda run: series(run, AUDIT, True))
        guard()
        print("victim proof complete", flush=True)
        signal.alarm(0)
