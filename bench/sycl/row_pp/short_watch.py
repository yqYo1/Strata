"""Compare marked short segment boundaries under a fixed, repeated conversation order."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import suffix_shape as shape
import short_trace_build as probe
from suffix_shape import live, replay, s, check

REVISION = "eefaaf09c433cf5f9d95403c30db3714f5a66a51"
PRODUCTS = {
    "generate.cpp": [
        1035335,
        "fa3035cab8d3eab64fa530c7a20ce87c9d4d2a27080373afe43c3471ec596501"
    ],
    "generate.o": [
        2423688,
        "bc0484d7548382d49d72d640e813c6db22fc584fd2601ececb7858d3826458f6"
    ],
    "late_prefill.hpp": [
        8372,
        "402960bddcfe155c49e5373a6e5f795ac39c48fd0646b8a4e727b16370c9700a"
    ],
    "prefill.cpp": [
        515928,
        "e7f542c188d6d87a8f4a07fa6b87c795824a482fa41a0e55bc5257a8534138e2"
    ],
    "prefill.o": [
        1448792,
        "2c6b7e6c2dcb95090a867bf4b809182c120ad203c3f10c9d3e1495722bdfd4ca"
    ],
    "strata": [
        168047792,
        "b4299d017de42d892c6e733e47dade8705709e82e1bdc5d56d983dc7d8a5a8f6"
    ],
    "sweep.cpp": [
        22641,
        "cf962c8949af563c5a2e68441d8f99e3ea31eeec48a5a65d30d548307e280af0"
    ],
    "sweep.o": [
        827600,
        "17bda55d632ee31f8a1077527a28ebcf8d8240fe324ad1379f7c927674eaf8c3"
    ]
}
ORDER = (2, 3, 3, 2, 3, 2, 2, 3)
# First observations in 86ab9fb2af on reservation 3. A fingerprint
# reference detects changes. It is not a numerical truth label.
FIRST = (
    (
        "91c816469f9dbbf6337e87b1c3a5c9bdb5ea62ade4d27c975a0afdd52293f57a",
        "2225946bc69c5941599b64226c1a78ad44ce5c8f99f9675eb6d349f7cb3e1693",
    ),
    (
        "ac051a3b452afb14f8af3bbd4a8b9d88184f61c5b6f7f27483664068f645b46c",
        "42e33e41c9476d3011e6a5089df95eb596240ffe08f8ade887afeeb05161e049",
    ),
    (
        "ec5d48f1cdf436fd2870abda0aa21da68e5afd84dca97af9d993a09e5c922e6e",
        "1443c953b9c7d913bf3d1298e5746e19d3cfb1d6f48b7c14f465b9e3072b30cc",
    ),
    (
        "45b6649612852e18fe72be176a6c180d36f30446e477cad3f1bd23624077daab",
        "1c135292a60f1c9f3d1a066f8ac8239bda07cfc74c9367a86e642278cbfb40a6",
    ),
    (
        "a457118919249097214612624a218aa8a38cc04e948fb6b60c9490b5ee7de99a",
        "8e70cb48e53dd690adc73ede2ff30e970141a3c2550b31b59346fe8eeebc7e75",
    ),
    (
        "e3d51eb2f4f7df936c6f112743b724d2c9e6c77779d0401285beb77b012cd3e6",
        "5d22d3cdd496b916022722993d14a51a29c4a77fe525f001ae420f1b2760f4aa",
    ),
    (
        "545f0c1a02e14cde8c1feeb58ee56cb3253d83f273c5a4b2ea621662bed3bd58",
        "af3fc162f1c30e92ddc4e76f90f21de30dc25d38a99f4644a805617926c76d31",
    ),
    (
        "c7b7e8529583caa892a1a87c6a511830eb3c3d7c2cea1606740512bd5e5b0c4d",
        "3bace9a73f64fa6bb856fba481a4f50f18fb8b39070f09932a4cb19666dcfb4e",
    ),
    (
        "75a0b52cf0260d6db1f61260381f15fd5baef20e332946474b47551285a289ab",
        "b535060bc533fb11a5f1845fc90a8cb4b20ce1bdc53b041a6493352397a621e5",
    ),
    (
        "3d5d9b2a4bc4b8be5ee5d7e730dcf17022afe7ea5796d91cbabf3c83552af2ea",
        "89e5d110155d6aecd96989c95942ef5ecbea1dc788d550ed10f211acb909d5aa",
    ),
)
HC0 = b"r0 lo0 up0 inj0 h0 bf0".split()
HC1 = b"bo r1 lo1 up1 inj1 h1 bf1 router ids weights shared".split()
GDN = b"qkv z ab gate beta conv state".split()
MARK = re.compile(rb"^ROWEDGE ([a-z0-9]+) (\d+) (\d+) (\d+) ([0-9a-f]{16})(?: ([0-9a-f]{16}))?$", re.M)
WEIGHT = b"d2a14ecdf56ef7b1"


def guard(work):
    shape.guard(None)
    key = str(HERE.relative_to(s.ROOT))
    check(HERE.read_bytes() == s.git(s.ROOT, "show", sys.argv[1] + ":" + key), key)
    probe.identity(work, REVISION, PRODUCTS)


def boundaries(frame, base, n, level, initial):
    check(1024 < n <= 2048, "two active chunks")
    chunks = [(base, 1024), (base + 1024, n - 1024)]
    expected = []
    for layer in range(40):
        expected.extend((layer, p, b"host", count) for p, count in chunks)
    for layer in range(40):
        middle = [b"query", b"attn"] if layer % 4 == 3 else GDN
        for p, count in chunks:
            expected.extend((layer, p, tag, count) for tag in HC0 + middle + HC1)
        expected.extend((layer, p, b"moe", count) for p, count in chunks)
    fields = MARK.findall(frame)
    check(len(fields) == frame.count(b"ROWEDGE ") == len(expected), ("edges", len(fields), len(expected)))
    seen = {}
    for want, (tag, layer, p, rows, v, w) in zip(expected, fields, strict=True):
        key = int(layer), int(p), tag, int(rows)
        check(key == want and key not in seen and (tag == b"host") == bool(w), ("edge", key, want))
        seen[key] = (v, w) if w else (v,)
    for key in expected[:80]:
        layer, p, _, rows = key
        dev = tuple(seen[layer, p, t, rows][0] for t in (b"ids", b"weights"))
        check(seen[key] == dev, ("route download", key, seen[key], dev))

    if b"ROWSLABDIFF " in frame or b"ROWSLABINVALID " in frame:
        print("fault", re.findall(rb"^ROWSLAB[A-Z]+ .+$", frame, re.M)[:16], flush=True)
        raise RuntimeError("page or activation mismatch")
    (mode, span, first, groups, size, bad, cpu, before, after), = re.findall(
        rb"^ROWSLAB (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) ([0-9a-f]{16}) ([0-9a-f]{16}) ([0-9a-f]{16})$",
        frame, re.M,
    )
    check(frame.count(b"ROWSLAB ") == 1 and cpu == before == after ==
          (WEIGHT if level == 2 else b"0"*16) and
          tuple(map(int, [mode, span, first, size, bad])) ==
          (level, n, int(level == 2 and initial), 19524485120, 0), ("slab", mode, span, first, cpu, before, after))
    bank = re.findall(rb"^ROWTOKENS (\d+) (\d+) ([0-9a-f]{16})$", frame, re.M)
    check(frame.count(b"ROWTOKENS ") == len(bank) == 40, "token coverage")
    products = re.findall(
        rb"^ROWPRODUCT (\d+) (\d+) (\d+) (\d+) ([0-9a-f]{16}) ([0-9a-f]{16})$", frame, re.M
    )
    check(frame.count(b"ROWPRODUCT ") == len(products) == int(groups), "product coverage")
    # Compare in execution order. Group boundaries may move when a
    # different router decision changes which experts are nonempty.
    ordered = {}
    cursor = 0
    for l, (layer, rows, digest) in enumerate(bank):
        check((int(layer), int(rows)) == (l, n), "input order")
        for p, count in chunks:
            for tag in HC0 + ([b"query", b"attn"] if l % 4 == 3 else GDN) + HC1:
                ordered[l, p, tag] = seen[l, p, tag, count]
        ordered[l, 0, b"a8"] = (digest,)
        first = 0
        while first < n * 8:
            layer, offset, num, count, plan, y = products[cursor]
            check((int(layer), int(offset)) == (l, first) and 1 <= int(num) <= 8192 and
                  1 <= int(count) <= 16, "sorted groups")
            ordered[l, first, b"links"] = (num, count, plan)
            ordered[l, first, b"expert"] = (y,)
            first += int(num)
            cursor += 1
        check(first == n * 8, "missing route")
        for p, count in chunks:
            ordered[l, p, b"moe"] = seen[l, p, b"moe", count]
    check(cursor == len(products), "residual groups")
    return ordered, len(products)


def compare_marks(worker, seq, idx, old, now):
    delta = [k for k, v in now.items() if old.get(k) != v]
    removed = old.keys() - now.keys()
    if not delta and not removed:
        return True
    print("drift", worker, seq, idx, len(delta), len(removed), flush=True)
    for k in delta[:16]:
        print("changed", k, old.get(k), now[k], flush=True)
    print("missing", sorted(removed)[:8], flush=True)
    for l in range(40):
        tags = [t.decode() for a, p, t in delta if l == a]
        if tags:
            print("stage", l, {t: tags.count(t) for t in sorted(set(tags))}, flush=True)
    return False


def run(_, unused, overlay, *, work, worker, docs, known, marks, plans):
    guard(work)
    level = ORDER[worker]
    check(overlay == live.packed.ORIGINAL, "original pack")
    print("process", worker, level, flush=True)
    success = True
    with s.connect(work, 3, trace=level) as context:
        for seq, idx in enumerate(shape.CASES):
            c = docs[idx]
            sample = {}

            def inspect(frame):
                edges, groups = boundaries(frame, c["resume"], c["span"], level, seq == 0)
                sample.update(edges)
                print("coverage", worker, seq, idx, len(edges), groups,
                      s.BYTE(repr(edges).encode()), flush=True)

            for prime in ([True, False] if c["resume"] else [False]):
                result, plan = shape.visit(context, c, 3, idx, primer=prime, inspect=None if prime else inspect)
                if plan:
                    check(plan == plans.setdefault(idx, plan), "allocation changed")
                k = idx, prime
                ref = known.setdefault(k, result)
                same = shape.compare(ref, result, (worker, seq, k))
                if not prime:
                    check(sample, "PP marks missing")
                    observed = result[1], s.BYTE(result[0])
                    if observed != FIRST[idx]:
                        print("new fingerprint", worker, seq, idx, observed, flush=True)
                        same = False
                    if not compare_marks(worker, seq, idx, marks.setdefault(idx, sample), sample):
                        same = False
                if not same:
                    print("stopped", worker, seq, k, flush=True)
                    success = False
                    break
            if not success:
                break
    guard(work)
    print("finished", worker, level, success, flush=True)
    return success


def main():
    work = Path(os.environ["STRATA_ROW_SUFFIX"]).resolve(strict=True)
    guard(work)
    docs = replay.fixture()
    check(len(shape.CASES) == 26 and shape.CASES.count(9) == 9 and
          sum(bool(docs[i]["resume"]) for i in shape.CASES) == 16 and FIRST[9] == replay.KNOWN[1],
          "same short replay")

    def series(exercise):
        known, marks, plans = {}, {}, {}
        for k in range(len(ORDER)):
            passed = exercise(live.packed.ORIGINAL, test=run, work=work, docs=docs,
                              worker=k, known=known, marks=marks, plans=plans)
            check(passed, "first observed difference")
        check(len(known) == 14 and len(marks) == len(plans) == 10, "probe coverage")
    live.main(series)
    guard(work)
    print("short replay observations complete", flush=True)


if __name__ == "__main__":
    def timeout(*_):
        raise TimeoutError("short layer diagnostics")
    os.umask(0o077)
    with s.LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(10800)
        main()
        signal.alarm(0)
