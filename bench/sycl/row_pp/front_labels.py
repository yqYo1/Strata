"""Compare short continuations with PP copies on the in-order compute queue."""

import fcntl
import json
import os
import re
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import front_probe as proof
import front_kv_proof as kv_proof
from front_probe import LOCK, ROOT, check, live, replay, s, unit


PILOT = (0, 11, 22, 3, 15, 9)
# Reproducibility anchors from the preceding direct and expansion
# comparisons, separate from the BF16 and GGUF quality references.
FIRST = (
    "e146fbb43b587f63bf4554c26c1b8bfc89d28b88d203f2362204cabe66bee3a1",
    "6abe593971555d6d5f5faffde4d9b913be6c9cedc2784f01dc981d3af0c29cba",
    "38e880fcd33bef521f308c6e1561a97616f0c97c26d8365276eaf000030ee1f2",
    "915e526e16be71b52223ff2f7be34be9f19f96668bbf89398baf0c06ad1cb3a7",
    "4da76afadb4146c88181f35a77f34880a18421039d58b00904d409eae62d6e99",
    "fc5f2a93f74d3abd9761a62974c1909d6c9be6ec1769679e40c212b43d7e5032",
)


def guard(full=False):
    proof.guard(full=full)
    if os.environ.get("Q4_SHORT_KV_PAIR") == "1":
        kv_proof.guard(full=full)
    for path in (Path(__file__).resolve(), HERE / "suffix_experts.py"):
        key = str(path.relative_to(ROOT))
        check(path.read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + key), key)


def run(_, unused, overlay, *, mode, docs, count=4, plain_kv=None):
    guard()
    check(overlay == live.packed.ORIGINAL, "row-v1")
    records, routes, primers = [], [], []

    check(plain_kv in (None, "nvfp4", "int8"), "KV control")
    check(bool(plain_kv) == (os.environ.get("Q4_SHORT_KV_PAIR") == "1"), "worker selection")
    worker = kv_proof.work() if plain_kv else proof.work()
    selection = 4 if plain_kv else 5
    kernels = []

    def admission(boot, profile):
        slots = profile.slots(live.BUDGET)
        check(slots == 2018 and live.numbers(
            boot, rb"pre-filled (\d+) of (\d+) slots from the profile") == [(slots, slots)],
            "complete initial residency")
        (gib,) = re.findall(rb"the K/V in (\d+\.\d+) GiB of pinned RAM", boot)
        check(abs(float(gib) - (10.3125 if plain_kv == "int8" else 5.625)) <= 0.0051, "host KV")
        print("KV admission", plain_kv, mode, count, len(docs), slots, gib.decode(), flush=True)

    def setup(args, child):
        proof.setup(args, child, False, expected=worker)
        check(child["STRATA_ROW_PP_BCS"] == "2", "initial weight copy mode")
        child["STRATA_ROW_PP_BCS"] = "0"
        if plain_kv:
            check(child["STRATA_ESIMD_LV"] == "2" and not set(child).intersection({
                "STRATA_ROW_PV", "STRATA_QWEN4_QSA_CHECK", "STRATA_KV_ROT",
                "STRATA_PROMPT_ATTN_OLD", "STRATA_PROMPT_ATTN_ESIMD",
            }), "unmatched attention overrides")
            args[args.index("--kv") + 1] = plain_kv
            child["STRATA_QWEN4_PREFILL_QSA"] = str(selection)

    def inspect(frame, profile, reads):
        s.dispatch(frame, profile, reads, upload=0)
        proof.audit_fields(frame)
        spans = [(int(a), int(b), p.decode())
                 for a, b, p in re.findall(rb"^ROWREAD (\d+) (\d+) (\w+)$", frame, re.M)]
        check(spans == reads and frame.count(b"ROWREAD ") == len(reads), "all PP reads")
        layers = [(a, b) for a, b, kind in spans if kind == "layer"]
        start, n = (layers[0][0], layers[0][1] - layers[0][0]) if layers else (0, 0)
        proof.inspect(frame, start, n, False, paired_qk=selection == 5)
        if plain_kv:
            kernels.extend(re.findall(rb"^strata: prompt attention on the (\w+) DPAS \(ESIMD\)$",
                                      frame, re.M))
            if layers:
                (boundary,) = live.numbers(
                    frame, rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$")
                check(boundary[1:3] == (2018, 2018), "admitted PP cache")
                print("KV loan", len(records), *boundary, flush=True)
        qsa = live.numbers(frame, rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ")
        expected = [(selection, n, 10 * n, 10 * n if selection == 5 else 0)] if layers else []
        check(qsa == expected and frame.count(b"Q4QSA ") == len(expected), ("QSA rows", qsa))
        if len(reads) == 2:
            (report,) = re.findall(s.PP, frame, re.M)
            routes.append([spans, int(report[0]), int(report[5])])
            print("measured", mode, len(records), *routes[-1], flush=True)

    with s.connect(worker, mode, configure=setup,
                   admission=admission if plain_kv else None) as context:
        for c in docs:
            ids, start = c["ids"], c["resume"]
            end = start + c["span"]
            if start:
                primers.append(s.step(context, ids[:start], [42], 0, [(0, start - 1, "verify")],
                                      validate=inspect))
            reads = [(start, end, "layer" if mode else "verify"), (end, len(ids) - 1, "verify")]
            records.append(s.step(context, ids, c["labels"][:count], start, reads, validate=inspect))
            first = records[-1][3][0]
            print("prefix", mode, len(records) - 1, *first, flush=True)
    check(len(records) == len(routes) == len(docs), "route coverage")
    if plain_kv:
        check(kernels == ([plain_kv.encode()] if mode else []), ("ESIMD entry", kernels))
    guard()
    return records, routes, primers


def main():
    guard(True)
    docs = replay.fixture()
    wire = json.dumps(docs, sort_keys=True, separators=(",", ":")).encode()
    check(s.BYTE(wire) == s.WIRE and all(len(c["ids"]) <= 2304 for c in docs), "corpus")

    flag = os.environ.get("Q4_SHORT_KV_PAIR", "0")
    check(flag in ("0", "1"), "comparison plan")
    options = ("nvfp4", "int8") if flag == "1" else (None,)

    def sessions(exercise):
        def collect(kv, mode, batch, count=4):
            data = exercise(live.packed.ORIGINAL, test=run, mode=mode, docs=batch,
                            count=count, plain_kv=kv)
            if kv == "nvfp4" and batch is subset:
                kv_proof.compare(mode, count, data[0], data[2])
            return data

        # A longer forced continuation must not alter the first row.
        subset = [docs[i] for i in PILOT]
        pilots = {}
        arms = [(kv, mode) for kv in options for mode in (1, 0)]
        for key in arms:
            kv, mode = key
            one, routes, primers = collect(kv, mode, subset, 1)
            four, routes4, primers4 = collect(kv, mode, subset)
            check(routes == routes4, "first-row paths")
            s.repeat(primers, primers4)
            for i, a, b, expected in zip(PILOT, one, four, FIRST, strict=True):
                check(a[0] == b[0][:s.STRIDE] and a[3] == b[3][:1], ("first-row identity", key, i))
                if mode and kv != "int8":
                    check(a[3][0][3] == expected, ("copy schedule mismatch", i))
            pilots[key] = four
        print("first row complete", flush=True)
        records, actual, prefix = {}, {}, {}
        order = arms if len(arms) == 2 else [arms[i] for i in (0, 2, 3, 1)]
        for key in order + order[::-1]:
            kv, mode = key
            observed, spans, primers = collect(kv, mode, docs)
            check(len(primers) == 10, "cache primers")
            for i, head in zip(PILOT, pilots[key], strict=True):
                row = observed[i]
                if row[2] != head[2]:
                    print("pilot schedule", key, i, head[2], row[2], flush=True)
                check(row[:2] == head[:2] and row[3] == head[3], ("main vs pilot", key, i))
            if key in records:
                check(spans == actual[key], "different launch sequence")
                s.repeat(records[key], observed)
                s.repeat(prefix[key], primers)
            else:
                records[key], actual[key], prefix[key] = observed, spans, primers
        guard()

        def pair(kv):
            return tuple({m: table[kv, m] for m in (0, 1)} for table in (records, actual))

        original, routes = pair(options[0])
        byte = pair("int8") if flag == "1" else None
        s.score(wire, original, route_evidence=routes, byte=byte)

    live.main(sessions)
    guard(True)
    print("KV diagnosis complete" if flag == "1" else "front labels complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("short PP scoring")
    signal.signal(signal.SIGALRM, expire)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.alarm(30600 if os.environ.get("Q4_SHORT_KV_PAIR") == "1" else 22400)
        main()
        signal.alarm(0)
