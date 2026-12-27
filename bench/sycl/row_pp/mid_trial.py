"""Unbound serial PP. Audit a saved prefix, branch, or cancel before measuring PP."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys
import hashlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mid_build as build
import pp_cold as cold
import live_mixed as live
import live_session as turns
from row_pp.residency import ColdProfile
from run import ROOT, LOCK, check, git

REVISION = "4801bd0421a9a6237a23345af2947c4f550e6182"
PRODUCTS = {
    "generate.cpp": [1032618, "83a1be13ce4ba93bfd03c3e009af0f99688976752cfa67db5cead3884108c727"],
    "generate.o": [2424864, "2ab3b97dd19836f9511ec69f55113a410f0f7c607cc0011da0b174198f741e6b"],
    "prefill.cpp": [511091, "acbcb3da4b1bc4d4777414e364daea08a7ba6b6f1bc25949bd37a6a381bd2591"],
    "prefill.o": [1432288, "f8bd0d216ebec67bfa2886f6ba3333b1297e3d53440f4abee2a7a52f2b9a21c2"],
    "strata": [167971920, "f7b4928cb7c4abbe9452aff11aa8eaa1d278cfb8b834368fe23aaf7415cfbf20"],
}
MID = 16384


def witness(frame, mode):
    rows = live.numbers(frame, rb"^ROWMID (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    check(
        rows == ([(mode, 40, 65863680, 294912, 15360, 5120, 40)] if mode else []), ("state coverage", rows)
    )


def fork_ids(wire):
    ids = [int(t) for t in wire.split()[-1].split(",")]
    check(len(ids) == 32769 and ids[MID] != ids[-5], "exact branch prefix")
    return ids[:MID] + ids[-5:]


def branch(session, wire, resume):
    result, data = turns.generation(session, fork_ids(wire), resume, 1)
    reads = re.findall(rb"^ROWREAD (.*)$", data, re.M)
    check(reads == ([] if resume else [b"0 16384 layer"]) + [b"16384 16388 verify"], reads)
    check(data.count(b"ROWCOPY checked=19524485120\n") == int(not resume), "fork PP coverage")
    check(b"ROWMID " not in data and b"ROWMIDCANCEL " not in data, "cold-only capture")
    return result


def interrupt(session, wire):
    lines, probe = session.read(b"MIDPOINT", wire)
    check(
        probe == [b"MIDPOINT", b"16"] and not any(s.startswith((b"T ", b"PP ")) for s in lines),
        "partial PP observer",
    )
    lines, _ = session.read(b"ROWEND", "STOP")
    frame = session.frame()
    (done,) = [line.split() for line in lines if line.startswith(b"DONE ")]
    # A single capture from bytes findall is a byte string. Iterating
    # it would yield the character codes of the layer's decimal digits.
    (layer,) = map(int, re.findall(rb"^ROWMIDCANCEL (\d+)$", frame, re.M))
    check(
        16 <= layer <= 40
        and not any(s.startswith((b"T ", b"PP ")) for s in lines)
        and lines[-1].split() == done
        and done[5] == b"cancel"
        and int(done[8]) == int(done[14]) == int(done[1]) == 0
        and b"ROWMID " not in frame,
        ("partial PP cancellation", layer, done, lines[-3:]),
    )
    loans = live.numbers(frame, rb"^Q4 prefill calls=1 .* slots=(\d+) capacity=\d+ refilled=(\d+)$")
    check(len(loans) == 1 and loans[0][0] == loans[0][1] > 1124, "cancel loan")
    print("cancel", layer, loans, flush=True)


def after_publication(session, wire, profile):
    # Cancel only after seeing a generated token. This is separate from
    # aborting the wide PP window before any checkpoint exists.
    progress, first = session.read(b"T", wire)
    check(len(first) >= 2 and not any(s.startswith(b"DONE ") for s in progress), "token before completion")
    lines, _ = session.read(b"ROWEND", "STOP")
    frame = session.frame()
    (done,) = [line.split() for line in lines if line.startswith(b"DONE ")]
    ids = [first[1]] + [s.split()[1] for s in lines if s.startswith(b"T ")]
    check(
        lines[-1].split() == done
        and done[5] == b"cancel"
        and 0 < len(ids) == int(done[1]) < 128
        and int(done[8]) == 0
        and int(done[2]) == int(done[14]) == 32769,
        "post-publication STOP",
    )
    cold.account(profile, frame, (32764,))
    witness(frame, 2)
    check(
        frame.count(b"ROWCOPY checked=19524485120\n") == 1 and b"ROWMIDCANCEL " not in frame,
        "post-publication PP coverage",
    )
    print("post-publication stop", len(ids), flush=True)


def sample(_, ids, overlay, *, work, mode, action):
    check(overlay == live.packed.ORIGINAL, "format")
    for f in (__file__, cold.__file__, turns.__file__):
        p = Path(f).resolve()
        check(
            p.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(p.relative_to(ROOT))), "controller"
        )
    build.identity(work, REVISION, PRODUCTS)

    audit = action != "time"
    args, child = cold.arguments(work, audit)
    check(not any(k.startswith("STRATA_ROW_PP_MID") for k in child), "inherited probe")
    child.update(STRATA_QWEN4_LM_MAX_W="32768", STRATA_ROW_PP_MID=str(mode))
    if action == "cancel":
        child["STRATA_ROW_PP_MID_INTERRUPT"] = "1"
    profile = ColdProfile(live.PROFILE)
    wire = cold.request()
    print("PP", mode, action, flush=True)
    with os.fdopen(os.memfd_create("pp-running-state"), "w+b") as dump:
        if audit:
            child["STRATA_ROW_PP_MID_FD"] = str(dump.fileno())
        with live.worker(args, child, (dump.fileno(),) if audit else ()) as (session, boot):
            build.pp_link.public.boot(boot, profile)
            if action == "cancel":
                interrupt(session, wire)
            if action == "after":
                after_publication(session, wire, profile)
                state, proof, elapsed = None, branch(session, wire, MID), None
            elif action in ("independent", "cancel"):
                state, proof, elapsed = None, branch(session, wire, 0), None
            else:
                lengths = (32764,) if mode == 2 else (16384, 16380)
                state, frame, elapsed = cold.cold(session, wire, profile, audit, lengths)
                witness(frame, mode)
                proof = branch(session, wire, MID) if audit else None
        expected = 66179112 if mode and action in ("audit", "after") else 0
        check(dump.tell() == expected, "midpoint byte count")
        if expected:
            dump.seek(0)
            payload = dump.read(expected)
            check(len(payload) == expected and not dump.read(1), "saved checkpoint extent")
            print("midpoint payload", hashlib.sha256(payload).hexdigest(), flush=True)
        else:
            payload = None
    check(cold.request() == wire, "workload changed")
    build.identity(work, REVISION, PRODUCTS)
    return state, proof, elapsed, payload


def main():
    work = Path(os.environ["STRATA_ROW_MID"]).resolve(strict=True)
    check(REVISION and PRODUCTS and work not in (build.BASE, build.pp_link.CAPACITY), "unrecorded midpoint")

    def sessions(run):
        def one(mode, action):
            return run(live.packed.ORIGINAL, test=sample, work=work, mode=mode, action=action)

        _, reference, _, _ = one(0, "independent")
        target = ordinary = None
        for mode in (0, 1, 2):
            state, proof, _, payload = one(mode, "audit")
            if mode == 0:
                target = state
            elif mode == 1:
                ordinary = payload
            else:
                check(ordinary and ordinary == payload, "PP midpoint payload mismatch")
            check(target and state == target and proof == reference, "original target or restored prefix")
        check(one(2, "cancel")[1] == reference, "cold recovery after interrupted PP")
        _, restored, _, after = one(2, "after")
        check(restored == reference and after == ordinary, "post-STOP midpoint restore")
        del ordinary, payload, after
        timings = {i: [] for i in range(3)}
        for mode in (0, 1, 2, 2, 1, 0):
            timings[mode].append(one(mode, "time")[2])
        print("PP us", timings, flush=True)
        for right, left in ((1, 0), (2, 1), (2, 0)):
            delta = [x - y for x, y in zip(timings[right], timings[left], strict=True)]
            print("time difference us", right, left, delta, all(t < 0 for t in delta), flush=True)

    live.main(sessions)


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("PP midpoint screen")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(6300)
        main()
        signal.alarm(0)
