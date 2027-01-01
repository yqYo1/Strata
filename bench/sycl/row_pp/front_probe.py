"""Exercise the fitted short PP path with the two original incident cases."""

import fcntl
import json
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import front_build as build
import fitted_proof as fitted
import replay_trial as trial
from front_build import LOCK, ROOT, check, unit
from replay_trial import s, replay, live

FILES = tuple(dict.fromkeys(fitted.FILES + tuple(
    str(Path(p).resolve().relative_to(ROOT)) for p in (
        __file__, trial.__file__, replay.__file__, s.__file__, s.fixture.__file__,
        s.teacher.__file__, HERE / "suffix_score.py", HERE.parent / "row_service.py",
    )
)))
REVISION = "c11194dfcbab1f608934cbad7a0621d548884c9a"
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
        1218616,
        "f49a63dffa1bc6031d91c0887273a0f4673746449018da1b5d493a522be1bbc4"
    ],
    "dflash2.o": [
        311544,
        "50ca87e029b5129516753afa8d6647d9b1c0f2cb74baff7bc7c094d1dad5f809"
    ],
    "expert_source.cpp": [
        194528,
        "988fb91ad61853ba61b915e5a92bde38cbbb528a1f4f9d6879948978638a1bbc"
    ],
    "expert_source.o": [
        480688,
        "0890046c6331d24814b5695aa1e8565bb4efea389473b0f5a3dd3fa9db8b27ad"
    ],
    "generate.cpp": [
        1041686,
        "4031c909f584124ed57abe8e4a9c141b14b7388c5b899d176a7bdbb00cfb1fde"
    ],
    "generate.o": [
        2461720,
        "faad27bdf207e484e10ef02048da87fb5c565990182676ff86b4658260363ad7"
    ],
    "prefill.cpp": [
        555055,
        "917a524f50de8091c9419c7a9cb095251872f5bc1365eb98dbd2114035974202"
    ],
    "prefill.o": [
        1623280,
        "c03f7a10cc1a43b342edfb961a988464b8f6b30a1ea0ff309c09c640cf6c181b"
    ],
    "qsa_prompt_attn_esimd.dp.cpp": [
        63082,
        "9b408a9b82d8f9e279e89b9a206084b487e31a6c1b4ef2912d1cc64eeb2ca17d"
    ],
    "qsa_prompt_attn_esimd.dp.o": [
        1362816,
        "265fc62540a0f9cb9911986f439131d63e24d87cb52d13a88b70ffdd96f00db4"
    ],
    "strata": [
        172710856,
        "200241c4d6297efdde5b77f82aede190e99cf34b9777a25c70488fac4cd51157"
    ]
}
EXPECTED = "e1d9556a0a9350091a585b277689d0744c74612638e7894a561a4f6607302c9f"


def work():
    return Path(os.environ["STRATA_ROW_FRONT"]).resolve(strict=True)


def guard(full=False):
    check(sys.flags.isolated and sys.dont_write_bytecode and len(sys.argv) == 2 and
          unit.git(ROOT, "rev-parse", "HEAD").decode().strip() == sys.argv[1], "controller")
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    build.identity(work(), REVISION, PRODUCTS, render_all=full)
    if full:
        fitted.shift.verify_dispatch(work())


def setup(args, child, trace, *, expected=None):
    fitted.configure(args, child, 2, 5, False, expected=work() if expected is None else expected)
    check(not any(k.startswith(("STRATA_ROW_PP_SUFFIX", "STRATA_ROW_PP_MIX",
          "STRATA_ROW_PP_SEGMENT", "STRATA_ROW_TG_", "STRATA_ROW_PP_HISTORY",
          "STRATA_ROW_PP_WINDOW_CLOCK", "STRATA_ROW_TG_QSA", "STRATA_FOLLOW"))
          for k in child) and child["STRATA_QWEN4_PREFILL_REPORT"] == "1" and
          child["STRATA_ROW_MIXED_AUDIT"] == "1", "serial diagnostic controls")
    child.update(STRATA_ROW_PP_MIX="3", STRATA_ROW_PP_MIX_CHECK="0",
                 STRATA_ROW_PP_HISTORY="0", STRATA_ROW_TG_VICTIMS="1", STRATA_ROW_TG_RANK="0")
    if trace:
        child["STRATA_ROW_PP_SEGMENT_TRACE"] = "1"


def audit_fields(frame):
    # The live-state gate and this diagnostic have different scopes.
    (values,) = re.findall(rb"^strata serve: STATE_HASH L=\d+ (.+)$", frame, re.M)
    entries = values.split()
    bits = dict(item.split(b"=", 1) for item in entries)
    active = (b"gdn", b"ple", b"tail", b"pooled", b"kv", b"ple_prev")
    extra = (b"mtp", b"stale", b"dead", b"pooled_full")
    check(len(entries) == len(bits) and set(bits) == set(active + extra), "state field set")
    print("fields", *(bits[k].decode("ascii") for k in extra), flush=True)


def inspect(frame, start, count, trace, *, paired_qk=True):
    short = count != 0
    rows = live.numbers(frame, rb"^ROWMIX" + rb" (\d+)" * 7 + rb"$")
    check(rows == ([(0, 0, start, count, 0, 160, 0)] if short else []) and
          frame.count(b"ROWMIX ") == len(rows), ("partial mixer", rows))
    expected = [(5, 0, 0, layer, start + d, min(count - d, 1024))
                for layer in range(3, 40, 4) for d in range(0, count, 1024)] if paired_qk else []
    got = live.numbers(frame, rb"^ROWBYTES" + rb" (\d+)" * 6 + rb"$")
    check(got == expected and frame.count(b"ROWBYTES ") == len(got),
          ("short packed QSA", expected, got))
    check(not re.search(rb"^(ROW(WIDE|PUBLISHED|MIXDIFF|BYTEDIFF) |Q4 swap )", frame, re.M),
          "unexpected dispatch or exchange")
    visits = re.findall(rb"^ROWFRONT (\d+) ([0-9a-f]{16}) ([0-9a-f]{16})$", frame, re.M)
    check(frame.count(b"ROWFRONT ") == len(visits) and
          [int(i) for i, _, _ in visits] == list(range(40 if trace and short else 0)),
          "short route coverage")
    return [(ids, weights) for _, ids, weights in visits]


def probe(_, unused, overlay, *, docs, worker, trace, order, records, routes, plans):
    guard()
    check(overlay == live.packed.ORIGINAL, "original row-v1")
    print("front worker", worker, int(trace), order, flush=True)
    with s.connect(work(), 1, configure=lambda a, c: setup(a, c, trace)) as context:
        for idx in order:
            doc = docs[idx]
            for primer in (True, False) if doc["resume"] else (False,):
                visits = []
                count = 0 if primer else doc["span"]
                key = idx, primer

                def receive(frame, clocks, unused_replay):
                    visits.extend(inspect(frame, doc["resume"], count, trace))
                    check(len(clocks) == 5, "phase clocks")

                record, plan, faults = trial.visit(
                    context, doc, idx, primer=primer, trace=False, hook=receive
                )
                check(not faults and plans.setdefault(key, plan) == plan, ("PP transfer", key, plan))
                if visits:
                    previous = routes.setdefault(key, visits)
                    changed = [(l, i, a, b) for l, pair in enumerate(zip(previous, visits, strict=True))
                               for i, (a, b) in enumerate(zip(*pair, strict=True)) if a != b]
                    print("front routes", key, s.BYTE(b"".join(i+w for i,w in visits)), changed[:3], flush=True)
                else:
                    changed = []
                ref = records.setdefault(key, record)
                same = trial.compare(ref, record, (worker, key))
                check(same and not changed, ("repeat failure", worker, key))
    guard()
    rows = sorted([idx, primer, a[1], s.BYTE(a[0])] for (idx, primer), a in records.items())
    seen = s.BYTE(json.dumps(rows).encode())
    print("front result", worker, len(rows), seen, flush=True)
    check(len(rows) == 14 and seen == EXPECTED, "historical state and aligned logits")


def main():
    guard(full=True)
    docs = replay.fixture()

    def run(exercise):
        routes, plans, records = {}, {}, {}
        seq = tuple(range(10))
        for worker, (trace, order) in enumerate(((True, seq), (False, seq),
                                                 (False, seq[::-1]), (True, seq[::-1]))):
            exercise(live.packed.ORIGINAL, test=probe, docs=docs, worker=worker, trace=trace,
                     order=order, records=records, routes=routes, plans=plans)
        check(len(routes) == 10 and len(plans) == 14, "front coverage")
        print("plans", [plans[(k, False)] for k in seq], flush=True)

    live.main(run)
    guard(full=True)
    print("short PP repetition complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("short PP repeat")
    signal.signal(signal.SIGALRM, expire)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.alarm(5400)
        main()
        signal.alarm(0)
