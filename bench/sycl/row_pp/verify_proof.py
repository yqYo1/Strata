"""Compare prefill and generation captures on the original and isolated Q8_1 producers."""

import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_build as build
from verify_build import LOCK, ROOT, check, control, pp_link, unit
import live_session as turns
import reserve_probe as room
from pp_cold import live
import pp_cold as cold
from row_pp.residency import ColdProfile

REVISION = "69485afbf47cd24e9d103d50a35883d50fe3771d"
PRODUCTS = {
    "fused_gr.dp.cpp": [
        224380,
        "db5de9bafa62b09343339eb83ed0ef847aa5022f7a824163ca02382d5a114a7f"
    ],
    "fused_gr.dp.o": [
        2933712,
        "38b1d0587c8a76478b214ef4df1c1a1e83b4146da5fc246900fdfcf2b2ec5d2a"
    ],
    "generate.cpp": [
        1038117,
        "ef63381c3a45bfdceb22223b2ea022e942319e6dd18a4fb5c58821166d53e615"
    ],
    "generate.o": [
        2459232,
        "f26ab5a7b970a923b5a49e1e9eca59d4c0f4f7963a0f00c0de2218e67fd3035c"
    ],
    "strata": [
        173037880,
        "2c3e6ff49310c0fa282c573d2262dfbf8f24882c551bc2671196861c4b8a7d16"
    ],
    "verify.cpp": [
        282068,
        "5f1162ce55d68269c58ee91b447219b0147baf30e20cb2f7ee98ef2337c07d68"
    ],
    "verify.o": [
        970304,
        "4065bb08a04c490dc223e69ce78343151b751db0bf7f35f5f8bc7c14d81b63a4"
    ]
}
OPTION = "STRATA_ROW_TG_GR"
FILES = tuple(str(Path(p).resolve().relative_to(ROOT)) for p in
              (__file__, cold.__file__, room.__file__, turns.__file__))
# -2 is the separate executable that the new worker was linked against.
OLD = -2


def work():
    return Path(os.environ["STRATA_ROW_GR_WORKER"]).resolve(strict=True)


def guard(full=False):
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    control.guard(full=full)
    build.identity(work(), REVISION, PRODUCTS, render_all=full)
    check(work() != control.work(), "distinct workers")


def configure(mode, target, audit):
    args, child = cold.arguments(target, True)
    control.proof.base.fitted.configure(args, child, 2, 5, False, expected=target)
    check(mode in range(OLD, 4) and not any(k.startswith((OPTION, "STRATA_ROW_PP_MIX",
          "STRATA_ROW_TG_", "STRATA_ROW_PP_HISTORY", "STRATA_SYCL_QSA_CHUNK_DOWN",
          "STRATA_SYCL_QSA_VALUE8_K8_VEC", "STRATA_VERIFY_EAGER", "STRATA_VERIFY_STEPPED", "STRATA_FOLLOW")) for k in child),
          "serial options")
    child.update(STRATA_ROW_PP_MIX="3", STRATA_ROW_PP_MIX_CHECK="0",
                 STRATA_ROW_TG_VICTIMS="1", STRATA_ROW_TG_RANK="0", STRATA_ROW_PP_HISTORY="0",
                 STRATA_ROW_CHECK_SLOTS="1")
    if mode >= 0:
        child[OPTION] = str(mode)
    if audit:
        check(mode > 0, "audit policy")
        child[OPTION + "_CHECK"] = "1"
    check("STRATA_ROW_SKIP_Q8" in child and child["STRATA_SH_STREAM"] == "0" and
          "STRATA_QFUSE" not in child and "STRATA_VERIFY_QDEDUP" not in child and
          args[0] == target / "strata" and
          child["UR_ENABLE_LAYERS"] == "UR_LAYER_PARAMETER_VALIDATION" and
          child["STRATA_ROW_WORDS"] == "2" and child["STRATA_TRACE"] == "1" and
          child["EnableDirectSubmission"] == "0" and child["UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD"] == "1",
          "safety controls")
    return args, child


def capture(data, mode, base, tg, replay=()):
    rows = live.numbers(data, rb"^ROWTGGR (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    ordinary = [int(n) for n in re.findall(rb"^ROWBASEGR (\d+)$", data, re.M)]
    counts = (40 if mode & 1 else 0, 40 if mode & 2 else 0)
    expected = [(t, mode, *counts, *counts) for t in sorted(tg)] if mode >= 0 else []
    audited = live.numbers(data, rb"^ROWGRCHECK (\d+) (\d+) (\d+)$")
    visits = [(t, mode, i + 1) for i, t in enumerate(replay)]
    check(b"ROWGRFAULT" not in data and data.count(b"ROWGRCHECK ") == len(audited) and
          audited == visits and (not visits or mode > 0), "TG quantization execution coverage")
    print("capture", mode, ordinary, rows, "audited", len(audited),
          sum(t for t, _, _ in audited) * sum(counts) * 2304, flush=True)
    check(data.count(b"ROWTGGR ") == len(rows) and sorted(rows) == expected and
          data.count(b"ROWBASEGR ") == len(ordinary) and
          sorted(ordinary) == (sorted(base) if mode >= 0 else []),
          "generation and prompt capture ownership")


def digest(value):
    return hashlib.sha256(repr(value).encode()).hexdigest()


def small(session, ids, fd, mode, audit):
    # Every short request has a different first ID. Verify first-use and
    # previously captured widths on either side of a longer generation.
    observations, frames, base, tg = [], [], set(), set()
    active = []
    for i, (width, limit) in enumerate(((1, 1), (3, 1), (2, 1), (4, 1), (4, 8), (3, 1), (1, 1))):
        tokens = [50017+i, *ids[-width:]]
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        target, frame = turns.generation(session, tokens, 0, limit)
        steps = room.widths(frame)
        check(steps[0] == width and steps[1] == 1 and
              re.findall(rb"^ROWREAD (.*)$", frame, re.M) == [f"0 {width} verify".encode()]
              and b"ROWOWNERS " not in frame, ("short PP route", steps, width))
        base.add(width)
        base.update(t for t in steps[1:] if t > 4)
        active.extend(t for t in steps[1:] if t <= 4)
        tg.update(active)
        scores = os.pread(fd, sum(steps[1:])*248320*4, 0)
        check(os.fstat(fd).st_size == len(scores) == sum(steps[1:])*248320*4, "score extent")
        routes = re.findall(rb"^Q4 routes (.*)$", frame, re.M)
        obs = target, steps, routes, hashlib.sha256(scores).hexdigest()
        print("short", mode, i, steps, obs[-1], digest(obs), flush=True)
        observations.append(obs)
        frames.append(frame)
    capture(b"".join(frames), mode, base, tg, active if audit else ())
    return observations


def victim_records(frame):
    # Distinguish the FIFO totals from the G25 layer events. The pinned
    # row_service reader predates the FIFO and prefix-matches ROWVICTIM.
    # This cold request has 50 windows. Activation requires 64.
    summary = re.findall(rb"^ROWVICTIMS.*$", frame, re.M)
    check(summary == [b"ROWVICTIMS 1 50 0 0 0 0 0 0 0 0 0 0"] and
          frame.count(b"ROWVICTIMS") == 1, ("cold FIFO totals", summary))
    return frame.replace(summary[0] + b"\n", b"", 1)


class ColdExchange:
    def __init__(self, session):
        self.read = session.read
        self.session = session

    def frame(self):
        return victim_records(self.session.frame())


def check_gr_reader():
    base = b"ROWBASEGR 2\n"
    split = b"ROWTGGR 2 2 0 40 0 40\n"
    visits = b"ROWGRCHECK 2 2 1\nROWGRCHECK 2 2 2\n"
    capture(base + split + visits, 2, {2}, {2}, [2, 2])
    capture(base + split, 2, {2}, {2})
    for invalid in (base + split, base + split + visits * 2, split + visits,
                    base + split.replace(b"0 40", b"40 0") + visits,
                    base + split + visits.replace(b"2 2 2", b"2 2 1"),
                    base + split + visits + b"ROWGRFAULT\n"):
        try:
            capture(invalid, 2, {2}, {2}, [2, 2])
        except RuntimeError:
            continue
        raise RuntimeError("invalid GR trace accepted")


def check_reader():
    batch = b"Q4 swaps 1\nROWVICTIM 12\nQ4 swap 5 32 7 41 1939456\n"
    total = b"ROWVICTIMS 1 50 0 0 0 0 0 0 0 0 0 0\n"
    check(cold.exchange_pairs(victim_records(batch + total)) == [(b"12", b"5")],
          "layer exchange with FIFO")
    for bad in (batch, batch + total*2, batch + total.replace(b"50", b"51"),
                batch.replace(b"ROWVICTIM 12", b"ROWVICTIM 12x") + total,
                batch.replace(b"Q4 swaps 1", b"Q4 swaps 2") + total):
        try:
            cold.exchange_pairs(victim_records(bad))
        except RuntimeError:
            continue
        raise RuntimeError("invalid exchange trace accepted")


def full(session, profile, mode, audit):
    wire = cold.request()
    state, frame, _ = cold.cold(ColdExchange(session), wire, profile, True, (32764,))
    control.proof.base.fitted.coverage(frame, 2, 5, False, 32764)
    control.proof.counts(frame, 3, False, [(0, 32764)])
    check(hashlib.sha256(state[1]).hexdigest() ==
          "7b331d2a4e203aa960adbe2a973361eb243bdf698b9eab10bcdaa034dd6d481e", "GDN reference")
    steps = room.widths(frame)
    print("width histogram", [steps[1:].count(n) for n in range(1, 9)], flush=True)
    check(steps[0] == 4 and set(steps[1:]) >= {1, 2, 3, 4}, "requested verifier widths")
    frames = [frame]
    after = []
    tokens = list(map(int, wire.split()[-1].split(",")))
    for n in (3, 1, 2, 4):
        target, step = turns.generation(session, [50027+n, *tokens[1:n+1]], 0, 1)
        check(room.widths(step) == [n, 1] and
              re.findall(rb"^ROWREAD (.*)$", step, re.M) == [f"0 {n} verify".encode()],
              "post-decode prompt graph")
        frames.append(step)
        after.append((target, re.findall(rb"^Q4 routes (.*)$", step, re.M)))
    active = [t for t in steps[1:] if t <= 4] + [1]*4
    capture(b"".join(frames), mode, {1, 2, 3, 4, *steps}, {1, 2, 3, 4}, active if audit else ())
    print("model", mode, digest(state), digest(after), flush=True)
    return state, after


def probe(_, ids, overlay, *, mode, short, audit):
    guard()
    check(overlay == live.packed.ORIGINAL and len(ids) == 4101, "input assets")
    target = control.work() if mode == OLD else work()
    args, child = configure(mode, target, audit)
    profile = ColdProfile(live.PROFILE)
    print("model proof", mode, short, audit, target, flush=True)
    with os.fdopen(os.memfd_create("tg-verify"), "w+b") as buf:
        fds = (buf.fileno(),) if short else ()
        if short:
            child["STRATA_ROW_CHECK_LOGITS_FD"] = str(buf.fileno())
        with live.worker(args, child, fds) as (session, startup):
            pp_link.public.boot(startup, profile)
            try:
                result = (small(session, ids, buf.fileno(), mode, audit) if short
                          else full(session, profile, mode, audit))
            except BaseException:
                data = os.pread(session.log.fileno(), 4096, max(0, session.log.tell()-4096))
                print("worker tail", data.decode(errors="replace")[-640:], flush=True)
                raise
    guard()
    return result


def compare(run):
    for short, order in ((True, (OLD, 3)), (False, (OLD, -1, 0, 1, 2, 3))):
        original = None
        phases = [(m, m > 0) for m in order] + [(m, False) for m in reversed(order) if m > 0]
        for mode, audit in phases:
            observed = run(live.packed.ORIGINAL, test=probe, mode=mode, short=short, audit=audit)
            if original is None:
                original = observed
            check(observed == original, ("serial differential", short, mode, audit))
            print("verified", short, mode, audit, digest(observed), flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("TG graph parity")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(7800)
        check_reader()
        check_gr_reader()
        guard(full=True)
        live.main(compare)
        guard(full=True)
        signal.alarm(0)
        print("TG graph proof complete", flush=True)
