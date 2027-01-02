"""Compare shared prompt verification and TG-only FWHT capture at every width."""

import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import input_build as build
from input_build import LOCK, ROOT, check, control, pp_link, unit
import live_session as turns
import reserve_probe as room
from pp_cold import live
import pp_cold as cold
from row_pp.residency import ColdProfile

REVISION = "4d5bd2c7c79d261cfd8e91bbd1c0c69b41be56c4"
PRODUCTS = {
    "engine_device.cpp": [
        9360,
        "47fe2e451342cf9f5957e7ddea88ebae4206cd247b72e2cbbc2163ee3a086d8b"
    ],
    "engine_device.o": [
        469312,
        "9e66b7f395559d7142d22dfc2e8a5d81418aa0e6f1db7f013113d47072796cbc"
    ],
    "generate.cpp": [
        1038150,
        "8ba5a087251508208772f715cbcf5c4cf99fbdf922b9264640a425906b1322f0"
    ],
    "generate.o": [
        2459672,
        "b018b3301451b1313de8c9ea38b8c41c57df694974df247d261c864673e9f6a0"
    ],
    "strata": [
        172832600,
        "9cb7784635eed383bb044f7fb05517001401b00dd0ef26f312a710e8f2acb5e9"
    ],
    "verify.cpp": [
        279933,
        "db2692b50ff1f867f98790129ecb9dfa8827926a12ce590bdefafabcfd3a847b"
    ],
    "verify.o": [
        952304,
        "4c7c559f21023e1681fd4e905076d8bbf7dd15bf61444f3a36e4c3c3c7ff1269"
    ]
}
LAST = 3
WIDTHS = set(range(1, 9))
MODES = tuple(range(-1, 4))
OPTION = "STRATA_ROW_TG_INPUT"
FILES = tuple(str(Path(p).resolve().relative_to(ROOT)) for p in
              (__file__, cold.__file__, room.__file__, turns.__file__))
# -2 is the separate executable that the new worker was linked against.
OLD = -2


def work():
    return Path(os.environ["STRATA_ROW_INPUT_WORKER"]).resolve(strict=True)


def guard(full=False):
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    control.guard(full=full)
    build.identity(work(), REVISION, PRODUCTS, render_all=full)
    check(work() != control.work(), "distinct workers")


def configure(mode, target, audit):
    args, child = cold.arguments(target, True)
    control.proof.base.fitted.configure(args, child, 2, 5, False, expected=target)
    check(mode in (OLD, *MODES) and not any(k.startswith((OPTION, "STRATA_ROW_PP_MIX",
          "STRATA_ROW_TG_", "STRATA_ROW_PP_HISTORY", "STRATA_SYCL_QSA_CHUNK_DOWN",
          "STRATA_SYCL_QSA_VALUE8_K8_VEC", "STRATA_VERIFY_EAGER", "STRATA_VERIFY_STEPPED", "STRATA_FOLLOW")) for k in child),
          "serial options")
    child.update(STRATA_ROW_PP_MIX="3", STRATA_ROW_PP_MIX_CHECK="0",
                 STRATA_ROW_TG_VICTIMS="1", STRATA_ROW_TG_RANK="0", STRATA_ROW_PP_HISTORY="0",
                 STRATA_ROW_CHECK_SLOTS="1")
    if mode >= 0:
        child[OPTION] = str(mode)
    check(child["STRATA_ROW_REPORT"] == "1" and "STRATA_ROW_EMPTY" not in child and
          "STRATA_ROW_SHORT" not in child, "row controls")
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


def split(t):
    return t in WIDTHS


def option(t, mode):
    if mode == 2:
        return 2 if t in (1, 3, 4) else 0
    return 1 if mode == 3 and t > 6 else mode


def changed(t, mode):
    return split(t) and option(t, mode) > 0


def capture(data, mode, base, tg, replay=()):
    check(mode in (OLD, *MODES) and set(tg) <= WIDTHS and set(base) <= WIDTHS, "scope")
    rows = live.numbers(data, rb"^ROWTGINPUT (\d+) (\d+) (\d+) (\d+)$")
    ordinary = [int(n) for n in re.findall(rb"^ROWBASEINPUT (\d+)$", data, re.M)]
    expected = [(t, mode, option(t, mode), 80) for t in sorted(tg)] if mode >= 0 else []
    audited = live.numbers(data, rb"^ROWINPUTCHECK (\d+) (\d+) (\d+)$")
    visits = [(t, mode, i + 1) for i, t in enumerate(t for t in replay if changed(t, mode))]
    check(b"ROWINPUTFAULT" not in data and data.count(b"ROWINPUTCHECK ") == len(audited) and
          audited == visits and (not replay or (mode > 0 and visits)), "transform execution coverage")
    print("capture", mode, ordinary, rows, "audited", len(audited),
          sum(t for t, _, _ in audited) * 40 * 578 * 4, flush=True)
    check(data.count(b"ROWTGINPUT ") == len(rows) and sorted(rows) == expected and
          data.count(b"ROWBASEINPUT ") == len(ordinary) and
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
        base.update(t for t in steps[1:] if not split(t))
        active.extend(t for t in steps[1:] if split(t))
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


def check_input_reader():
    t = 2
    base = b"ROWBASEINPUT 2\n"
    split = b"ROWTGINPUT 2 3 3 80\n"
    one = b"ROWINPUTCHECK 2 3 1\n"
    visits = one + b"ROWINPUTCHECK 2 3 2\n"
    capture(base + split + visits, LAST, {t}, {t}, [t, t])
    capture(base + split, LAST, {t}, {t})
    for invalid in (base + split, base + split + visits * 2, split + visits,
                    base + split.replace(b"3 3", b"3 1") + visits,
                    base + split.replace(b"80", b"79") + visits,
                    base + split + visits + b"ROWINPUTFAULT 2\n", base + split + one * 2):
        try:
            capture(invalid, LAST, {t}, {t}, [t, t])
        except RuntimeError:
            continue
        raise RuntimeError("invalid input trace accepted")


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
    check(steps[0] == 4 and sum(steps[1:]) == 201 and
          [steps[1:].count(n) for n in range(1, 9)] == [2, 16, 6, 8, 7, 1, 4, 6],
          "requested verifier widths")
    frames = [frame]
    after = []
    tokens = list(map(int, wire.split()[-1].split(",")))
    for n in (3, 1, 2, 4, 5, 6, 7, 8):
        target, step = turns.generation(session, [50027+n, *tokens[1:n+1]], 0, 1)
        check(room.widths(step) == [n, 1] and
              re.findall(rb"^ROWREAD (.*)$", step, re.M) == [f"0 {n} verify".encode()],
              "post-decode prompt graph")
        frames.append(step)
        after.append((target, re.findall(rb"^Q4 routes (.*)$", step, re.M)))
    active = [t for t in steps[1:] if split(t)]
    check(set(active) == WIDTHS and sum(changed(t, mode) for t in active) >= int(audit), "active widths")
    capture(b"".join(frames), mode, WIDTHS, WIDTHS, active + [1]*8 if audit else ())
    print("model", mode, digest(state), digest(after), flush=True)
    return state, after


def vocabulary(fd, mode):
    # First 201 rows are the full TG verifier output, followed by one
    # TG row on each of eight prompt re-entry requests. Read scores in
    # fixed rows, comparing the entire vocabulary including rejected rows.
    n = 248320 * 4
    check(os.fstat(fd).st_size == 209 * n, "full logit extent")
    result = []
    total = hashlib.sha256()
    for i in range(209):
        slab = os.pread(fd, n, i * n)
        check(len(slab) == n, "short logit row")
        total.update(slab)
        result.append(hashlib.sha256(slab).digest())
    print("scores", mode, len(result), total.hexdigest(), flush=True)
    return result


def probe(_, ids, overlay, *, mode, short, audit, raw=False):
    check(not raw or (not short and not audit and mode in MODES), "raw policy")
    guard()
    check(overlay == live.packed.ORIGINAL and len(ids) == 4101, "input assets")
    target = control.work() if mode == OLD else work()
    args, child = configure(mode, target, audit)
    profile = ColdProfile(live.PROFILE)
    print("score proof" if raw else "model proof", mode, short, audit, target, flush=True)
    with os.fdopen(os.memfd_create("tg-verify"), "w+b") as buf:
        fds = (buf.fileno(),) if short or raw else ()
        if fds:
            child["STRATA_ROW_CHECK_LOGITS_FD"] = str(buf.fileno())
        with live.worker(args, child, fds) as (session, startup):
            pp_link.public.boot(startup, profile)
            try:
                result = (small(session, ids, buf.fileno(), mode, audit) if short
                          else full(session, profile, mode, audit))
                if raw:
                    result = result, vocabulary(buf.fileno(), mode)
            except BaseException:
                data = os.pread(session.log.fileno(), 4096, max(0, session.log.tell()-4096))
                print("worker tail", data.decode(errors="replace")[-640:], flush=True)
                raise
    guard()
    return result


def compare(run):
    for short, order in ((True, (OLD, LAST)), (False, (OLD, *MODES))):
        original = None
        phases = [(m, m > 0) for m in order] + [(m, False) for m in reversed(order) if m > 0]
        for mode, audit in phases:
            observed = run(live.packed.ORIGINAL, test=probe, mode=mode, short=short, audit=audit)
            if original is None:
                original = observed
            check(observed == original, ("serial differential", short, mode, audit))
            print("verified", short, mode, audit, digest(observed), flush=True)
    baseline = None
    for mode in MODES:
        observed, scores = run(live.packed.ORIGINAL, test=probe, mode=mode, short=False,
                               audit=False, raw=True)
        check(observed == original, ("score run changed model state", mode))
        if baseline is None:
            baseline = scores
        for i, (actual, wanted) in enumerate(zip(scores, baseline, strict=True)):
            check(actual == wanted, ("vocabulary mismatch", mode, i))
        print("verified logits", mode, digest(observed), digest(scores), flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("TG graph parity")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(7800)
        check_reader()
        check_input_reader()
        guard(full=True)
        live.main(compare)
        guard(full=True)
        signal.alarm(0)
        print("TG input proof complete", flush=True)
