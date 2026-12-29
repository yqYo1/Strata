"""Sample long-PP allocations before and after the 1M serial verifier graphs are populated."""

import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reserve_build as build
import pp_cold as cold
from reserve_build import ROOT, LOCK, check, pp_link, unit
from row_pp.residency import ColdProfile
from pp_cold import live

REVISION = "e27b63ac4a79fcf3577a0c98bb3901d20e69f982"
PRODUCTS = {
    "late_prefill.hpp": [2253, "c8ae11967d11c4f3f3fc8d494483510e756669635af19fe75c08b2adc2aa3a77"],
    "strata": [167966616, "9594a80696c3ad4b7e509ad91247933650dcd5585e1bdaee72af8fa46daad995"],
    "sweep.cpp": [22282, "ddb7292ad13e8d9c2b70b819b4355903988a23924f109cb8c4b4be8eb0117c84"],
    "sweep.o": [789536, "939914ba318f75dc4ce59ca2e49494a94d6f43eb1940650df1f60f1063224a6c"],
}
FILES = tuple(str(p.resolve().relative_to(ROOT)) for p in (Path(__file__), Path(cold.__file__)))
LENGTHS = (16384, 16380)
GRAPH = set(range(1, 9))


def work():
    return Path(os.environ["STRATA_ROW_ROOM"]).resolve(strict=True)


def guard():
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    build.identity(work(), REVISION, PRODUCTS)


def widths(frame):
    routes = re.findall(rb"^Q4 routes (\d+) (\d+)((?: [0-9a-f]{4})+)$", frame, re.M)
    seen = []
    for i, (layer, items, values) in enumerate(routes):
        n = int(items)
        if i % 40 == 0:
            seen.append(n)
        check(int(layer) == i % 40 and n == seen[-1] and n in GRAPH and
              len(values.split()) == n * 8 and max(int(x, 16) for x in values.split()) < 512,
              ("bad route", i, layer, n))
    check(seen and len(routes) == len(seen) * 40 and len(routes) == frame.count(b"Q4 routes "),
          "complete graph trace")
    return seen


def one(session, tokens, steps):
    wire = "GEN 1 temperature=0 " + ",".join(tokens)
    lines, _ = session.read(b"ROWEND", wire)
    frame = session.frame()
    (done,) = [line.split() for line in lines if line.startswith(b"DONE ")]
    check(lines[-1].split() == done and int(done[1]) == sum(s.startswith(b"T ") for s in lines) == 1
          and int(done[2]) == int(done[14]) == len(tokens) and int(done[8]) == 0
          and done[6:8] == [b"0", b"0"], ("GEN 1", done))
    check(widths(frame) == [steps, 1] and not re.search(
        rb"ROWPUBLISHED |ROWVICTIM |Q4 swap |Engine reset|GuC error|GPU (hang|reset|fault)|"
        rb"device lost|ZE_RESULT_ERROR|UR_RESULT_ERROR|FATAL|stall report", frame, re.I),
        ("extra verification", steps))
    if len(tokens) <= 9:
        check(re.findall(rb"^ROWREAD (.*)$", frame, re.M) == [f"0 {steps} verify".encode()]
              and b"ROWROOM " not in frame and b"ROWOWNERS " not in frame, "short route")
    return frame


def published(profile, frame, owners):
    queue = []
    victim = None
    cross = 0
    total = 0
    published_slots = []
    for line in frame.splitlines():
        if line.startswith(b"ROWVICTIM "):
            check(victim is None, "duplicate victim")
            victim = int(line.split()[1])
        elif line.startswith(b"Q4 swap "):
            layer, new, old, slot, size = map(int, line.split()[2:])
            check(victim is not None and 0 <= victim < 40 and 0 <= layer < 40
                  and 0 <= slot < len(owners) and owners[slot] == 256 * victim + old
                  and size == profile.sizes[victim] == profile.sizes[layer], "exchange")
            cross += int(layer != victim)
            victim = None
            queue.append((slot, 256 * layer + new, size))
        elif line.startswith(b"ROWPUBLISHED "):
            slot, key, size = map(int, line.split()[1:])
            check(queue and queue.pop(0) == (slot, key, size) and key not in owners, "publication")
            owners[slot] = key
            published_slots.append(slot)
            total += 1
    adj = live.numbers(frame, rb"^ROWADJACENT (\d+) (\d+)$")
    check(not queue and victim is None and (total, cross) == (192, 180)
          and len(adj) == 12 and sum(n for n, _ in adj) == total, "incomplete swap")
    offset = 0
    for n, checked in adj:
        batch = published_slots[offset:offset+n]
        check(n > 0 and len(set(batch)) == n and checked == sum(slot + 1 < len(owners) for slot in batch),
              ("successor readback", n, checked, batch))
        offset += n
    print("first swaps", total, cross, "adjacent", sum(n for _, n in adj), flush=True)


def snapshot(profile, frame, owners, initial):
    (loan,) = live.numbers(frame, rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$")
    first, end, slots, capacity, need = loan
    check(slots == end == len(owners) == 2018 and need == cold.window_bytes(LENGTHS[0])[0],
          ("changed configuration", loan))
    p = profile.plan(slots, need, owners=owners)
    changed = sum(x != y for x, y in zip(owners[:first], initial[:first], strict=True))
    check((first, capacity) == (p["first"], p["capacity"]) and
          live.numbers(frame, rb"^ROWOWNERS (\d+) (\d+)$") == [(first, changed)] * 2 and
          live.numbers(frame, rb"^ROWUPLOAD (\d+) (\d+) (\d+)$") == [(2, 40, p["sent"])] * 2 and
          live.numbers(frame, rb"^ROWBRIDGE (\d+) (\d+)$") == [(1, p["extra"])] * 2 and
          live.numbers(frame, rb"^ROWPPARENA (\d+) (\d+) (\d+)$") == [(1, p["runs"], p["peak"])] * 2 and
          live.numbers(frame, rb"^ROWREFILL (\d+) (\d+)$") == [(p["loan"], capacity)] and
          re.findall(rb"^ROWKEPT (\d+)$", frame, re.M) == [str(first).encode()] and
          frame.count(f"ROWCOPY checked={profile.total}\n".encode()) == 2, "published loan")
    check(re.findall(rb"^ROWREAD (.*)$", frame, re.M) == [b"0 32764 layer", b"32764 32768 verify"]
          and live.numbers(frame, rb"^ROWPLANES (\d+) (\d+)$") == [(7, n * 320) for n in LENGTHS]
          and live.numbers(frame, rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ")
          == [(5, n, 10 * n, 10 * n) for n in LENGTHS], "repeated route")
    sweeps = live.numbers(frame, rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=(\d+) valid=1$")
    rooms = live.numbers(frame, rb"^ROWROOM (\d+) (\d+) (\d+) (\d+) (\d+)$")
    rss = re.findall(rb"^ROOMRSS (\d+)$", frame, re.M)
    clients = re.findall(rb"^ROWROOM [^\n]+\n(.*?)^ROOMEND$", frame, re.M | re.S)
    check(len(rooms) == len(sweeps) == len(rss) == len(clients) == 2, "missing PP memory observations")
    print("loan", loan, "changed", changed, p, flush=True)
    for n, sweep, row, used, lines in zip(LENGTHS, sweeps, rooms, rss, clients, strict=True):
        size, allocated, room, total, max_single = row
        check(size == n and sweep == (p["sent"], profile.total - p["sent"], allocated)
              and 0 < allocated < total and 0 < room <= total and 0 < max_single <= total,
              "device observation")
        xe = sorted(set(live.numbers(lines, rb"^ROOMXE (-?\d+) (-?\d+) (-?\d+)$")))
        print("sweep", n, "bytes", allocated, "free", room, "total", total, "limit", max_single,
              "RSS KiB", int(used), "xe KiB", xe or "unavailable", flush=True)
    return rooms


def probe(_, ids, overlay):
    check(overlay == live.packed.ORIGINAL and len(ids) == 4101, "row-v1")
    guard()
    args, env = cold.arguments(work(), True)
    env["STRATA_ROW_CHECK_SLOTS"] = "1"
    check(args.count("--prompt-cache") == 1 and args[args.index("--prompt-cache")+1] == "2"
          and all(args[i+1] == "0" for i, flag in enumerate(args) if flag == "--conversation-cache-mib")
          and not any(str(a).startswith("--conversation-cache-mib=") for a in args),
          "cache settings")
    check(env["STRATA_ROW_PP_BCS"] == "2" and env["STRATA_COPY_ENGINE"] == "0"
          and env["UR_ENABLE_LAYERS"] == "UR_LAYER_PARAMETER_VALIDATION"
          and env["STRATA_TRACE"] == "1" and "STRATA_VERIFY_EAGER" not in env
          and env["EnableDirectSubmission"] == "0" and env["UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD"] == "1",
          "graph and safety controls")
    profile = ColdProfile(live.PROFILE)
    initial = [l * 256 + e for l, e in profile.ranks[:profile.slots(live.BUDGET)]]
    owners = initial.copy()
    wire = cold.request()
    with live.worker(args, env) as (session, boot):
        pp_link.public.boot(boot, profile)
        state, frame, _ = cold.cold(session, wire, profile, True, LENGTHS)
        check(hashlib.sha256(state[1]).hexdigest() ==
              "7b331d2a4e203aa960adbe2a973361eb243bdf698b9eab10bcdaa034dd6d481e", "GDN")
        before = snapshot(profile, frame, owners, initial)
        published(profile, frame, owners)
        ready = set(widths(frame))
        print("verifier widths", sorted(ready), flush=True)
        ids = wire.split()[-1].split(",")
        check(ids[0] not in {str(i) for i in range(50017, 50026)}, "distinct roots")
        for n in sorted(GRAPH - ready):
            one(session, [str(50017 + n)] + ids[1:n + 1], n)
            ready.add(n)
            print("additional width", n, flush=True)
        check(ready == GRAPH and owners != initial, "unpopulated replay")
        after = snapshot(profile, one(session, ["50017"] + ids[1:], 4), owners, initial)
        check(all((x[:2], x[3:]) == (y[:2], y[3:]) for x, y in zip(before, after, strict=True)),
              "sweep extent drift")
        minimum = min(x[2] for x in before + after)
        max_slot = max(profile.sizes)
        slots = min(128, max(0, (minimum - (384 << 20)) // max_slot))
        print("provisional limit", slots, "maximum slot bytes", max_slot, "sampled minimum", minimum,
              "margin for 128", minimum - 128 * max_slot, flush=True)
        print("replayed minimum", min(x[2] for x in after),
              "free deltas", [y[2] - x[2] for x, y in zip(before, after, strict=True)], flush=True)
    guard()


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP memory qualification")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(2700)
        guard()
        live.main(lambda run: run(live.packed.ORIGINAL, test=probe))
        guard()
        signal.alarm(0)
        print("memory probe complete", flush=True)
