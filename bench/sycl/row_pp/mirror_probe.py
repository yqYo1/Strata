"""Reconstruct the independent TG mirror and main-cache plans across two long PP loans."""

from collections import Counter
import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mirror_build as build
import pp_cold as cold
import reserve_probe as room
import live_session
from mirror_build import ROOT, LOCK, check, pp_link, unit
from row_pp.residency import ColdProfile
from pp_cold import live

REVISION = "b57c7e8aca3cd365f8050aeb35249ed71aafeb83"
PRODUCTS = {
    "expert_source.cpp": [194470, "7a677e9804206389de7a509923977502ccfc01e036892ae4c910b4ba6b62ca25"],
    "expert_source.o": [480696, "181da2f940818de99d62296d6fff42d3f8b55d0369d313df41b51bac5ec1fa56"],
    "generate.cpp": [1032447, "62f1fca37b3e3e03f6321ebdac5bc3427b2ebe2f9aa34e04b77bcab91b17e11f"],
    "generate.o": [2433728, "13e514dfa5a121477b4682fbe0b5e0ee793b5eb71a218556b63507dc7d563f36"],
    "late_prefill.hpp": [2253, "c8ae11967d11c4f3f3fc8d494483510e756669635af19fe75c08b2adc2aa3a77"],
    "mirror_owner.hpp": [8177, "493a80dcf53fa06e0479c3c8dc460db095d79003decd66bb9ab941f60a4d8b48"],
    "mirror_view.hpp": [1919, "a4e2d3a0855433fe1da54412022daa51a7934063466e045dbdb8ebc6e8fa39a5"],
    "strata": [167976088, "bf83888de40c6821c6ee86ac3303b44644672c524106b24ba3fc2445a7833043"],
    "sweep.cpp": [22282, "ddb7292ad13e8d9c2b70b819b4355903988a23924f109cb8c4b4be8eb0117c84"],
    "sweep.o": [789536, "b6db42425e3c8e7df0a0c3825974e1f8452380b78a3c9c4fc482b0501a22bd84"],
}
FILES = tuple(str(p.resolve().relative_to(ROOT)) for p in (Path(__file__), Path(cold.__file__),
    Path(room.__file__), Path(live_session.__file__)))
LENGTHS = (16384, 16380)
EXTENT = 80 * 1939456
MARGIN = 384 << 20
CONTROL = (
    "612f525acf4a93a809291bb6b099658e879c36df0cb33e5bcb6a8e0ca2f7d93b",
    "beef92c0fb43be2f9b43e0a99e15ac1fb8798f043dacd85ea48d8f17b640f751",
    "8707c86032da95a338298fdd3ccb8f7f1e54b9091f4890b160f51513953a9349",
    "37b7ea0322b61d7a525a4464a35deb8be9186a6964b7b2a2c94ceb2ee58eb84e",
    "981a8d9d532b59e5f55387975d0ee8a8082c92b5d6b5fc2c8e26ae02ce898635",
    "7adef097530089cbace5508235fd31411e155e2cbe874f90ccca598742cee638",
)


def work():
    return Path(os.environ["STRATA_ROW_MIRROR"]).resolve(strict=True)


def guard():
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    build.identity(work(), REVISION, PRODUCTS)


def fingerprint(value):
    return hashlib.sha256(repr(value).encode()).hexdigest()


def storage(mode, frame, labels):
    readings = re.findall(rb"^MIRRORROOM (\w+) (\d+) (\d+) (\d+) (\d+)$", frame, re.M)
    check([x[0] for x in readings] == labels, "TG storage observations")
    for label, arm, size, free, limit in readings:
        check(int(arm) == mode and int(size) == (EXTENT if mode and label != b"before" else 0)
              and int(free) >= MARGIN and int(limit) >= EXTENT, ("storage headroom", label, free))
        print("storage", label.decode(), int(size), int(free), int(limit), flush=True)


def installs(mode, profile, frame, chosen, previous=()):
    selections = re.findall(rb"^MIRRORIDS (.+)$", frame, re.M)
    uploads = live.numbers(frame, rb"^MIRRORLOAD (\d+) (\d+) (\d+) (\d+) (\d+)$")
    if chosen is None:
        check(not selections and not uploads, "unexpected TG upload")
        return
    count = len(chosen)
    needed = set(chosen) - set(previous)
    total = sum(profile.sizes[key // 256] for key in needed)
    check(0 < count == len(set(chosen)) <= 80 and len(selections) == len(uploads) == 1 and
          list(map(int, selections[0].split())) == [mode, count, *chosen] and
          uploads[0][:-1] == (mode, count, len(needed), total), ("TG upload", uploads, total))
    print("upload", uploads[0], fingerprint(chosen), flush=True)


def routing(mode, profile, frame, initial, active, visited):
    # The host commits a whole main batch before the next verifier call.
    # Weight demand is relative to those owners, including a mirror win.
    main = initial.copy()
    resident = set(main)
    check(len(main) == len(resident) == 2018, "unique main slots")
    widths = room.widths(frame)
    check(widths[0] == 4 and len(widths) > 2, "short verify suffix then TG")
    plans = live.numbers(frame, rb"^ROWPLAN (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    check(len(plans) == 40 * len(widths), "plan coverage")
    routes, gpu, expected = [], [], []
    demand = Counter()
    entries = groups = avoided = logical = cpu_jobs = duplicate = 0
    previous_calls, launches = visited
    transfers = []
    for line in frame.splitlines():
        if line.startswith(b"ROWPUBLISHED "):
            slot, key, size = map(int, line.split()[1:])
            check(0 <= slot < len(main) and 0 <= key < 10240 and key not in resident and
                  profile.sizes[main[slot]//256] == size == profile.sizes[key//256], "main slot")
            resident.remove(main[slot])
            main[slot] = key
            resident.add(key)
            transfers.append(slot)
            continue
        if not line.startswith(b"Q4 routes "):
            continue
        i = len(routes)
        layer, n = i % 40, widths[i // 40]
        values = [int(x, 16) for x in line.split()[4:]]
        ids = tuple(256 * layer + (x & 255) for x in values)
        routes.append(ids)
        counts = Counter(ids)
        local = hits = 0
        for key, mult in counts.items():
            if key in resident:
                hits += 1
                local += mult
                duplicate += int(i >= 40 and key in active)
            elif i >= 40:
                passes = (mult + 1) // 2
                demand[key] += passes
                if key in active:
                    hits += 1
                    local += mult
                    groups += 1
                    entries += mult
                    avoided += passes
                    logical += passes * profile.sizes[layer]
        if i >= 40:
            cpu_jobs += len(counts) - hits
        gpu_bits = [int(k in resident or (i >= 40 and k in active)) for k in ids]
        check([v >> 8 for v in values] == gpu_bits, ("unexpected placement", i))
        want = (layer, n*8, len(counts), hits, 0, local, 0, n*8-local, 0, profile.sizes[layer])
        check(plans[i] == want, ("plan", i, plans[i], want))
        if n*8 > local:
            expected.append((len(counts)-hits, len(counts)-hits, n*8-local))
        launches += int(hits > 0)
        if layer == 39:
            gpu.append((previous_calls + len(gpu) + 1, launches))
    check(live.numbers(frame, rb"^ROWGPU visits=(\d+) groups=(\d+)$") == gpu, "verifier launches")
    check(live.numbers(frame, rb"^ROWPOOL (\d+) (\d+) (\d+)$") == expected, "CPU jobs")
    (reported,) = live.numbers(frame, rb"^MIRRORHITS (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    n = len(widths) - 1
    want = (mode, 1, n, n*40, groups, entries, avoided, logical, sum(demand.values()) if mode >= 3 else 0)
    check(reported == want and (not active or groups > 0), ("mirror", reported, want))
    adj = live.numbers(frame, rb"^ROWADJACENT (\d+) (\d+)$")
    tables = live.numbers(frame, rb"^Q4 residency checked entries=(\d+) occupied=(\d+)$")
    check(adj and tables == [(10240, 2018)] * len(adj) and
          sum(x for x, _ in adj) == len(transfers), "publication checks")
    start = 0
    for size, checks in adj:
        chunk = transfers[start:start+size]
        check(size > 0 and len(set(chunk)) == size and checks == sum(t + 1 < 2018 for t in chunk),
              "adjacent slots")
        start += size
    print("mirror", reported, "CPU jobs", cpu_jobs, "main wins", duplicate, "swaps", len(transfers),
          "route", fingerprint(routes), flush=True)
    invariant = re.findall(rb"^(?:Q4 swap|ROWVICTIM|ROWPUBLISHED|ROWADJACENT|ROWAUTO|ROWOWNERS|"
                           rb"ROWUPLOAD|ROWREAD|strata qwen4 decode window:) .+$", frame, re.M)
    rank = sorted(demand, key=lambda k: (-demand[k] * profile.sizes[k//256], k))
    return (fingerprint(routes), fingerprint(invariant)), rank, gpu[-1], main


def probe(_, ids, overlay, mode):
    check(overlay == live.packed.ORIGINAL and len(ids) == 4101 and mode in range(8), "row-v1")
    guard()
    args, env = cold.arguments(work(), True)
    env.update(STRATA_ROW_CHECK_SLOTS="1", STRATA_ROW_POOL_CHECK="1", STRATA_ROW_TG_MIRROR=str(mode))
    check(all(key not in env for key in ("STRATA_VERIFY_STEPPED", "STRATA_SYCL_NO_GRAPH",
              "STRATA_ROW_TG_TAIL", "STRATA_ROW_EMPTY", "STRATA_ROW_ROUTE_FILE")), "unsupported capture")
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
    static = [l * 256 + e for l, e in profile.ranks[2018:2098]] if mode == 2 else None
    wire = cold.request()
    replay = list(map(int, wire.split()[-1].split(",")))
    check(len(replay) == 32769 and replay[0] != 50017, "replay length and root")
    replay[0] = 50017
    print("mode", mode, "replay", fingerprint(replay), flush=True)
    with live.worker(args, env) as (session, boot):
        pp_link.public.boot(boot, profile)
        storage(mode, boot, [b"before", b"open"])
        installs(mode, profile, boot, static)
        a, first, _ = cold.cold(session, wire, profile, True, LENGTHS)
        check(hashlib.sha256(a[1]).hexdigest() ==
              "7b331d2a4e203aa960adbe2a973361eb243bdf698b9eab10bcdaa034dd6d481e" and
              set(room.widths(first)) == room.GRAPH, "all verifier widths and control GDN")
        storage(mode, first, [b"end"])
        installs(mode, profile, first, None)
        before = room.snapshot(profile, first, owners, initial)
        proof1, rank, visited, placed = routing(mode, profile, first, owners, set(static or ()), (0, 0))
        room.published(profile, first, owners)
        check(owners == placed and owners != initial and min(x[2] for x in before) >= MARGIN,
              "first sweep and committed main exchanges")

        b, second = live_session.generation(session, replay, 0, 128)
        storage(mode, second, [b"end"])
        main = set(owners)
        chosen = [k for k in rank if mode < 6 or k not in main][:80]
        check(len(chosen) == 80, "second turn candidate count")
        installs(mode, profile, second, chosen if mode >= 4 else None)
        active = set(chosen if mode in (5, 7) else static or ())
        check(mode < 6 or not set(chosen).intersection(main), "duplicate initial mirror entries")
        print("at turn 2", mode, "active", len(active), "already in main", len(active.intersection(owners)),
              "ranked main overlap", len(set(rank[:80]).intersection(main)), flush=True)
        after = room.snapshot(profile, second, owners, initial)
        check(min(x[2] for x in after) >= MARGIN and
              all((x[:2], x[3:]) == (y[:2], y[3:]) and x[4] >= EXTENT
                  for x, y in zip(before, after, strict=True)), "replayed PP headroom")
        proof2, _, _, final = routing(mode, profile, second, owners, active, visited)
        check(not re.search(rb"Engine reset|GuC error|GPU (hang|reset|fault)|device lost|"
                           rb"ZE_RESULT_ERROR|UR_RESULT_ERROR|FATAL|stall report", boot+first+second, re.I),
              "worker health")
        result = tuple(fingerprint(x) for x in (a[:2], proof1, b, proof2, owners, final))
        print("invariants", mode, *result, "minimum bytes", min(x[2] for x in before + after), flush=True)
    guard()
    return result


def compare(run):
    original = None
    for mode in range(8):
        result = run(live.packed.ORIGINAL, test=probe, mode=mode)
        if mode == 0:
            check(result == CONTROL, ("independent control", result))
            original = result
        check(result == original, ("main/PP or numerical divergence", mode, result, original))
        print("mirror verified", mode, flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("mirror qualification")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(6900)
        guard()
        live.main(compare)
        guard()
        signal.alarm(0)
        print("mirror probe complete", flush=True)
