"""Compare causal TG placement rules on verified, unmodified HTTP routes."""

from collections import Counter
import fcntl
import os
from pathlib import Path
import signal
import sys

SOURCE = Path(__file__).resolve()
sys.path.insert(0, str(SOURCE.parent))
import slot_price as base
from slot_price import LOCK, ROOT, check, demand, git, public

LIMIT = 600
BEGIN = 64
CUTS = (64, 128, 256, 512)
POLICIES = ("profile", "victims", "observed", "refresh", "staged", "history", "history-refresh")


class Probe(base.Probe):
    def verify(self):
        for p in (SOURCE, Path(__file__).with_name("tail.hpp").resolve()):
            name = str(p.relative_to(ROOT))
            check(p.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + name), name)
        super().verify()


def moves(packet, windows):
    # demand.pack has already validated every row, swap and publication.
    values = memoryview(packet).cast("i")
    n = demand.N
    owners = {k for k, b in enumerate(values[:n]) if b}
    check(len(owners) == 2018 and values[n] == len(windows), "packet dimensions")
    i = n + 1
    transactions = []
    for layers in windows:
        width, accepted, cap = values[i:i + 3]
        check(0 <= accepted < width <= 8 and 0 <= cap <= 96, "packet width")
        i += 3 + width * 320
        count = values[i]
        check(0 <= count <= cap, "swap count")
        i += 1
        batch = []
        for _ in range(count):
            up, down = values[i:i + 2]
            batch.append((up, down))
            i += 2
        transactions.append(tuple(batch))
    check(i == len(values) and not transactions[-1], "transaction extent")
    return owners, transactions


def select(scores, sizes, main, count):
    # Weight the host passes by actual bytes, never by token identity.
    return sorted((k for k in scores if scores[k] and k not in main),
                  key=lambda k: (-scores[k] * sizes[k // 256], k))[:count]


def update(name, completed, extra, main, history, seen, sizes, profile, initial, outgoing):
    # Called immediately before the next window. Queue evicted weights
    # at the handoff of the previous window, ahead of main overwrites.
    if completed < BEGIN:
        return 0, 0
    if name == "victims":
        copied = 0
        for up, down in outgoing:
            extra.pop(up, None)
            check(down not in extra and down not in main, "victim source")
            if len(extra) == LIMIT:
                del extra[next(iter(extra))]
            extra[down] = None
            copied += sizes[down // 256]
        return 0, copied
    interval = (completed - BEGIN) // 128
    if (completed - BEGIN) % 128 or (interval and name in ("profile", "observed", "history")):
        return 0, 0
    if name == "profile":
        target = [k for k in profile if k not in initial and k not in main][:LIMIT]
    else:
        scores = seen + history if name.startswith("history") else seen
        target = select(scores, sizes, main, LIMIT)
    check(len(target) == LIMIT and len(set(target)) == LIMIT, "sufficient demand")
    # Keep existing top choices. Limit entrants by rank, replacing
    # the lowest priority old keys first. A dropped key costs no copy.
    cap = 96 if name == "staged" or interval else LIMIT
    added = [k for k in target if k not in extra][:cap]
    keep = [k for k in target if k in extra]
    stale = [k for k in extra if k not in target and k not in main]
    stale.sort(key=lambda k: (-seen[k] * sizes[k // 256], k))
    extra.clear()
    extra.update(dict.fromkeys((keep + added + stale)[:LIMIT]))
    check(set(added).issubset(extra) and not main.intersection(extra), "refresh geometry")
    return sum(sizes[k // 256] for k in added), 0


def replay(name, windows, initial, transactions, history, sizes, profile):
    main, extra = initial.copy(), {}
    seen = Counter()
    stats = [0] * 10
    h2d = local = peak = 0
    interim = []
    for i, (layers, batch) in enumerate(zip(windows, transactions, strict=True)):
        sent, copied = update(name, i, extra, main, history, seen, sizes, profile, initial,
                              transactions[i - 1] if i else ())
        h2d += sent
        local += copied
        peak = max(peak, sent + copied)
        check(len(extra) <= LIMIT, "slot count")
        change = base.price((layers,), sizes, extra)
        for j, value in enumerate(change):
            stats[j] += value
        for layer in layers:
            for k, n, gpu in layer:
                if name == "profile":
                    check((k in main) == gpu, "exact published owners")
                if not gpu:
                    seen[k] += (n + 1) // 2
        for up, down in batch:
            check(up not in main and down in main, "owner order")
            main.remove(down)
            main.add(up)
        h, g = stats[3:5]
        net = h - 11 * h2d - (g + 2 * local) // 4
        stress = h - 16 * h2d - (g + 2 * local) // 2
        if i + 1 in CUTS:
            interim.append(net)
    check(len(interim) == len(CUTS) and interim[0] == 0, "short request exclusion")
    return (len(extra), h2d, local, peak, *stats, *interim, net, stress), seen, main


def compare(task, profile, traces, packets):
    sizes = profile.sizes
    order = [l * 256 + e for l, e in profile.ranks]
    check(len(order) == len(set(order)) == demand.N, "profile")
    check(LIMIT % 10 == 0 and 32768 * 512 + (LIMIT // 10) * max(sizes) + 255 < 128 << 20,
          "one layer of tail storage")
    history = Counter()
    last = set(order[:2018])
    print("margins", task, "turn strategy slots H2D local peak rows jobs passes host device "
          "duplicated-jobs rows empty split waves net64 net128 net256 net512 net stress", flush=True)
    for turn, (windows, packet) in enumerate(zip(traces, packets, strict=True)):
        initial, transactions = moves(packet, windows)
        check(last == initial, "main cache continuity")
        counts = base.demand_bytes(windows, sizes)
        upper = sum(counts[k] for k in base.rank(counts, LIMIT))
        check(sum(counts.values()) == base.REFERENCE[task][turn][4], "logical reads")
        print("offline", task, turn, len(windows), sum(counts.values()), upper, flush=True)
        control = refreshed = None
        for name in POLICIES:
            stats, seen, last = replay(name, windows, initial, transactions, history, sizes, order)
            check({k: v * sizes[k // 256] for k, v in seen.items()} == counts, "causal demand")
            if name in ("profile", "observed", "history"):
                check(stats[7] <= upper, "fixed set cannot beat hindsight on this turn")
            if name == "observed":
                control = stats
            if name == "history" and not turn:
                check(stats == control, "empty history")
            if name == "refresh":
                refreshed = stats
            if name == "history-refresh" and not turn:
                check(stats == refreshed, "empty refreshed history")
            print("lease", task, turn, name, *stats, flush=True)
        history = seen


def self_check():
    sizes = [32] * 5 + [48] * 35
    check(select({3: 2, 7: 1, 1281: 1, 1282: 1}, sizes, {7, 1281}, 2) == [3, 1282],
          "weighted ranking")
    extra = {1: None, 3: None}
    for n in (63, 64):
        charges = update("victims", n, extra, {1}, {}, {}, sizes, [], set(), [(1, 2)])
        check(charges == ((0, 0) if n == 63 else (0, 32)), "victim threshold")
    check(list(extra) == [3, 2], "eviction order")
    scores = Counter({i: 1 for i in range(1200)})
    extra = {}
    for i in range(2):
        check(update("staged", BEGIN + i * 128, extra, set(), {}, scores, sizes, [], set(), [])
              == (96 * 32, 0), "batch cap")
    check(set(extra) == set(range(192)), "reuse")


def main():
    probe = Probe(Path(os.environ["STRATA_ROW_CAPACITY"]).resolve(strict=True))
    probe.verify()
    base.verify_history()
    base.self_check()
    self_check()

    def series(exercise):
        for task in ("summary", "ja"):
            print("start margin", task, flush=True)
            exercise(public.live.packed.ORIGINAL, test=base.trial, task=task, probe=probe, replay=compare)

    public.live.main(series)
    probe.verify()
    print("closed margins", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("TG placement trace")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(3600)
        main()
        signal.alarm(0)
