"""Price extra immutable TG records from complete serial verification routes."""

from collections import Counter
import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import sys
import time

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import demand
from demand import public, row_long, suite, ROOT, LOCK, check, git

# The unchanged 2018 main slots, including every published promotion.
# Mode 0 on both requests. The second request retains the ordinary
# main usage history. It is not the trial with a different early decay.
HISTORY = "98109e1adbf16b765709b14e3da315f417291d6d"
PACKETS = {
    "summary": (
        "b5244cb9e6f396f8bcd88981be3a969c71f479b6c2edeb2536ed204d25df44ad",
        "cd539119617c4687e67c412cece2f983ad3512fed1298048c34605ca18f2a896",
    ),
    "ja": (
        "3e30fb7b2eea69cb7a9d0d2d0b7809f9b5a6affcc133ca681e92659421b96587",
        "52ea90f5162d3c8887899f53c4a946e7f9bfbc4ddc528cd282046b0ee40a9729",
    ),
}
REFERENCE = {
    "summary": (
        (633964, 269396, 211375, 221669, 419974936576, 3355, 6398085120),
        (688592, 214768, 172274, 179735, 339850602496, 3220, 6122889216),
    ),
    "ja": (
        (728058, 239942, 195992, 203207, 385314269184, 3465, 6601463808),
        (782115, 185885, 153767, 159157, 301224196096, 3376, 6422036480),
    ),
}


class Probe(demand.Bound):
    def __init__(self, work):
        self.work = work

    def verify(self):
        demand.verify(self.work)
        suite.verify_clients()
        # Charging grouped records depends on the exact device and CPU
        # splitting logic in the original worker.
        base = public.live.REVISION
        for name in (
            "bench/sycl/row_int/engine_device.cpp",
            "include/strata/sycl/qwen4_row_device.hpp",
            "bench/sycl/row_int/engine_host.cpp",
            "include/strata/sycl/qwen4_row_decode.hpp",
        ):
            check((ROOT / name).read_bytes() == git(ROOT, "show", base + ":" + name), name)
        check(HERE.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(HERE.relative_to(ROOT))),
              "trace controller")

    def configure(self, args, child):
        super().configure(args, child)
        check(
            args[0] == self.work / "strata" and child["STRATA_QWEN4_LM_MAX_W"] == "16384"
            and child["STRATA_QWEN4_PREFILL_QSA"] == "5" and child["STRATA_ROW_PP_BCS"] == "2"
            and not {"UR_ENABLE_LAYERS", "STRATA_TG_RAMP", "STRATA_ROW_TG_TAIL"}.intersection(child),
            "fixed production settings",
        )


def rank(cost, limit=128):
    return frozenset(sorted((e for e in cost if cost[e] > 0), key=lambda e: (-cost[e], e))[:limit])


def demand_bytes(windows, sizes, *, decay=False):
    scores = Counter()
    for layers in windows:
        if decay:
            scores = Counter({e: v * 7 // 8 for e, v in scores.items() if v > 1})
        for jobs in layers:
            for e, n, gpu in jobs:
                if not gpu:
                    scores[e] += ((n + 1) // 2) * sizes[e // 256]
    return scores


def price(windows, sizes, extra):
    # wave counts are a lower bound on unit-work rounds under ideal
    # six-way assignment. The <=3 job branch splits by columns.
    jobs = rows = passes = host = device = duplicates = duplicate_rows = 0
    empty = split = waves = 0
    for layers in windows:
        for layer in layers:
            count = removed = 0
            for e, n, gpu in layer:
                count += int(not gpu)
                if e not in extra:
                    continue
                if gpu:
                    duplicates += 1
                    duplicate_rows += n
                    continue
                stride = sizes[e // 256]
                rows += n
                jobs += 1
                removed += 1
                passes += (n + 1) // 2
                host += ((n + 1) // 2) * stride
                device += n.bit_count() * stride
            left = count - removed
            empty += count > 0 and left == 0
            split += count > 3 and 0 < left <= 3
            waves += (count + 5) // 6 - (left + 5) // 6
    return rows, jobs, passes, host, device, duplicates, duplicate_rows, empty, split, waves


def verify_history():
    # Check the original ordered pair and six independent counters from
    # the full warm continuation, excluding the alternative retention projection.
    git(ROOT, "merge-base", "--is-ancestor", HISTORY, sys.argv[1])
    lines = git(ROOT, "show", HISTORY + ":docs/QWEN4_ARC.md").decode().splitlines()
    for task, windows in (("summary", 906), ("ja", 1023)):
        prefix = "    " + task[0] + " 0 "
        pairs = [l.split() for l in lines if l.startswith(prefix + "1261 " + PACKETS[task][0] + " ")]
        check(len(pairs) == 1 and tuple(pairs[0][3:5]) == PACKETS[task], "original route pair")
        rows = [l.split() for l in lines if l.startswith(prefix + f"0 {windows} ") and len(l.split()) == 14]
        check(
            len(rows) == 1 and tuple(map(int, rows[0][4:10])) == REFERENCE[task][1][1:]
            and rows[0][-1] == "0",
            "original warm continuation",
        )


def self_check():
    # Same ID promoted by the main cache. One 3-row CPU job costs two
    # pair passes and moves to groups of 2+1. A second ID is layer 5.
    groups = [price([[[(3, m, False)]]], [1], {3})[4] for m in range(1, 9)]
    check(groups == [1, 1, 2, 1, 2, 2, 3, 1], "device multiplicities")
    sizes = [32] * 5 + [48]
    windows = [[[(3, 3, False)], [(1280, 4, True)]], [[(3, 2, True)], [(1280, 4, False)]]]
    fixed = demand_bytes(windows, sizes)
    check(fixed == {3: 64, 1280: 96} and demand_bytes(windows, sizes, decay=True) == {3: 56, 1280: 96},
          "charge only CPU jobs")
    check(rank({1: 0, 4: 5, 3: 5}, 1) == {3}, "stable ties")
    check(price(windows, sizes, rank(fixed, 1)) == (4, 1, 2, 96, 48, 1, 4, 1, 0, 1), "marginal charge")
    check(price(windows, sizes, {3, 1280}) == (7, 2, 4, 160, 112, 2, 6, 2, 0, 2), "group price")
    for count in (4, 6, 7):
        steps = price([[[(e, 1, False) for e in range(count)]]], sizes, {1})
        check(steps[-3:] == (0, int(count == 4), int(count == 7)), "count boundaries")
    print("pricing self-check", flush=True)


def compare(task, profile, traces):
    sizes = profile.sizes
    first, _ = traces
    costs = [demand_bytes(t, sizes) for t in traces]
    for i, cost in enumerate(costs):
        baseline = price(traces[i], sizes, set(range(demand.N)))
        check(sum(cost.values()) == REFERENCE[task][i][4] and
              baseline[:4] == REFERENCE[task][i][1:5] and baseline[6] == REFERENCE[task][i][0],
              "all host records and all duplicated rows")
    both = costs[0] + costs[1]
    static = frozenset(l * 256 + e for l, e in profile.ranks[2018:2146])
    check(len(static) == 128, "static profile")
    best = rank(both)
    limit = sum(both[e] for e in best)
    print("marginal", task, "turn size unique-load-B CPU-rows jobs pairs host-B GPU-B "
          "duplicate-jobs rows empty split unit-wave-delta", flush=True)
    # Static and ideal bounds assume one initial load. The prefix ranks
    # observe 64 prior windows; never charge savings to their own inputs.
    for label, picked, start in (
        ("static", (static, static), 0),
        ("prefix", (rank(demand_bytes(first[:64], sizes)),) * 2, 64),
        ("recent", (rank(demand_bytes(first[:64], sizes, decay=True)),) * 2, 64),
        ("turn", (frozenset(), rank(costs[0])), 0),
        ("last", (frozenset(), rank(demand_bytes(first, sizes, decay=True))), 0),
        ("fixed-oracle", (best, best), 0),
        ("turn-oracle", (rank(costs[0]), rank(costs[1])), 0),
    ):
        previous = frozenset()
        total = 0
        for i, chosen in enumerate(picked):
            check(not chosen or len(chosen) == 128, "full selection")
            result = price(traces[i][start if i == 0 else 0:], sizes, chosen)
            load = sum(sizes[e // 256] for e in chosen - previous)
            print("price", task, label, i, len(chosen), load, *result, flush=True)
            # Distinguish movement from useful work. The two sensitivities
            # use 8 host bytes per upload byte and 4 or 2 device bytes
            # per host byte. Neither model assumes measured overlap.
            net = result[3] - 8 * load
            print("budget", task, label, i, net, net - result[4] // 4, net - result[4] // 2, flush=True)
            upper = sum(costs[i][e] for e in picked[i])
            check((result[3] <= upper if not i and start else result[3] == upper)
                  and upper <= sum(costs[i][e] for e in rank(costs[i])), "per-turn bound")
            total += result[3]
            previous = chosen
        if label != "turn-oracle":
            check(total == limit if label == "fixed-oracle" else total <= limit, "fixed bound")


def service(data, rows, task):
    clocks = re.findall(rb"^ROWPROCESS .+$", data, re.M)
    sections = [
        re.findall(pattern, data, re.M)
        for pattern in (rb"^ROWLIMIT .+$", rb"^ROWGEN .+$", rb"^strata serve: prompt .+$")
    ]
    check(all(len(g) == len(rows) for g in sections) and len(clocks) == 5 * len(rows), "accounting")
    for i, r in enumerate(rows):
        frames = [*(g[i] for g in sections), *clocks[5 * i : 5 * i + 5]]
        row_long.reconcile(b"\n".join(frames) + b"\n", r, check, reserve=0)
        check(
            r["reused"] == (32765 if i else 0)
            and r["prompt_read"] + r["reused"] == 32769
            and r["engine_generated"] - r["output_tokens"] in (0, 1)
            and r["drafts_offered"] >= r["drafts_accepted"] > 0,
            "cache or counters",
        )
        print(
            "rates",
            task,
            "trace",
            i,
            r["prompt_read"],
            r["reused"],
            r["prompt_ms"],
            r["engine_generated"],
            r["decode_ms"],
            r["drafts_accepted"],
            r["drafts_offered"],
            flush=True,
        )


def trial(_, ids, overlay, *, task, probe, replay=None):
    check(overlay == public.live.packed.ORIGINAL, "row-v1")

    def request(proc, key, pid, model):
        rows, seen = [], {}
        for turn in range(2):
            time.sleep(2.2)
            begin = suite.load_counters(pid)
            try:
                r = row_long.measure(
                    public.api, public.http.route, check, proc, key, pid, model, task, qk=True,
                    fingerprints=seen, model_id=(task, turn), prior=[x["id"] for x in rows],
                )
            finally:
                suite.pressure(begin, suite.load_counters(pid))
            rows.append(r)
        return rows

    def review(data, profile, rows):
        check(
            not re.search(
                rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                rb"stall report|watchdog abort|^FATAL |^ERR ",
                data, re.I | re.M,
            ),
            "engine fault",
        )
        plans, sweeps = public.prefill(data, profile, 16384)
        check(
            len(plans) == len(rows) == 2 and plans[0][:4] == (1, 32765, 16384, 2048)
            and plans[1] == (0,) * 7 and [n for _, n, _, _ in sweeps] == [16384, 16381],
            "two PP passes",
        )
        service(data, rows, task)
        boundary, _ = list(re.finditer(rb"^strata serve: prompt \d+ tokens = .+$", data, re.M))
        chunks = data[:boundary.end()], data[boundary.end():]
        carry = []
        traces = [[], []]
        packets = []
        for i, (row, chunk) in enumerate(zip(rows, chunks, strict=True)):
            buf, counts, volume = demand.pack(chunk, profile, row, carry=carry, trace=traces[i])
            check(
                hashlib.sha256(buf).hexdigest() == PACKETS[task][i]
                and len(traces[i]) == counts[0] and all(len(t) == 40 for t in traces[i])
                and (*counts[2:6], volume, *counts[7:]) == REFERENCE[task][i],
                "exact route, main placement and traffic",
            )
            if replay:
                packets.append(buf)
        return profile, traces, packets

    profile, traces, packets = public.drive(probe.work, overlay, 16384, request, review, instrument=probe)
    if replay:
        replay(task, profile, traces, packets)
    else:
        compare(task, profile, traces)


def main():
    probe = Probe(Path(os.environ["STRATA_ROW_CAPACITY"]).resolve(strict=True))
    probe.verify()
    verify_history()
    self_check()

    def series(exercise):
        for task in ("summary", "ja"):
            exercise(public.live.packed.ORIGINAL, test=trial, task=task, probe=probe)

    public.live.main(series)
    probe.verify()
    print("exact placement price", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("TG extra placement")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(2650)
        main()
        signal.alarm(0)
