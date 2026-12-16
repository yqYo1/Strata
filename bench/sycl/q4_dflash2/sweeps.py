"""Unbound layer-major prefill. Change the window cap and balance independently."""
from dataclasses import dataclass
from pathlib import Path
import math
import re
import statistics
import sys
import tempfile

from compare import process
from screen import PYTHON, digest, git, require


# A and B use the original cap. C and D add eight 2048-row subchunks.
ARMS = {"A": (40960, 0), "B": (40960, 1), "C": (57344, 0), "D": (57344, 1)}
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")
CHUNK = 2048
METRICS = ("prompt_ms", "ttft_s")


def expected_window(n, cap, balance):
    if n <= cap:
        return n
    # Independent search, with an unchanged traversal count.
    sweeps = math.ceil(n / cap)
    if not balance:
        return cap
    return next(w for w in range(2 * CHUNK, cap + 1, CHUNK) if math.ceil(n / w) == sweeps)


@dataclass(frozen=True)
class Sweep:
    exact = False

    context: int
    minimum: int
    balance: int

    @property
    def initial_slots(self):
        return {65536: 2244, 131072: 2181}[self.context]

    def settings(self, trace):
        return {}

    def validate(self, server, rows, cap, trace):
        plans = re.findall(r"Q4 prefill calls=(\d+) begin=(\d+) count=(\d+) route=(\w+) width=(\d+) "
                           r"chunk=(\d+) slots=(\d+) capacity=(\d+) refilled=(\d+)", server)
        # One 45-token chat warmup. No prompt calibration on prefill-only runs.
        # The warmup uses decode windows. No batched prefill call in its receipt.
        empty = ("0", "0", "0", "none", "0", "0", "0", "0", "0")
        require(len(plans) == len(rows) + 1 and plans[0] == empty and
                server.count("strata serve: prompt 45 tokens = 0 reused + 45 read") == 1,
                ("receipts", plans))
        require("KV streaming:" not in server and server.count("DFlash2 drafter on") == 1 and
                "PLE table locked in RAM" in server and "selector codebooks: Q4_0 rows" in server,
                "worker or placement")
        for index, (row, data) in enumerate(zip(rows, plans[1:], strict=True)):
            calls, begin, count, route, w, tc, slots, capacity, refilled = data
            n = row["read_tokens"] - 1
            require(row["read_tokens"] >= self.minimum and n + 25 <= self.context, "input length")
            if self.exact:
                require(n + 1 == self.minimum, "unexpected exact input count")
            elif self.context == 65536:
                expected = ("9de6f20fc632afc1d928695a32c9abffba2e2bb5971c6acf7c9c00584d44cc61",
                            "7a50cc499ffa554fb69176017949d37fcf06dcdd8b621d4166cd6a72b0f2c1bb")
                require(n == 49018 and index < 2 and row["request_sha256"] == expected[index], "small case")
            else:
                require(81920 < n <= 106496, "expected three then two sweeps")
            width = expected_window(n, cap, self.balance)
            require((int(calls), int(begin), int(count), route, int(w), int(tc)) ==
                    (1, 0, n, "layer", width, CHUNK), ("unexpected prefill dispatch", data, width))
            require(0 < int(slots) == int(refilled) < self.initial_slots and int(capacity) >= width * 45136,
                    ("loan", data))
            ti = row["client_interval"]
            require(ti["request_begin_monotonic_ns"] < ti["first_output_monotonic_ns"]
                    <= ti["request_end_monotonic_ns"], "TTFT interval")
            row["sweep"] = (width, int(slots), int(capacity))
        if not trace:
            require("strata trace:" not in server, "trace on speed arm")
            return
        require(len(rows) == 1, "unexpected trace count")
        width, slots, capacity = rows[0]["sweep"]
        native = re.findall(r"qwen4 layer-major: n=(\d+) W=(\d+) sweeps=(\d+) T_c=(\d+) r=(\w+) borrowed=(\d+) MiB",
                            server)
        loans = re.findall(r"lent (\d+) slots for qwen4 layer-major \(W=(\d+), T_c=2048\) in ([\d.]+) ms", server)
        refill = re.findall(r"refilled (\d+) slots on 1 stage\(s\) in ([\d.]+) ms", server)
        require(len(native) == len(loans) == len(refill) == 1 and
                native[0][:5] == (str(n), str(width), str(math.ceil(n / width)), "2048", "fp32") and
                0 < int(native[0][5]) <= capacity >> 20 and
                loans[0][:2] == (str(slots), str(width)) and refill[0][0] == str(slots),
                ("trace", native, loans, refill))
        print("trace", native, loans, refill, flush=True)


def compare(groups):
    passed = {}
    for pair in ("AB", "AC", "BD", "CD", "AD"):
        a, b = pair
        gates = []
        for req in (0, 1):
            for metric in METRICS:
                x, y = ([g[arm][req][metric] for g in groups] for arm in pair)
                wins = sum(v < u for u, v in zip(x, y, strict=True))
                ratio = statistics.median(y) / statistics.median(x)
                print(a, "to", b, "request", req, metric, "ratio", ratio, "wins", wins)
                gates.append(ratio < 1 and wins >= 3)
        passed[pair] = all(gates)
    return passed


def main():
    require(len(sys.argv) == 1 and digest(Path(sys.executable)) == PYTHON, "pinned Python only")
    rev = git("rev-parse", "HEAD")
    root = Path(tempfile.mkdtemp(prefix="strata-q4-sweeps-"))
    print(root, flush=True)
    process(root, rev, "boundary", "Q", "prefill", 40960, True, sweep=Sweep(65536, 40960, 1))
    identity, admission, groups = {}, {}, []
    for i, order in enumerate(("ABCD", *ORDERS)):
        group = {}
        trace = i == 0
        for arm in order:
            cap, balance = ARMS[arm]
            sweep = Sweep(131072, 81920, balance)
            label = f"{i}-{arm}"
            rows = process(root, rev, label, "Q", "prefill", cap, trace, sweep=sweep)
            for j, row in enumerate(rows):
                request = (row["request_sha256"], row["read_tokens"])
                require(identity.setdefault(j, request) == request, "different workload")
                key = (arm, j)
                require(admission.setdefault(key, row["sweep"]) == row["sweep"], "changed cache or plan")
                print(label, j, request, row["sweep"], row["prompt_ms"], row["ttft_s"], flush=True)
            group[arm] = rows
        for j in range(1 if trace else 2):
            for a, b in ("AB", "CD"):
                require(all(x > y for x, y in zip(group[a][j]["sweep"], group[b][j]["sweep"], strict=True)),
                        ("no reduction in width, slots or capacity", a, b))
        if not trace:
            groups.append(group)
    passed = compare(groups)
    print("sweep comparisons", passed, "combined", all(passed[p] for p in ("AD", "BD", "CD")))


if __name__ == "__main__":
    main()
