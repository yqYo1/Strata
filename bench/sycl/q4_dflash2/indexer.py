"""Verify complete Qwen4 prefill index tiles on real Unbound prefixes."""
from dataclasses import dataclass
from pathlib import Path
import math
import re
import statistics
import sys
import tempfile

from compare import process
from screen import PYTHON, digest, git, require
from sweeps import Sweep

# Use the measured one-pass plan and a multi-pass reference.
CASES = {"one": (65536, 40960, 53248), "multi": (131072, 81920, 40960)}
ARMS = {"A": 4259, "B": 4096}
ORDERS = ("AB", "BA", "BA", "AB")
REPORT = re.compile(r"Q4INDEX ld=(\d+) rows=(\d+) batches=(\d+) full=(\d+) gemms=(\d+) cols=(\d+) "
                    r"compared=(\d+) scores=(\d+) q=(\d+) k=(\d+) tiny=(\d+) qmax=(\S+) kmax=(\S+)")


def coverage(rows, width, ld, audit):
    # Chunk and macro-window boundaries are aligned to the 256-query batch
    # except at request end. Completed keys persist across passes.
    require(ld in ARMS.values() and rows > 0 and width > 0 and (width >= rows or width % 2048 == 0),
            "index plan")
    seen = 0
    for start in range(0, rows, width):
        count = min(width, rows - start)
        ends = range(start + 256, start + count + 1, 256)
        active = [n // 4 + 1 for n in ends if n // 4 + 1 >= 2048]
        calls = sum(math.ceil(n / ld) for n in active)
        # A full tile's last query is divisible by four. Its predecessors
        # have 0, 1, 1, 1, 1, 2, ... fewer live score positions.
        checked = audit and ld == 4096
        live = sum(256 * n - sum((j + 3) // 4 for j in range(256)) for n in active)
        new_keys = 0
        if active:
            new_keys = active[-1] - 1 - seen
            seen = active[-1] - 1
        totals = (math.ceil(count / 256), len(active), calls, sum(active))
        details = (len(active), live, len(active) * 256 * 4 * 128, new_keys * 128) if checked else (0,) * 4
        yield (ld, count, *(10 * x for x in (*totals, *details)))


def check_reports(server, rows, ld, audit):
    entries = [s for s in server.splitlines() if s.startswith("Q4INDEX ")]
    qsa = [s for s in server.splitlines() if s.startswith("Q4QSA ")]
    expected = [x for row in rows for x in coverage(row["read_tokens"] - 1, row["sweep"][0], ld, audit)]
    require(len(entries) == len(expected) and len(qsa) == (len(entries) if audit else 0), "receipt count")
    for idx, (line, counts) in enumerate(zip(entries, expected, strict=True)):
        match = REPORT.fullmatch(line)
        require(match and tuple(map(int, match.groups()[:10])) == counts, ("index coverage", line, counts))
        tiny = int(match[11])
        maxima = tuple(map(float, match.groups()[-2:]))
        require(tiny <= sum(counts[-2:]) and all(math.isfinite(x) and (x > 0 if n else x == 0)
                                                for x, n in zip(maxima, counts[-2:], strict=True)), line)
        if audit:
            require(qsa[idx] == f"Q4QSA mask=0 check=1 rows={counts[1]} select=0 attn=0 direct=0 "
                    f"packed=0 full=0 retained=0 pruned=0 removed=0 mapped={10 * counts[1]} "
                    "exact=0 pv=0 rel=0 peak=0", qsa[idx])
        print(line, flush=True)
    require(any(x[3] for x in expected), "no eligible batches")


@dataclass(frozen=True)
class Index(Sweep):
    ld: int

    def settings(self, trace):
        require(self.ld in ARMS.values(), "index arm")
        result = {"STRATA_QWEN4_PREFILL_INDEX_LD": str(self.ld)}
        if trace:
            result["STRATA_QWEN4_QSA_CHECK"] = "1"
        return result

    def validate(self, server, rows, cap, trace):
        super().validate(server, rows, cap, trace)
        check_reports(server, rows, self.ld, trace)


def decision(groups):
    require(len(groups) == 4, "index repetitions")
    result = []
    for pos in (0, 1):
        for key in ("prompt_ms", "ttft_s"):
            a, b = ([g[x][pos][key] for g in groups] for x in "AB")
            require(all(v > 0 and math.isfinite(v) for v in a + b), key)
            wins = sum(y < x for x, y in zip(a, b, strict=True))
            ratio = statistics.median(b) / statistics.median(a)
            print(pos, key, "wins", wins, "ratio", ratio, flush=True)
            result.append(wins >= 3 and ratio < 1)
    return all(result)


def main():
    require(len(sys.argv) == 3 and sys.argv[1] in CASES and sys.argv[2] in ("audit", "timing"),
            "choose one or multi, audit or timing")
    require(digest(Path(sys.executable)) == PYTHON, "Python")
    rev = git("rev-parse", "HEAD")
    case, action = sys.argv[1:]
    audit = action == "audit"
    root = Path(tempfile.mkdtemp(prefix=f"strata-q4-index-{case}-{action}-"))
    print(root, flush=True)
    ctx, minimum, cap = CASES[case]
    observed, groups = {}, []
    for i, order in enumerate(("AB",) if audit else ORDERS):
        group = {}
        for arm in order:
            label = f"{i}-{arm}"
            sweep = Index(ctx, minimum, 0, ARMS[arm])
            rows = process(root, rev, label, "Q", "prefill", cap, audit, sweep=sweep)
            require(len(rows) == (1 if audit else 2), "index request count")
            for pos, row in enumerate(rows):
                entry = row["request_sha256"], row["read_tokens"], row["sweep"]
                require(observed.setdefault(pos, entry) == entry, "index request or placement mismatch")
                print(label, pos, entry, row["prompt_ms"], row["ttft_s"], flush=True)
            group[arm] = rows
        groups.append(group)
    if not audit:
        print("index leading dimension", case, "passed", decision(groups))


if __name__ == "__main__":
    main()
