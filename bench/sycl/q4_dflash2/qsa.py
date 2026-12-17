"""Unbound long prefill. Check real score distributions before measuring QSA."""
from dataclasses import dataclass
from pathlib import Path
import math
import re
import statistics
import sys
import tempfile

from compare import process
from screen import PYTHON, digest, git, require, service
from sweeps import Sweep

# Pair QK and PV independently. Keep banding without compaction as
# the prerequisite of the short-list comparison.
ARMS = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 12, "G": 15,
        "H": 7, "I": 5, "J": 6}
ORDERS = ("ABCDEFGHIJ", "JIHGFEDCBA", "DGBJEIAFCH", "HCFAIEJBGD")
# Every candidate needs both its direct comparisons and each prerequisite.
PARENTS = {"B": "A", "C": "A", "D": "ABC", "E": "A", "F": "AE",
           "I": "ABE", "J": "ACE", "H": "ADEIJ", "G": "ADFH"}
PAIRS = tuple(parent + arm for arm, parents in PARENTS.items() for parent in parents)


def eligible(result):
    passed = {"A": True}
    for arm, parents in PARENTS.items():
        passed[arm] = all(passed[p] and result[p + arm] for p in parents)
    return {arm: passed[arm] for arm in PARENTS}


def stages(server, mask, rows, chunk):
    found = [line for line in server.splitlines() if line.startswith("Q4Stage ")]
    expected = []
    if mask:
        variants = [v for v in range(4) if v & mask == v] if mask & 3 else []
        for layer in range(3, 40, 4):
            for start in range(0, rows, chunk):
                n = min(chunk, rows - start)
                for event in ("pages", "mapped"):
                    expected.append(f"Q4Stage {event} layer={layer} start={start} rows={n}")
                for variant in variants:
                    for event in ("enter", "complete"):
                        expected.append(f"Q4Stage {event} variant={variant} rows={n}")
    require(found == expected, ("QSA stage order or coverage", len(found), len(expected)))
    print("QSA stage markers", len(found), flush=True)


def receipt(server, mask, trace, expected_rows=49018):
    lines = [line for line in server.splitlines() if line.startswith("Q4QSA ")]
    if not trace:
        require(not lines, "QSA audit on timing run")
        return
    require(len(lines) == 1, ("QSA receipt count", len(lines)))
    found = re.fullmatch(
        r"Q4QSA mask=(\d+) check=(\d+) rows=(\d+) select=(\d+) attn=(\d+) direct=(\d+) "
        r"packed=(\d+) full=(\d+) retained=(\d+) pruned=(\d+) removed=(\d+) "
        r"mapped=(\d+) exact=(\d+) pv=(\d+) rel=(\S+) peak=(\S+)", lines[0])
    require(found, lines[0])
    m, check, rows, select, attn, direct, packed, full, retained = map(int, found.groups()[:9])
    pruned, removed, mapped, exact, pv = map(int, found.groups()[9:14])
    rel, peak = map(float, found.groups()[14:])
    # The two fixed payloads start fresh. In each of ten layers, cells
    # 1..2051 are direct. From 2052 through 6144 the entire selection fits
    # the 1536-block list, whatever the coarse threshold. Above 6144 a
    # narrower band can still fit. Each non-direct row needs 513+ blocks.
    direct_rows = 10 * 2051 if mask & 4 else 0
    guaranteed = 10 * (4 * 1536 - 2051)
    require(m == mask and check == int(mask != 0) and rows == expected_rows and
            select == (10 * rows if mask & 4 else 0) and attn == (10 * rows if mask & 3 else 0) and
            direct == direct_rows and direct + packed + full == select and
            513 * packed <= retained <= 1536 * packed and
            (packed >= guaranteed if mask & 8 else packed == 0), "QSA coverage")
    # Compaction must eliminate work on real rows. For 49018 cells
    # the longest causal list has 12255 blocks and keeps at least 513.
    require((0 < pruned <= packed and pruned <= removed <= (12255 - 513) * pruned)
            if mask & 8 else pruned == removed == 0, "QSA compacted work")
    groups = 2 * attn  # one group per query and KV head
    require(mapped == (10 * rows if mask else 0) and
            exact == (groups * (2 if mask & 2 else 1) if mask & 1 else 0) and
            pv == (groups if mask & 2 else 0), "QSA page and tile coverage")
    require(math.isfinite(rel) and 0 <= rel <= .003 and math.isfinite(peak) and 0 <= peak <= .006 and
            (mask & 2 or rel == peak == 0), "QSA arithmetic")
    print(lines[0], flush=True)


@dataclass(frozen=True)
class QSA(Sweep):
    mask: int

    def settings(self, trace):
        require(self.mask in ARMS.values(), "QSA mask")
        result = {"STRATA_QWEN4_PREFILL_QSA": str(self.mask)}
        if trace:
            result["STRATA_QWEN4_QSA_REPORT"] = "1"
            result["STRATA_QWEN4_QSA_CHECK"] = str(int(self.mask != 0))
        return result

    def validate(self, server, rows, cap, trace):
        super().validate(server, rows, cap, trace)
        receipt(server, self.mask, trace)
        stages(server, self.mask if trace else 0, 49018, 2048)


def gates(groups):
    require(len(groups) == len(ORDERS), "incomplete repetitions")
    outcome = {}
    for pair in PAIRS:
        passed = []
        for pos in (0, 1):
            for field in ("prompt_ms", "ttft_s"):
                a, b = ([g[k][pos][field] for g in groups] for k in pair)
                require(all(x > 0 and math.isfinite(x) for x in a + b), field)
                wins = sum(x < y for x, y in zip(b, a, strict=True))
                ratio = statistics.median(b) / statistics.median(a)
                print(pair, pos, field, "ratio", ratio, "wins", wins)
                passed.append(wins >= 3 and ratio < 1)
        outcome[pair] = all(passed)
    return outcome


def main():
    require(len(sys.argv) == 2 and sys.argv[1] in ("narrow-code", "short", "audit", "timing", "code", "prose", "exact-short", "exact-code", "exact-prose"), "choose audit or timing")
    require(digest(Path(sys.executable)) == PYTHON, "pinned Python")
    revision = git("rev-parse", "HEAD")
    action = sys.argv[1].removeprefix("exact-")
    exact = action != sys.argv[1]
    if action == "narrow-code":
        from service import qsa_generation
        return qsa_generation("code", revision, exact=True, narrow=True)
    if action in ("code", "prose"):
        from service import qsa_generation
        return qsa_generation(action, revision, exact)
    audit = sys.argv[1] == "audit"
    root = Path(tempfile.mkdtemp(prefix="strata-q4-qsa-" + sys.argv[1] + "-"))
    print(root, flush=True)
    if action == "short":
        payloads = set()
        for arm in ("BEI" if exact else "BCD"):
            folder = root / arm
            folder.mkdir(mode=0o700)
            mask = ARMS[arm]
            row, = service(folder, revision, "layer", "q4", qsa_mask=mask)
            require(row["read_tokens"] == row["prompt_tokens"] == 4889 and not row["reused_tokens"],
                    "short QSA workload")
            payloads.add(row["request_sha256"])
            require(len(payloads) == 1 and None not in payloads, "short request changed")
            server = (folder / "q4-layer/server.log").read_text(errors="replace")
            receipt(server, mask, True, 4888)
            stages(server, mask, 4888, 2048)
            print("short QSA", arm, row["request_sha256"], flush=True)
        return
    receipts, groups = {}, []
    for index, order in enumerate(("".join(ARMS),) if audit else ORDERS):
        group = {}
        for arm in order:
            label = f"{index}-{arm}"
            config = QSA(65536, 40960, 0, ARMS[arm])
            rows = process(root, revision, label, "Q", "prefill", 53248, audit, sweep=config)
            require(len(rows) == (1 if audit else 2), "QSA matched request count")
            for pos, row in enumerate(rows):
                entry = row["request_sha256"], row["read_tokens"], row["sweep"]
                require(receipts.setdefault(pos, entry) == entry, "changed request or placement")
                print(label, pos, entry, row["prompt_ms"], row["ttft_s"], flush=True)
            group[arm] = rows
        groups.append(group)
    if not audit:
        result = gates(groups)
        print("QSA comparisons", result,
              "eligible for follow-up", eligible(result))


if __name__ == "__main__":
    main()
