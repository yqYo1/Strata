"""Predict cold row-v1 and row-lut-v1 profiles and audit measured PP loans."""
from bisect import bisect_right
from itertools import accumulate, groupby
import hashlib
import struct

RANK_SHA = "0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628"
MAX_SLOT = 1939456
TOTAL = 19524485120


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def stride(layer, mixed=False):
    if mixed and 16 <= layer < 32:
        return 1873920
    return 1677312 if layer < 5 else MAX_SLOT


class ColdProfile:
    """Predict cold placement. Replay exchanges with the published owner IDs."""

    def __init__(self, path, *, mixed=False):
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == RANK_SHA, "STRP source")
        require(struct.unpack_from("<4s5I", data) == (b"STRP", 1, 40, 256, 10240, 10240),
                "STRP geometry")
        self.ranks = list(struct.iter_unpack("<HH", data[24:24+40960]))
        require(set(self.ranks) == {(l, e) for l in range(40) for e in range(256)}, "STRP pairs")
        self.total = 19256049664 if mixed else TOTAL
        self.sizes = [stride(l, mixed) for l in range(40)]
        self.offset = list(accumulate((self.sizes[l] for l, _ in self.ranks), initial=0))
        require(self.offset[-1] == self.total, "overlay extent")

    def slots(self, budget):
        # The cap is in maximum-sized blobs. Confirm actual admission separately.
        require(0 < budget <= len(self.ranks), "budget")
        return bisect_right(self.offset, budget*MAX_SLOT)-1

    def plan(self, slots, need, *, bridge=True, owners=None):
        require(0 < slots <= len(self.ranks) and 0 < need <= self.offset[slots], "loan extent")
        first = bisect_right(self.offset, self.offset[slots]-need)-1
        require(first >= 128 and (slots-first)*100 <= 85*slots, "conservative lend cap")
        if owners is None:
            kept = set(self.ranks[:first])
        else:
            require(len(owners) == len(set(owners)) == slots, "published owner count")
            require(all(0 <= e < 10240 and self.sizes[e//256] == self.offset[i+1]-self.offset[i]
                        for i, e in enumerate(owners)), "published owner stride")
            kept = {divmod(e, 256) for e in owners[:first]}
        runs = peak = added = 0
        for layer in range(40):
            lengths = [(resident, sum(1 for _ in part)) for resident, part in
                       groupby((layer, e) in kept for e in range(256))]
            # Only interior resident islands join two missed intervals.
            inner = sorted(n for present, n in lengths[1:-1] if present)
            spans = sum(not present for present, _ in lengths)
            merge = max(0, spans-19) if bridge else 0
            require(len(inner) == max(0, spans-1), "island count")
            added += self.sizes[layer]*sum(inner[:merge])
            runs += spans-merge
            peak = max(peak, spans-merge)
        return dict(first=first, loan=slots-first, capacity=self.offset[slots]-self.offset[first],
                    runs=runs, peak=peak, extra=added, sent=self.total-self.offset[first]+added)

    def audit(self, budget, boundary, reports, spans, traffic):
        """Check one cold PP segment against actual cache, bridge and sweep reports."""
        first, end, slots, capacity, need = boundary
        require(end == slots == self.slots(budget), "cache admission")
        expected = self.plan(slots, need)
        require((first, capacity) == (expected["first"], expected["capacity"]), "workspace")
        require(len(reports) == len(spans) == len(traffic) > 0, "window reports")
        for bridge, arena, transfer in zip(reports, spans, traffic):
            require(bridge == (1, expected["extra"]), "bridge bytes")
            require(arena == (1, expected["runs"], expected["peak"]), "direct intervals")
            require(transfer == (expected["sent"], self.total-expected["sent"]), "expert traffic")
        return expected


def audit_http(path, budget, bridge, data, runs, *, chunk=2048):
    import re
    profile = ColdProfile(path)

    def records(pattern):
        return [tuple(map(int, row)) for row in re.findall(pattern, data, re.M)]

    audit_admission(profile, budget, data)
    boundary, = records(rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$")
    reports = records(rb"^ROWBRIDGE (\d+) (\d+)$")
    traffic = records(rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=\d+ valid=1$")
    (actual_chunk, *refill_fields), = records(
        rb"^Q4 prefill calls=1 begin=0 count=32765 route=layer width=16384 "
        rb"chunk=(\d+) slots=(\d+) capacity=(\d+) refilled=(\d+)$")
    require(actual_chunk==chunk, "HTTP subchunk")
    refill = tuple(refill_fields)
    print("cold", budget, boundary, reports, traffic, refill, flush=True)
    require(len(runs) == 2, "two cold windows")
    if not bridge:
        require(not reports and budget == 1420, "original control")
        # This executable has no bridge. Its predicted extra must be zero.
        reports = [(1, 0)] * len(runs)
    spans = [tuple(map(int, r)) for r in runs]
    plan = profile.audit(budget, boundary, reports, spans, traffic)
    require(refill == (plan["loan"], plan["capacity"], plan["loan"]), "refill")
    return plan["sent"]


def screen():
    import fcntl
    from pathlib import Path
    import subprocess
    import sys
    source = Path(__file__).resolve()
    root = source.parents[3]
    rev, = sys.argv[1:]
    require(sys.flags.isolated and sys.dont_write_bytecode, "Python isolation")
    def git(*args):
        return subprocess.check_output(["git", *args],cwd=root,timeout=20)
    for ref in ("HEAD","@{u}"):
        require(git("rev-parse",ref).decode().strip() == rev,"revision")
    require(git("show",f"{rev}:{source.relative_to(root)}") == source.read_bytes(),"controller")
    home = Path.home()
    lock = home/".local/state/strata-sycl/post-reboot-tuning-20261007/owned-v0141-measurement.lock"
    ranks = home/"ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel/terminal/data/qwen4_strp_ranks.bin"
    with lock.open("r") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
        profile = ColdProfile(ranks)
        # 8192: actual loan report. 16384: derive the workspace increment
        # from the FP32 bank size and check against measured sweep bytes.
        need = 1766099968
        ref = profile.audit(1420,(516,1442,1442,1766313984,need),
                            [(1,0)],[(1,529,19)],[(18537357312,987127808)])
        require(ref["loan"] == 926, "W8192")
        wide = need+8192*45136
        pred = profile.plan(1442,wide)
        require((pred["first"],pred["runs"],pred["peak"],pred["sent"]) ==
                (322,351,17,18908631040), "W16384")
        for first,runs,extra in ((612,607,19394560),(769,695,104730624),(842,726,158511104)):
            point = profile.plan(1442, profile.offset[1442]-profile.offset[first])
            require((point["first"],point["runs"],point["extra"]) == (first,runs,extra),
                    "bridge regression")
        for budget in (1420,1664,1792,1920,1984,2048,2112,2176):
            slots=profile.slots(budget)
            delta=profile.offset[slots]-profile.offset[1442]
            print(budget,slots,delta,2254-(delta+1048575)//1048576,profile.plan(slots,wide))


def audit_admission(profile, budget, data):
    import re
    slots = profile.slots(budget)
    filled, = re.findall(rb"pre-filled (\d+) of (\d+) slots from the profile", data)
    free, = re.findall(rb"(\d+) MiB of VRAM free with everything loaded", data)
    print("session admission", budget, slots, filled, int(free), flush=True)
    require(tuple(map(int, filled)) == (slots, slots) and int(free) >= 1152, "session admission")


def audit_session(budget, bridge, data, runs):
    """Owners change between requests. Only check aggregate conservation here."""
    import re
    reports = re.findall(rb"^ROWBRIDGE (\d+) (\d+)$", data, re.M)
    traffic = re.findall(rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=\d+ valid=1$", data, re.M)
    loans = re.findall(rb"^Q4 prefill calls=(\d+) .* slots=(\d+) capacity=\d+ refilled=(\d+)$", data, re.M)
    require(len(traffic) == len(runs) and len(reports) == (len(runs) if bridge else 0), "sweep coverage")
    passes = re.findall(rb"^strata serve: prompt ", data, re.M)
    require(len(loans) == len(passes) > 0, "missing plan")
    # slots is counted per layer-major segment, including reused loans.
    # refilled omits internal refill_one calls during layout changes.
    for calls, lent, returned in loans:
        c, a, b = map(int, (calls, lent, returned))
        require((a == b == 0) if not c else (0 < b <= a and (c > 1 or a == b)), "loan balance")
    print("multi-segment plans", [x for x in loans if int(x[0]) > 1], flush=True)
    require(bool(runs) == any(int(a) for _,a,_ in loans), "missing sweep or workspace")
    require(all(int(sent)+int(reused) == TOTAL for sent,reused in traffic), "transfer balance")
    if bridge:
        for (eligible, extra), (on, _, peak), (sent, _) in zip(reports, runs, traffic):
            require(eligible == on == b"1" and int(peak) <= 19 and int(extra) <= int(sent), "bridge route")
    print("session sweeps", budget, len(traffic), sum(int(s) for s,_ in traffic),
          sum(int(x) for _,x in reports), sum(int(s) for _,s,_ in loans), flush=True)


if __name__ == "__main__":
    screen()
