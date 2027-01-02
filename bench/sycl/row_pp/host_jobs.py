"""Collect chronological fitted TG host jobs, including split-column work."""

from collections import Counter
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import re
import signal
from struct import pack
import sys
import tempfile
import time

ENTRY = Path(__file__).resolve()
sys.path.insert(0, str(ENTRY.parent))
import rebuild_proof as ctrl
from rebuild_proof import LOCK, ROOT, check, git
from bytes_time import pp_link, public, row_long, suite
import bytes_time as linear

# Main cache counts before secondary residency (slot_price.REFERENCE).
# Subtract the original mode 1 hit census from victim_proof.BASE.
CONTROL = {
    "summary": ((269396, 211375, 221669, 419974936576), (214768, 172274, 179735, 339850602496)),
    "ja": ((239942, 195992, 203207, 385314269184), (185885, 153767, 159157, 301224196096)),
}


def verify():
    path = str(ENTRY.relative_to(ROOT))
    check(ENTRY.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + path), "route observer")
    ctrl.guard()


class Input(ctrl.Replay):
    def __init__(self, task):
        super().__init__(0, task, False, {})

    def verify(self):
        super().verify()
        verify()

    def configure(self, args, child):
        super().configure(args, child)
        check(args[0] == ctrl.work() / "strata" and child["STRATA_ROW_TG_VICTIMS"] == "1" and
              args[args.index("--prompt-cache") + 1] == "2" and
              not set(child).intersection(("STRATA_QWEN4_DECODE_ROWS", "STRATA_ROW_ROUTE_FILE",
                                           "STRATA_QWEN4_DECODE_ROUTES")), "fitted worker")
        child["STRATA_QWEN4_DECODE_ROUTES"] = "1"


def routes(data, task, rows):
    windows, _, _, extra = ctrl.proof.base.BASE[task]
    spans = re.findall(rb"^Q4 routes (\d+) (\d+)((?: [0-9a-f]{4})+)$", data, re.M)
    check(len(data) < 30 << 20 and len(spans) == data.count(b"Q4 routes ") == 80*(1+windows), "traffic")
    stream = iter(spans)
    out = bytearray()
    for turn, row in enumerate(rows):
        width = Counter()
        all_cpu = Counter()
        out.extend(pack("<III", int(task == "ja"), turn, windows))
        distribution = Counter()
        multiplicity = Counter()
        start = len(out)
        for w in range(windows+1):
            for l in range(40):
                layer, count, payload = next(stream)
                if not l:
                    t = int(count)
                    check(1 <= t <= 8 and (w or t == 3), "width")
                    if w:
                        width[t] += 1
                        out.extend(pack("<B", t))
                cells = [int(x, 16) for x in payload.split()]
                check(int(layer) == l and int(count) == t and len(cells) == t*8 and
                      max(cells) < 512 and len(set(cells)) == len({v & 255 for v in cells}) and
                      all(len(set(cells[j:j+8])) == 8 for j in range(0, len(cells), 8)), "plan")
                if not w:
                    continue
                ranks = Counter(c for c in cells if c < 256)
                passes = sum((m+1)//2 for m in ranks.values())
                all_cpu.update(entries=ranks.total(), jobs=len(ranks), passes=passes,
                               size=passes*(1677312 if l < 5 else 1939456))
                bucket = min(len(ranks), 4)
                distribution[bucket] += 1
                multiplicity.update((bucket, m) for m in ranks.values())
                out.extend(pack(f"<{8*t}H", *cells))
        _, _, hits, entries, passes, size = extra[turn]
        reference = tuple(a-b for a, b in zip(CONTROL[task][turn], (entries, hits, passes, size), strict=True))
        got = tuple(all_cpu[k] for k in ("entries", "jobs", "passes", "size"))
        print("traffic", task, turn, len(data), *[width[t] for t in range(1, 9)], *got, flush=True)
        check(sum((t-1)*n for t, n in width.items()) == row["drafts_offered"] and got == reference,
              ("CPU ownership", got, reference))
        check(len(out) - start == windows + 640*(windows + row["drafts_offered"])
              and sum(distribution.values()) == 40*windows
              and sum(multiplicity.values()) == got[1]
              and all(width[i] for i in range(1,9)), "complete width distribution")
        print("groups", task, turn, *(distribution[i] for i in range(5)), flush=True)
        for i in range(1, 5):
            print("demand", task, turn, i, *(multiplicity[i, m] for m in range(1, 9)), flush=True)
    check(next(stream, None) is None, "route tail")
    return out


def trial(_, ids, overlay, *, task, seen, blocks, bundle):
    check(overlay == public.live.packed.ORIGINAL, "row-v1")
    policy = Input(task)

    def request(proc, key, pid, model):
        rows = []
        for turn in range(2):
            time.sleep(2.2)
            begin = suite.load_counters(pid)
            try:
                r = row_long.measure(
                    public.api,
                    public.http.route,
                    check,
                    proc,
                    key,
                    pid,
                    model,
                    task,
                    qk=True,
                    blocks=blocks,
                    on_error=lambda e: policy.report_error(e, key),
                    fingerprints=seen,
                    model_id=(task, turn),
                    prior=[x["id"] for x in rows],
                )
            except Exception:
                # Pressure through the client stop, before reading the worker log.
                try:
                    suite.pressure(begin, suite.load_counters(pid))
                except Exception as err:
                    print("pressure unavailable", type(err).__name__, flush=True)
                try:
                    policy.failed_request(key)
                except Exception as err:
                    print("incomplete failure observation", type(err).__name__, flush=True)
                raise
            suite.pressure(begin, suite.load_counters(pid))
            rows.append(r)
        return rows

    def review(data, profile, rows):
        check(
            not re.search(
                rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                rb"stall report|watchdog abort|^FATAL |^ERR ",
                data,
                re.I | re.M,
            )
            and not re.search(
                rb"^(?:strata decode timing:|ROWBYTEDIFF |ROWVEDGE |ROWCAPTURE |"
                rb"ROWEDGE |ROWSLAB|ROWPRODUCT |ROWTOKENS |strata prefill: GDN_HASH )",
                data,
                re.M,
            ),
            "service status",
        )
        lengths = policy.pp_lengths
        plans, sweeps = public.prefill(data, profile, lengths[0])
        check(
            len(plans) == len(rows)
            and plans[0][:4] == (1, 32765, lengths[0], 2048)
            and plans[1] == (0,) * 7
            and tuple(n for _, n, _, _ in sweeps) == lengths,
            "unchanged PP",
        )
        policy.evidence(data)
        linear.service(data, rows, task, 0, audit=True)
        bundle.extend(routes(data, task, rows))
        print("clocks", task, *(z.decode() for z in re.findall(rb"^ROWPROCESS (.+)$", data, re.M)),
              flush=True)

    public.drive(pp_link.CAPACITY, overlay, 16384, request, review, instrument=policy)


def sample(run):
    bundle = bytearray(b"TGJ1")
    seen, blocks = {}, linear.Blocks()
    for task in ("summary", "ja"):
        check(signal.getitimer(signal.ITIMER_REAL)[0] > 2300, "deadline")
        run(public.live.packed.ORIGINAL, test=trial, task=task, seen=seen, blocks=blocks, bundle=bundle)
    check(len(seen) == len(blocks.witness) == 4 and blocks.count == 8, "two turns")
    ctrl.guard(full=True)
    verify()
    check(len(bundle) < 16 << 20, "route cap")
    path = Path(tempfile.mkdtemp(prefix="strata-row-jobs-")) / "routes"
    with path.open("xb") as target:
        target.write(bundle)
    check(path.read_bytes() == bundle, "saved assignments")
    print("assignments", path, len(bundle), sha256(bundle).hexdigest(), flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("route capture")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(6500)
        ctrl.guard(full=True)
        verify()
        public.live.main(sample)
        signal.alarm(0)
        print("assignment capture complete", flush=True)
