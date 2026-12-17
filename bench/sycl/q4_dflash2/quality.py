"""Teacher-forced native DFlash2 verifier distributions after layer-major QSA."""
from array import array
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import struct
import sys
import tempfile
import time

from compare import PRESSURE, pressure_profile, PROFILE, benchmark_path, check_inputs, check_slots, inspect, placement_profile
from screen import PYTHON, STATE, SYCL, admit, digest, git, require, run
from service import check_routes

VOCAB = 248320
COUNT = 1026
HEADER = struct.Struct("<iiiiq")


def forced():
    colors = (2438, 6105, 5983, 13358, 3565, 4022, 18016, 17676)
    for i in range(128):
        if i == 16:
            yield from (248069, 198)
        color = colors[(i * 13 + i // 7 + i * i // 11) % 8]
        yield from (1192, 220, 15+i//100, 15+i//10%10, 15+i%10, 25, color, 198)


def offsets(path, sample, vocab=VOCAB, count=COUNT, *, natural=False):
    """Commit only through the start of the next window, including its bonus predecessor."""
    records = []
    cursor = 0
    size = path.stat().st_size
    with path.open("rb") as stream:
        while cursor < size:
            magic, width, cols, index, pos = HEADER.unpack(stream.read(HEADER.size))
            require(magic == 0x53474F4C and cols == vocab and 1 <= width <= 8 and index == len(records),
                    "invalid verifier record")
            records.append((pos - sample["read_tokens"] + 1, width, stream.tell()))
            cursor = stream.seek(width * 4 * vocab, 1)
    if natural:
        # The standard benchmark can run short calibration requests before code.
        first = next((i for i, r in enumerate(records) if r[0] == 0), len(records))
        require(all(pos + width <= 0 for pos, width, _ in records[:first]), "unrelated prefix")
        records = records[first:]
    require(cursor == size and records and records[0][0] == 0, "partial or unrelated dump")
    valid = []
    for i, (start, width, offset) in enumerate(records):
        end = records[i+1][0] if i+1 < len(records) else count
        require(0 <= start < end <= count and end-start <= width, "invalid committed span")
        valid.extend((offset + k * 4 * vocab, width, k) for k in range(end-start))
    # In natural mode the serial verifier counts all matches before
    # emission stops at EOS. Only the final window can have excess.
    excess = sample["drafts_accepted"] - (count - len(records))
    unused = records[-1][0] + records[-1][1] - count
    require(len(valid) == count and 0 <= excess <= (unused if natural else 0) and
            sum(x[1]-1 for x in records) == sample["drafts_offered"], "draft or row counts")
    return valid


def distribution(row):
    require(all(map(math.isfinite, row)), "nonfinite logits")
    peak = max(row)
    weights = [math.exp(x-peak) for x in row]
    total = math.fsum(weights)
    return row.index(peak), peak + math.log(total), weights, total


def compare_logits(ref, other, token):
    ta, za, w, total = distribution(ref)
    tb, zb, v, scale = distribution(other)
    kl = math.fsum(p * (a-b) for p, a, b in zip(w, ref, other, strict=True)) / total + (zb-za)
    tv = .5 * math.fsum(abs(a/total-b/scale) for a, b in zip(w, v, strict=True))
    require(kl >= -1e-10 and 0 <= tv <= 1.000000001, "numerical metrics")
    return max(kl, 0.), tv, int(ta != tb), za-ref[token], zb-other[token], int(ta == token), int(tb == token)


def measure(ref, test):
    kl, tv, flips, base, trial, hit, other = ([] for _ in range(7))
    changed = shapes = 0
    first = None
    deadline = time.monotonic() + 900
    with ref[0].open("rb") as a, test[0].open("rb") as b:
        for i, (token, (pa, wa, ia), (pb, wb, ib)) in enumerate(zip(forced(), ref[1], test[1], strict=True)):
            require(time.monotonic() < deadline, "comparison timeout")
            a.seek(pa)
            b.seek(pb)
            x, y = a.read(VOCAB * 4), b.read(VOCAB * 4)
            require(len(x) == len(y) == VOCAB * 4, "short read")
            shapes += (wa, ia) != (wb, ib)
            if x != y:
                changed += 1
                if first is None:
                    first = (i, wa, ia, wb, ib)
            metrics = compare_logits(array("f", x), array("f", y), token)
            for col, value in zip((kl, tv, flips, base, trial, hit, other), metrics, strict=True):
                col.append(value)
    def summary(xs):
        return statistics.fmean(xs), sorted(xs)[math.ceil(.99*len(xs))-1], max(xs), xs.index(max(xs))
    return dict(kl=summary(kl), tv=summary(tv), changed=changed, first=first, shapes=shapes,
                flips=sum(flips), nll=[statistics.fmean(base), statistics.fmean(trial)],
                hits=[sum(hit), sum(other)])


def worker(root, rev, label, arm, allocation=None, observe_rows=False):
    check_inputs("fixed")
    profile = placement_profile()
    session = root / "session"
    session.mkdir()
    path = session / "logits"
    token_log = root / "targets.tsv"
    folder = root / "fixed"
    mask = "ABCD".index(arm)
    cmd = [sys.executable, "-B", SYCL / "qwen4_arc_bench.py", "fixed", folder,
           "--model", "unbound", "--kv", "nvfp4", "--engram", "ram", "--profile", "calibrated",
           "--fast-prefill", "--layer-major", "--spec", "8", "--expert-cache", "1420",
           "--suffix-draft", "0", "--runs", "1", "--dflash2", "--draft-selector", "q4", "--draft-conf", "0.6"]
    observer = {}
    if observe_rows:
        require(allocation in ("A", "B", "C") and arm == "A", "row audit scope")
        observer["STRATA_QWEN4_DECODE_ROWS"] = "1"
    if allocation:
        observer.update(STRATA_QWEN4_DECODE_ROUTES="1", STRATA_DOORBELL_CHECK="1",
                        STRATA_LAYER_HASH_FILE=str(session / "layers"))
        if allocation in ("B", "C", "D"):
            cmd[cmd.index("--expert-cache")+1] = "1548"
        if allocation == "D":
            observer["STRATA_QWEN4_PREFILL_LOAN_END"] = "2244"
        if allocation == "C":
            payload = pressure_profile(profile)
            profile = root / "pressure.strp"
            with profile.open("xb") as out:
                out.write(payload)
            require(digest(profile) == PRESSURE, "generated STRP")
            start = cmd.index("--profile")
            cmd[start:start+2] = ["--profile-path", str(profile)]
    output = run(root, rev, label, cmd, 1200,
                 lambda pid: inspect(pid, "Q", 40960, False, profile, service_mask=mask,
                                     quality=(folder / "continuation.ids", path, token_log), allocation=allocation,
                                     observe_rows=observe_rows),
                 session_limit=3 << 30, PATH=benchmark_path(), PYTHONDONTWRITEBYTECODE="1",
                 STRATA_COPY_ENGINE="0", STRATA_ESIMD_LV="2", STRATA_DF2_RING_LOG="1",
                 STRATA_QWEN4_LM_MAX_W="40960", STRATA_QWEN4_PREFILL_REPORT="1",
                 STRATA_QWEN4_LM_BALANCE="0", STRATA_QWEN4_LM_SUBCHUNK="2048",
                 STRATA_QWEN4_PREFILL_QSA=str(mask), STRATA_LOGITS_DUMP=str(path),
                 STRATA_FOLLOW_LOGPOS=str(token_log), **observer)
    server = (folder / "server.log").read_text(errors="replace")
    check_slots(server, {"B": 2447, "C": 2381, "D": 2447}.get(allocation, 2244))
    if allocation:
        free, = re.findall(r"(\d+) MiB of VRAM free with everything loaded", server)
        require(int(free) >= 1024, "reserve")
    require(digest(profile) == (PRESSURE if allocation == "C" else PROFILE) and f"profile {profile}: 10240 ranked pairs" in server and
            "prompt attention on the nvfp4 DPAS" in server and "backend failed" not in server, "dispatch")
    row, = [json.loads(s) for s in output.splitlines() if s.startswith('{"ok":')]
    require(row["ok"] and row["read_tokens"] >= 32768 and not row["reused_tokens"] and
            row["generated_tokens"] == COUNT and len(row["request_sha256"]) == 64, "fixed input")
    plan = check_routes(server, [row], "fixed")
    deadline = time.monotonic() + 600
    require(path.is_file() and not path.is_symlink(), "capture path")
    raw = digest(path)
    ids = offsets(path, row)
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for i, (line, target, (ptr, _, _)) in enumerate(zip(token_log.read_text().splitlines(), forced(), ids, strict=True)):
            require(time.monotonic() < deadline, "alignment timeout")
            pos, tgt, lp, top, top_lp, match, _, _ = line.split("\t")
            require(int(pos) == i and int(tgt) == target, "teacher forcing")
            stream.seek(ptr)
            buf = stream.read(4 * VOCAB)
            checksum.update(buf)
            logits = array("f", buf)
            best, z, _, _ = distribution(logits)
            require(int(top) == best and int(match) == (target == best) and
                    abs(float(lp) - (logits[target]-z)) < 1e-6 and
                    abs(float(top_lp) - (logits[best]-z)) < 1e-6, "verifier alignment")
    print("distribution", label, path.stat().st_size, checksum.hexdigest(), row["request_sha256"],
          row["drafts_accepted"], row["drafts_offered"], flush=True)
    if allocation:
        return (row["request_sha256"], plan[:6]), (path, ids, raw)
    return (row["request_sha256"], plan), (path, ids, raw)


def assignments(folder, ids):
    from natural import layer_inputs
    widths = [w for _, w, lane in ids if lane == 0]
    layers = layer_inputs(folder / "session/layers", widths)
    routes = []
    for line in (folder / "fixed/server.log").read_text(errors="replace").splitlines():
        if not line.startswith("Q4 routes "):
            continue
        _, _, layer, width, *fields = line.split()
        w, _, expected = layers[len(routes)]
        values = tuple(int(x, 16) for x in fields)
        require(int(layer) == len(routes) % 40 and w == int(width) and len(values) == 8*w
                and max(values) < 512, "dispatch")
        h = 1469598103934665603
        for b in struct.pack("<" + "I"*len(values), *(x & 255 for x in values)):
            h = ((h ^ b)*1099511628211) & ((1 << 64)-1)
        require(h == expected, "dispatch IDs")
        routes.append(values)
    require(len(routes) == len(layers), "missing dispatch")
    return layers, routes


def allocation_quality(root, rev):
    from natural import first_layer
    samples, traces, keys = {}, {}, set()
    for arm in "ABC":
        require(shutil.disk_usage(root).free > 8 << 30, "temporary space")
        folder = root / arm
        folder.mkdir(mode=0o700)
        key, samples[arm] = worker(folder, rev, arm, "A", allocation=arm)
        keys.add(key)
        require(len(keys) == 1, "fixed prompt or route")
        traces[arm] = assignments(folder, samples[arm][1])
        print("dispatch", arm, len(traces[arm][0]), flush=True)
    for a, b in ("AB", "BC", "AC"):
        x, u = traces[a]
        y, v = traces[b]
        print("boundary", a, b, first_layer(x, y), flush=True)
        for i, (m, n) in enumerate(zip(u, v)):
            if x[i] != y[i]:
                print("input changed before placement", a, b, divmod(i, 40), flush=True)
                break
            if m != n:
                print("placement", a, b, divmod(i, 40), x[i],
                      sorted({(p & 255, p >> 8, q >> 8) for p, q in zip(m, n, strict=True) if p != q}),
                      flush=True)
                break
        print("quality", a, b, json.dumps(measure(samples[a], samples[b])), flush=True)
    for path, _, raw in samples.values():
        require(digest(path) == raw, "capture changed")
    require(git("rev-parse", "HEAD") == rev, "revision changed")
    admit(STATE)


def loan_quality(root, rev):
    baseline = None
    for arm, first, end, size in (("B", 1444, 2447, 2127527936), ("D", 1244, 2244, 2126716928)):
        require(shutil.disk_usage(root).free > 6 << 30, "temporary space")
        folder = root / arm
        folder.mkdir(mode=0o700)
        key, sample = worker(folder, rev, arm, "A", allocation=arm)
        server = (folder / "fixed/server.log").read_text(errors="replace")
        bound, = re.findall(r"Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)", server)
        begin, stop, slots, capacity, need = map(int, bound)
        print("loan", arm, bound, flush=True)
        require((begin, stop, slots, capacity) == (first, end, 2447, size) and 0 < need <= size and
                f"slots={end-first} capacity={size} refilled={end-first}" in server,
                "loan receipt")
        layers, routes = assignments(folder, sample[1])
        sha = hashlib.sha256()
        with sample[0].open("rb") as f:
            for ptr, _, _ in sample[1]:
                f.seek(ptr)
                sha.update(f.read(4*VOCAB))
        require(sha.hexdigest() == "ff13e67522ffc0064bb8e58db68c6ec31f67d37583f04eefbeac3eb84c3e96ec",
                "G16 B drift")
        current = (key, need, sample[1:], layers, routes)
        if baseline is None:
            baseline = current
        require(current == baseline, "B/D handoff changed")
        print("matched", arm, len(layers), sample[2], flush=True)
    require(git("rev-parse", "HEAD") == rev, "changed revision")
    admit(STATE)


def row_quality(root, rev):
    from rows import snapshot, analyze
    expected = {"A": "2532546f0159f1d0090043f4f31f272d8bf5095e367694d51b31d6c4377e5e7e",
                "B": "ff13e67522ffc0064bb8e58db68c6ec31f67d37583f04eefbeac3eb84c3e96ec",
                "C": "ced4e25b8fe12903c3e2f1c2a77d9c1c51f749e84ca5ab693f44dfc24bb513a1"}
    baseline = {}
    keys = set()
    for i, arm in enumerate("ABCCBA"):
        require(shutil.disk_usage(root).free > 9 << 30, "temporary space")
        label = f"{i}{arm}"
        folder = root / label
        folder.mkdir(mode=0o700)
        key, sample = worker(folder, rev, label, "A", allocation=arm, observe_rows=True)
        keys.add(key)
        require(len(keys) == 1 and key[0] == "0d49e9d769941383f85aac04a1de064555c6649445b72a7ca094705f8b6512a4",
                "request or route changed")
        layers, routes = assignments(folder, sample[1])
        require(len(layers) == 5520, "layer count")
        sha = hashlib.sha256()
        with sample[0].open("rb") as f:
            for ptr, _, _ in sample[1]:
                f.seek(ptr)
                sha.update(f.read(4*VOCAB))
        require(sha.hexdigest() == expected[arm], "G16 distribution drift")
        capture = snapshot(folder, arm, layers, routes)
        record = capture, sample[1:], layers, routes
        if arm in baseline:
            require(baseline[arm] == record, "nondeterministic observation")
        else:
            baseline[arm] = record
        # Hold all logs and captures until the compact receipt is reviewed.
        print("verified", label, sample[2], flush=True)
        if i == 2:
            analyze({k: v[0] for k, v in baseline.items()})
    require(git("rev-parse", "HEAD") == rev, "revision changed")
    admit(STATE)


def main():
    rev = git("rev-parse", "HEAD")
    require(git("rev-parse", "@{u}") == rev and sys.byteorder == "little" and
            digest(Path(sys.executable)) == PYTHON and sys.argv[1:] in ([], ["allocation"], ["loan"], ["rows"]), "controller")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-quality-"))
    print(root, flush=True)
    if sys.argv[1:] == ["rows"]:
        return row_quality(root, rev)
    if sys.argv[1:] == ["loan"]:
        return loan_quality(root, rev)
    if sys.argv[1:]:
        return allocation_quality(root, rev)
    inputs, samples = set(), {}
    for i, arm in enumerate("ABCDCA"):
        label = f"{i}-{arm}"
        require(shutil.disk_usage(root).free > 12 << 30, "disk headroom")
        folder = root / label
        folder.mkdir(mode=0o700)
        key, sample = worker(folder, rev, label, arm)
        inputs.add(key)
        require(len(inputs) == 1, "input or route changed")
        samples[label] = sample
    for a, b in (("0-A", "5-A"), ("2-C", "4-C"), ("0-A", "1-B"), ("0-A", "2-C"),
                 ("0-A", "3-D"), ("2-C", "3-D"), ("1-B", "3-D")):
        print("quality", a, b, json.dumps(measure(samples[a], samples[b])), flush=True)
    for path, _, raw in samples.values():
        require(digest(path) == raw, "capture changed")
    require(git("rev-parse", "HEAD") == rev, "revision changed")
    admit(STATE)


if __name__ == "__main__":
    main()
