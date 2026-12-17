"""Compare the native verifier on the unforced code workload, stopping attribution at the first different top token."""
from array import array
import hashlib
import struct
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time

from compare import CODE, process, prefix_receipt
from qsa import ARMS, receipt, stages
from quality import VOCAB, compare_logits, offsets
from screen import PYTHON, STATE, admit, digest, git, require
from service import check_routes


def inspect_rows(path, ids, vocab=VOCAB):
    rows = []
    checksum = hashlib.sha256()
    deadline = time.monotonic() + 600
    with path.open("rb") as f:
        for offset, width, lane in ids:
            require(time.monotonic() < deadline, "row inspection deadline")
            f.seek(offset)
            data = f.read(4 * vocab)
            require(len(data) == 4 * vocab, "row length")
            values = array("f", data)
            require(all(map(math.isfinite, values)), "nonfinite verifier row")
            top = values.index(max(values))
            checksum.update(data)
            rows.append((hashlib.sha256(data).digest(), top, width, lane, offset))
    return rows, checksum.hexdigest()


def difference(a, b, vocab=VOCAB):
    ref, trial = a[1], b[1]
    result = {"rows": [len(ref), len(trial)]}
    with a[0].open("rb") as x, b[0].open("rb") as y:
        for i, (r, t) in enumerate(zip(ref, trial)):
            if r[2:4] != t[2:4]:
                result.setdefault("shape", [i, r[2:4], t[2:4]])
            if r[0] == t[0]:
                continue
            if "logits" not in result or r[1] != t[1]:
                x.seek(r[4])
                y.seek(t[4])
                u, v = (array("f", f.read(4 * vocab)) for f in (x, y))
                metric = compare_logits(u, v, r[1])
                item = [i, r[2:4], t[2:4], r[1], t[1], metric[0], metric[1],
                        max(abs(m-n) for m, n in zip(u, v, strict=True)), u[r[1]]-u[t[1]], v[t[1]]-v[r[1]]]
                result.setdefault("logits", item)
                if r[1] != t[1]:
                    result["argmax"] = item
                    break
    return result


def layer_inputs(path, widths):
    # Only x and routed IDs are valid on every layer with full doorbell
    # publication. Host weight and miss buffers can contain unused rows.
    lines = path.read_text().splitlines()
    require(len(lines) >= 40 * len(widths), "missing layer inputs")
    result = []
    for i, line in enumerate(lines[-40 * len(widths):]):
        window, layer, width, x, ids, _, _ = line.split()
        if not i:
            start = int(window)
        require((int(window), int(layer), int(width)) ==
                (start + i // 40, i % 40, widths[i // 40]), "layer sequence")
        require(len(x) == len(ids) == 16, "layer hashes")
        result.append((int(width), int(x, 16), int(ids, 16)))
    return result


def first_layer(a, b):
    result = {}
    for i, (u, v) in enumerate(zip(a, b)):
        if u[0] != v[0]:
            result["width"] = divmod(i, 40)
            break
        for k, name in ((1, "activation"), (2, "ids")):
            if u[k] != v[k]:
                result.setdefault(name, divmod(i, 40))
        if len(result) == 2:
            break
    return result


def replay_cache(swaps, size):
    # One scratch entry per evicted blob, FIFO. A hit consumes its
    # entry before the next eviction is inserted. Count requested bytes.
    from collections import OrderedDict
    saved = extra = hits = 0
    cache = OrderedDict()
    for l, incoming, outgoing, slot, length in swaps:
        hit = cache.pop((l, incoming), None)
        if hit is not None:
            require(hit == length, "incompatible hit")
            hits += 1
            saved += length
        require((l, outgoing) not in cache, "resident in victim cache")
        if len(cache) == size:
            cache.popitem(last=False)
        cache[l, outgoing] = length
        extra += length
    return hits, saved, extra + saved


def routed_experts(server, path, cap, widths):
    routes, batches = [], []
    left = 0
    for line in server.splitlines():
        if line.startswith("Q4 routes "):
            _, _, layer, width, *fields = line.split()
            items = tuple(int(x, 16) for x in fields)
            require(int(layer) == len(routes) % 40 and 1 <= int(width) <= 8 and
                    len(items) == int(width) * 8 and max(items) < 512, "bad dispatch")
            routes.append(items)
        elif line.startswith("Q4 swaps "):
            require(left == 0, "incomplete exchange")
            left = int(line.split()[-1])
            require(0 <= left <= cap, "excess swaps")
            batches.append([])
        elif line.startswith("Q4 swap "):
            l, incoming, outgoing, slot, length = map(int, line.split()[2:])
            require(left > 0 and 0 <= l < 40 and 0 <= slot < 2244 and
                    0 <= incoming < 256 and 0 <= outgoing < 256 and incoming != outgoing and
                    length in (1769472, 2039808, 2818048, 3088384, 3342336), "bad swap")
            batches[-1].append((l, incoming, outgoing, slot, length))
            left -= 1
    require(not left and len(batches) == (9 + len(widths)) // 4 and
            len(routes) == (15 + len(widths)) * 40, "incomplete route records")
    hashes = path.read_text().splitlines()
    for row, line in zip(routes, hashes, strict=True):
        h = 1469598103934665603
        for b in struct.pack("<" + "I" * len(row), *(v & 255 for v in row)):
            h = ((h ^ b) * 1099511628211) & ((1 << 64) - 1)
        require(h == int(line.split()[4], 16), "route ID hash")
    current = routes[15*40:]
    require([len(x)//8 for x in current] == [w for w in widths for _ in range(40)], "route widths")
    resident = sum(v >> 8 for row in current for v in row)
    require(resident == (493345 if cap == 96 else 469728), "route hit count")
    # The two preceding calibration exchanges are outside the code request.
    # The last code exchange may finish after generation. Count submissions.
    swaps = [s for group in batches[2:] for s in group]
    for w, l in ((10, 0), (15, 9)):
        print("assignment", cap, w, l, [(v & 255, v >> 8) for v in routes[40*w+l]], flush=True)
    print("traffic", cap, len(swaps), sum(s[-1] for s in swaps),
          [(size, replay_cache(swaps, size)) for size in (32, 64, 128, 160)], flush=True)
    return routes, batches


def down_cache(routes, layout):
    """Trace one immutable down matrix per CPU job in first occurrence order."""
    from collections import Counter, OrderedDict
    keys = []
    multi = 0
    for i, row in enumerate(routes):
        layer = i % 40
        if layout[layer][1] != 12:
            continue
        counts = Counter(v for v in row if v < 256)
        keys.extend((layer, v) for v in counts)
        multi += sum(n > 1 for n in counts.values())
    freq = Counter(keys)
    print("down jobs/multi/distinct", len(keys), multi, len(freq))
    for r in (1, 4, 8, 16, 32, 64):
        eligible = [n for n in freq.values() if n >= r]
        print("down uses", r, len(eligible), sum(eligible))
    for size in (128, 256, 512, 1024, 2048, 4096, 6144, 8192):
        cache = OrderedDict()
        fills = 0
        for key in keys:
            if key in cache:
                cache.move_to_end(key)
            else:
                if len(cache) == size:
                    cache.popitem(last=False)
                cache[key] = None
                fills += 1
        require(len(freq) <= fills <= len(keys) and (size < len(freq) or fills == len(freq)),
                "invalid LRU count")
        print("down LRU", size, fills, round(len(keys)/fills, 3), flush=True)


def weight_budget(routes, batches, layout):
    # Count one blob per distinct expert per layer-window, independently
    # of how the device tiles a group and whether it hits hardware caches.
    current = routes[15*40:]
    require(len(current) == 271*40 and len(batches) == 70, "budget extent")
    stats = [[0]*6 for _ in layout]
    live, closed = {}, []
    for i, row in enumerate(current):
        layer, window = i % 40, i // 40
        if layer == 0 and (window + 9) % 4 == 0:
            for l, incoming, outgoing, slot, size in batches[(window + 9)//4 - 1]:
                require(size == layout[l][2] and (l, incoming) not in live, "admission")
                old = live.pop((l, outgoing), None)
                if old is not None:
                    require(old[0] == slot, "eviction slot")
                    closed.append(old)
                live[l, incoming] = [slot, size, 0]
        require(len(set(x & 255 for x in row)) == len(set(row)), "split expert")
        for v in row:
            stats[layer][3*(v >> 8)] += 1
        for v in set(row):
            k = 3*(v >> 8)
            stats[layer][k+1] += 1
            stats[layer][k+2] += layout[layer][2]
            active = live.get((layer, v & 255))
            if active is not None:
                require(k == 3, "admitted expert missed")
                active[2] += 1
    sums = list(map(sum, zip(*stats)))
    require(sums[0] == 149215 and sums[3] == 493345 and
            round(sums[1]/(271*40), 2) == 11.65 and len(closed)+len(live) == 5626,
            ("weight counts", sums))
    for l, row in enumerate(stats):
        print("layer", l, *layout[l], *row)
    down_cache(current, layout)
    print("total", *sums)
    for name, group in (("evicted", closed), ("remaining", list(live.values()))):
        unused = [size for _, size, uses in group if not uses]
        print(name, len(group), sum(r[1] for r in group), len(unused), sum(unused), flush=True)


def main():
    require(sys.argv[1:] in (["audit"], ["capture"], ["placement"], ["weights"], ["handoff"], ["prefix"], ["drift"], ["early"]) and sys.byteorder == "little"
            and digest(Path(sys.executable)) == PYTHON, "natural code diagnostic")
    audit = sys.argv[1] == "audit"
    rev = git("rev-parse", "HEAD")
    require(git("rev-parse", "@{u}") == rev, "unpushed controller")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-natural-"))
    print(root, flush=True)
    records, requests = {}, set()
    weights = sys.argv[1] == "weights"
    drift = sys.argv[1] == "drift"
    early = sys.argv[1] == "early"
    prefix = early or sys.argv[1] == "prefix"
    handoff = prefix or sys.argv[1] == "handoff"
    placement = handoff or weights or sys.argv[1] == "placement"
    if weights:
        from intervals import expert_pack
        layout = expert_pack()
    layers, traces = {}, {}
    order = (0, 5, 4, 2, 3, 1) if early else (0, 3, 3, 0) if drift else (0, 3, 1, 2)
    for i, arm in enumerate("A"*len(order) if prefix or drift else "AE" if handoff else "A" if weights else "AAAA" if placement else "ABEI" if audit else "AIIA"):
        cap = 96 if handoff else (96, 64, 64, 96)[i] if placement else None
        label = f"{i}-{arm}"
        folder = root / label
        require(shutil.disk_usage(root).free > 8 << 30, "disk budget")
        (folder / "session").mkdir(parents=True, mode=0o700)
        path = folder / "session/logits"
        mask = ARMS[arm]
        mode = order[i] if prefix or drift else None
        row, = process(folder, rev, label, "Q", "code", service_mask=mask, capture=(path, audit), swaps=cap,
                       prefix=mode, timing=drift, exchange=drift)
        server = (folder / label / "server.log").read_text(errors="replace")
        requests.add((row["request_sha256"], check_routes(server, [row], "code")))
        count = row["generated_tokens"]
        print("code", label, row["request_sha256"], row["output_sha256"], row["reasoning_sha256"],
              count, row["drafts_accepted"], row["drafts_offered"], flush=True)
        require(len(requests) == 1 and row["read_tokens"] == 33184 and row["output_sha256"] == CODE,
                "code request or answer")
        receipt(server, mask, audit, 33183)
        stages(server, mask if audit else 0, 33183, 2048)
        require(path.is_file() and not path.is_symlink(), "capture file")
        raw = digest(path)
        ids = offsets(path, row, count=count, natural=True)
        entries, sha = inspect_rows(path, ids)
        records[label] = path, entries, raw
        require(entries[-1][1] == 248046 and all(t[1] != 248046 for t in entries[:-1]), "EOS position")
        windows = sum(lane == 0 for _, _, lane in ids)
        print("rows", label, sha, entries[-1][1], windows,
              row["drafts_accepted"] - (count - windows), ids[-1][1:], flush=True)
        if drift:
            require(server.count("Q4 decode exchange slots=") == 5 and
                    f"strata decode timing: {windows} windows," in server, "diagnostic clocks")
            print("drift", label, mode, sha, flush=True)
        if placement:
            expected = {
                96: (1949, 1680, 1737, 271, "7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff"),
                64: (1930, 1671, 1719, 261, "e6ee8a509d9762c6031c8b14f15b1099c9770fc9288f686247b760c831d6b808"),
            }
            require((count, row["drafts_accepted"], row["drafts_offered"], windows,
                     row["reasoning_sha256"]) == expected[cap], "capture changed generation")
            widths = [width for _, width, lane in ids if lane == 0]
            layers[label] = layer_inputs(path.parent / "layers", widths)
            observed = routed_experts(server, path.parent / "layers", cap, widths)
            if prefix:
                require(hashlib.sha256(json.dumps(layers[label]).encode()).hexdigest() ==
                        "3a6ce433f39dd2aca6f99705d688d85aa8a42b2866d52bb24d1ee1227f9bf65e", "G18 layer inputs")
                if mode in (3, 5):
                    mixed = sum(any(x[0] < 8 for x in group) and any(x[0] >= 8 for x in group)
                                for group in observed[1][2:-1])
                    require(prefix_receipt(server, mode, False) == mixed, "mixed code transfers")
            if handoff:
                print("handoff", label, hashlib.sha256(json.dumps(layers[label]).encode()).hexdigest(), sha, flush=True)
                require(sha == "793f7c781d44e2e33bbc32ca0c6658fa117c4a1b22f5e38bf34fe34705eee8ac"
                        and layers[label] == layers["0-A"], "changed verifier inputs or logits")
            if weights:
                require(sha == "793f7c781d44e2e33bbc32ca0c6658fa117c4a1b22f5e38bf34fe34705eee8ac"
                        and layout == expert_pack(), "baseline logits or layout")
                weight_budget(*observed, layout)
            require(observed == traces.setdefault(cap, observed), "route repeatability")
            print("layer inputs", label, cap, len(layers[label]), flush=True)
            for prev in list(layers)[:-1]:
                print("first layer", prev, label, first_layer(layers[prev], layers[label]), flush=True)
        for prev in list(records)[:-1]:
            print("difference", prev, label, json.dumps(difference(records[prev], records[label])), flush=True)
    for path, _, raw in records.values():
        require(digest(path) == raw, "changed capture")
    require(git("rev-parse", "HEAD") == rev, "changed revision")
    admit(STATE)


if __name__ == "__main__":
    main()
