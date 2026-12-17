"""Compare the native verifier on the unforced code workload, stopping attribution at the first different top token."""
from array import array
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time

from compare import CODE, process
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


def main():
    require(sys.argv[1:] in (["audit"], ["capture"], ["placement"]) and sys.byteorder == "little"
            and digest(Path(sys.executable)) == PYTHON, "natural code diagnostic")
    audit = sys.argv[1] == "audit"
    rev = git("rev-parse", "HEAD")
    require(git("rev-parse", "@{u}") == rev, "unpushed controller")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-natural-"))
    print(root, flush=True)
    records, requests = {}, set()
    placement = sys.argv[1] == "placement"
    layers = {}
    for i, arm in enumerate("AAAA" if placement else "ABEI" if audit else "AIIA"):
        cap = (96, 64, 64, 96)[i] if placement else None
        label = f"{i}-{arm}"
        folder = root / label
        require(shutil.disk_usage(root).free > 8 << 30, "disk budget")
        (folder / "session").mkdir(parents=True, mode=0o700)
        path = folder / "session/logits"
        mask = ARMS[arm]
        row, = process(folder, rev, label, "Q", "code", service_mask=mask, capture=(path, audit), swaps=cap)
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
        if placement:
            expected = {
                96: (1949, 1680, 1737, 271, "7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff"),
                64: (1930, 1671, 1719, 261, "e6ee8a509d9762c6031c8b14f15b1099c9770fc9288f686247b760c831d6b808"),
            }
            require((count, row["drafts_accepted"], row["drafts_offered"], windows,
                     row["reasoning_sha256"]) == expected[cap], "capture changed generation")
            widths = [width for _, width, lane in ids if lane == 0]
            layers[label] = layer_inputs(path.parent / "layers", widths)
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
