"""Score causal teacher-forced logits by document, using the two full trunk references."""

import hashlib
import json
import os
import re
import resource
import time
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unbound_quant"), str(HERE.parents[2] / "tools")]
import teacher
import verify_full as v
from verify_full import verify


def intervals(data, reference, candidate="layer"):
    # One shared resampling plan. The four labels in a document travel together.
    rng = torch.Generator().manual_seed(224814)
    selected = torch.cat([torch.randint(10, (10000, 10), generator=rng) + 10 * i for i in range(3)], 1)

    def metrics(name):
        rows = data[name][selected].view(10000, 120, 5)
        kl, js, top1, top5, nll = rows.mean(1).T
        return torch.stack([kl, rows[:, :, 0].quantile(0.95, dim=1), js, nll.exp(), top1, top5])

    baseline, layer = metrics(reference), metrics(candidate)
    verify(torch.all(baseline[:4] > 0), "undefined ratio")
    comparison = torch.cat([layer[:4] / baseline[:4], layer[4:] - baseline[4:]])
    names = ("kl_ratio", "kl95_ratio", "js_ratio", "ppl_ratio", "top1_gap", "top5_gap")
    limits = comparison.quantile(torch.tensor([0.025, 0.975], dtype=torch.float64), dim=1).T
    return dict(zip(names, limits.tolist(), strict=True))


def unpack(raw):
    wire, index, blob = raw.split(b"\n", 2)
    verify(hashlib.sha256(wire).hexdigest() == os.environ["ROW_INPUT_SHA"], "fixture")
    docs = json.loads(wire)
    verify(
        len(docs) == 30
        and len(set(c["source"] for c in docs)) == 30
        and [c["domain"] for c in docs] == [d for d in ("ja", "en", "py") for _ in range(10)],
        "document layout",
    )
    ledger = json.loads(index)
    verify(len(ledger) == 60 and len(blob) == 240 * 248320 * 4, "packet size")
    for arm in range(2):
        for i, doc in enumerate(docs):
            key = 30 * arm + i
            marks = []
            for j, target in enumerate(doc["labels"]):
                prefix = doc["ids"] + doc["labels"][:j]
                encoded = json.dumps(prefix, separators=(",", ":")).encode()
                offset = (key * 4 + j) * 248320 * 4
                row = blob[offset : offset + 248320 * 4]
                marks.append(
                    [
                        hashlib.sha256(encoded).hexdigest(),
                        len(prefix) - 1,
                        target,
                        hashlib.sha256(row).hexdigest(),
                    ]
                )
            expected = [arm, i, marks]
            if os.environ.get("ROW_CHECK_PATHS") == "1":
                start = doc["resume"]
                end = start + doc["span"]
                paths = [[start, end, "layer" if arm else "verify"],
                         [end, len(doc["ids"]) - 1, "verify"]]
                expected.append([paths, arm, 1024 if arm else 0])
            verify(ledger[key] == expected, ("row alignment and dispatch", arm, i))
    native = torch.frombuffer(bytearray(blob), dtype=torch.float32).view(2, 30, 4, 248320)
    verify(torch.isfinite(native).all(), "native values")
    return wire, docs, native


def fixed_reference(pairs):
    # Private transient reference for the subsequent matched physical
    # weight replay. Only the four evaluated positions are retained.
    import tempfile

    raw = torch.stack([torch.stack(pair) for pair in pairs[:30]])
    verify(raw.dtype == torch.float32 and raw.shape == (30, 2, 4, 248320)
           and torch.isfinite(raw).all(), "reference rows")
    data = raw.contiguous().numpy().tobytes()
    verify(len(data) == 238387200, "reference storage")
    checksum = hashlib.sha256(data).hexdigest()
    folder = Path(tempfile.mkdtemp(prefix="strata-short-reference-"))
    path = folder / (checksum + ".f32")
    with path.open("xb") as output:
        verify(output.write(data) == len(data), "reference write")
    path.chmod(0o400)
    verify(v.digest(path) == checksum, "reference readback")
    print("paired reference", sys.argv[1], os.environ["ROW_INPUT_SHA"], len(data), path, flush=True)


def score():
    teacher.v = v
    teacher.guard()
    for name in ("suffix_score.py", "suffix_trial.py", "suffix_cases.py", "suffix_experts.py"):
        import subprocess

        path = HERE / name
        verify(
            subprocess.check_output(
                ["git", "show", sys.argv[1] + ":" + str(path.relative_to(v.REPO))], cwd=v.REPO
            )
            == path.read_bytes(),
            path,
        )
    raw = sys.stdin.buffer.read()
    crossed = "ROW_BYTE_SHA" in os.environ
    if crossed:
        size = int(os.environ["ROW_ANCHOR_LENGTH"])
        verify(0 < size < len(raw), "anchor extent")
        raw, extra = raw[:size], raw[size:]
    verify(hashlib.sha256(raw).hexdigest() == os.environ["ROW_PACKET_SHA"], "alignment")
    if os.environ.get("ROW_CHECK_PATHS") == "1":
        verify(os.environ["ROW_PACKET_SHA"] == "096c5a183867386fb20cfcbd2acb3e46d354c4f2488960f64c050aaf3902bafe",
               "same native scores and launch evidence as the interrupted comparison")
    wire, docs, native = unpack(raw)
    del raw
    if crossed:
        verify(os.environ["ROW_CHECK_PATHS"] == "1" and
               hashlib.sha256(extra).hexdigest() == os.environ["ROW_BYTE_SHA"], "INT8 packet")
        token_wire, _, byte = unpack(extra)
        verify(token_wire == wire, "KV corpus mismatch")
        native = torch.cat((native, byte), dim=0)
        del extra, byte

    # Exclude the fourth label from the decoder input. Position n-1 predicts
    # the first label, position n+2 predicts the last after three forced IDs.
    cases = []
    for c in docs:
        n = len(c["ids"])
        verify(len(c["labels"]) == 4 and 1025 <= c["span"] <= 2048 and c["span"] < n <= 2304, "document")
        tokens = torch.tensor(c["ids"] + c["labels"][:-1]).view(1, -1)
        cases.append((tokens, tuple(range(n - 1, n + 3)), c["path"]))

    # Test future-only mutations for each causal row, on both references.
    # For the last row there is no further input, so compare two equally
    # extended copies. A shape change itself can change reduction order.
    probes = []
    for idx in (1, 15, 29):
        tokens, rows, name = cases[idx]
        for j, row in enumerate(rows):
            src, base = idx, tokens
            if j == 3:
                src = len(cases)
                base = torch.cat([tokens, torch.tensor([[1729]])], dim=1)
                cases.append((base, rows, name + "-sentinel"))
            other = base.clone()
            other[:, row + 1 :] = (base[:, row + 1 :] + 37) % 248000
            verify(not torch.equal(base, other), "future perturbation missing")
            probes.append((idx, j, src, len(cases)))
            cases.append((other, rows, name + "-future-" + str(j)))

    started = time.monotonic()
    complete = []

    def progress(stage):
        available = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(
            "reference",
            stage,
            "wall",
            round(time.monotonic() - started, 3),
            "process",
            round(time.process_time(), 3),
            "available KiB",
            available,
            "peak KiB",
            peak,
            flush=True,
        )
        verify(available >= 8 * 1024**2, ("reference memory pressure", stage))

    class Observed(teacher.Weights):
        def dense(self, idx):
            verify(idx == len(complete), "reference layer order")
            progress(idx)
            complete.append(idx)
            return super().dense(idx)

    progress("start")
    stamps, cfg = teacher.references()
    verify(v.digest(Path(teacher.hf.create_compression_mask.__code__.co_filename)) ==
           "895d12a9c84700b7b1b9c85808630e412f3b4cd30421cd67d5c44d2dc591604a", "mask source")
    from suffix_experts import PrefixAudit

    audit = PrefixAudit(cases, probes)
    previous = teacher.Routed
    try:
        teacher.Routed = audit.bind()
        pairs = teacher.predict(Observed(), cfg, cases, compare_prefix=False)
    finally:
        teacher.Routed = previous
    audit.finish()
    progress("done")
    verify(complete == list(range(40)), "decoder coverage")
    teacher.finish(stamps)
    verify(len(pairs) == len(cases) == 45, "reference coverage")
    for idx, j, src, dst in probes:
        for arm in range(2):
            a, b = pairs[src][arm][: j + 1], pairs[dst][arm][: j + 1]
            delta = (a - b).abs().max().item()
            print("future check", idx, j, arm, delta, flush=True)
            verify(torch.equal(a.view(torch.int32), b.view(torch.int32)), "reference causality")

    names = ("bf16", "gguf", "verify", "layer")
    if crossed:
        names += ("byte_verify", "byte_layer")
    results = {key: [] for key in names}
    for i, c in enumerate(docs):
        truth = torch.tensor(c["labels"])
        bf, gguf = pairs[i]
        for key, current in zip(results, (bf, gguf, *native[:, i]), strict=True):
            results[key].append(measures(bf, current, truth))
        first = bf.topk(2).values
        print("native max abs", i, (native[0, i] - native[1, i]).abs().max().item(), flush=True)
        if crossed:
            print("byte deltas", i, *[(native[a, i] - native[b, i]).abs().max().item()
                                       for a, b in ((2, 3), (0, 2), (1, 3))], flush=True)
        margin = first[:, 0] - first[:, 1]
        print(
            "position",
            i,
            "margin",
            margin.tolist(),
            "predictions",
            [z.argmax(-1).tolist() for z in (bf, gguf, *native[:, i])],
            flush=True,
        )
    data = {key: torch.stack(parts) for key, parts in results.items()}
    passed = []
    for label, index in (
        ("ja", slice(0, 10)),
        ("en", slice(10, 20)),
        ("py", slice(20, 30)),
        ("all", slice(None)),
    ):
        table = {key: summarize(observed[index]) for key, observed in data.items()}
        print("quality", label, json.dumps(table), flush=True)
        verify(all(x["count"] == (120 if label == "all" else 40)
                   for x in table.values()), "quality coverage")
        for ref in ("gguf", "verify"):
            test = gates(table[ref], table["layer"])
            print("gates", label, ref, json.dumps(test), flush=True)
            if label == "all":
                verify(len(test) == 6 and table[ref]["count"] == 120, "gate coverage")
                passed.extend(test.values())
                print("paired intervals", ref, json.dumps(intervals(data, ref)), flush=True)
        if crossed:
            for a, b in (("verify", "byte_verify"), ("layer", "byte_layer"), ("gguf", "byte_verify"),
                         ("gguf", "byte_layer"), ("byte_verify", "byte_layer")):
                verdict = gates(table[a], table[b])
                verify(len(verdict) == 6, "KV metric coverage")
                print("KV quality", label, a, b, json.dumps(verdict), flush=True)
                if label == "all":
                    print("KV intervals", a, b, json.dumps(intervals(data, a, b)), flush=True)
    if crossed:
        # Reject a different failure hiding behind the same gate count.
        for arm, expected in {"gguf": (0.10323690558080141, 8.09235285738312),
                              "verify": (0.1340801254194818, 8.34135166727401),
                              "layer": (0.12135479616666402, 8.398066520629946)}.items():
            verify(abs(table[arm]["kl"] - expected[0]) < 1e-11 and
                   abs(table[arm]["ppl"] - expected[1]) < 1e-10, ("control distribution", arm))
        verify(all(gates(table["verify"], table["layer"]).values()) and
               gates(table["gguf"], table["layer"])["top5"], "prior control decisions")
    print(
        "score complete",
        sum(passed),
        len(passed),
        "peak KiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        flush=True,
    )
    if crossed:
        verify(len(passed) == 12 and sum(passed) == 7, "NVFP4 control")
        fixed_reference(pairs)
        print("diagnostic only, NVFP4 rejected, no KV adoption", flush=True)
    else:
        verify(len(passed) == 12 and all(passed), "do not advance short PP")


if __name__ == "__main__":
    v.guard()
    import torch
    import full_weights
    import full_model
    from distributions import measures, summarize, gates

    for module, names in (
        (full_weights, ("ROOT", "SHARDS", "LANG", "Weights")),
        (full_model, ("Routed", "Lookup", "hf")),
    ):
        for name in names:
            setattr(teacher, name, getattr(module, name))
    teacher.torch = torch
    torch.set_num_threads(6)
    with torch.inference_mode():
        score()
