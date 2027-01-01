"""Match the frozen CPU control and vary only routed expert arithmetic."""

import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "unbound_quant"), str(HERE.parents[2] / "tools")]
import verify_full as v
from verify_full import verify

SOURCE = "8e760829872eb4669a8e0bf0bd2bf053e2bf74c8"
FIXTURE = Path("/tmp/strata-short-reference-_9c0ugsn/bc5ad199222c849b3a1c479f57b7ebd58e204fb5791167be68c8bc4458387330.f32")
WIRE = "facc7e40678cacd1020a7db8b0f27a34d9697992e270af20bc4ad02064101a4d"
ARMS = ("gguf", "weight", "a8", "ordered")


def guard():
    v.guard()
    for name in ("suffix_physical.py", "suffix_decode.py", "suffix_score.py", "suffix_experts.py",
                 "suffix_cases.py", "teacher.py", "front_physical.py"):
        path = HERE / name
        key = str(path.relative_to(v.REPO))
        verify(path.read_bytes() == subprocess.check_output(["git", "show", sys.argv[1]+":"+key],
                                                            cwd=v.REPO), key)
    subprocess.check_call(["git", "merge-base", "--is-ancestor", SOURCE, sys.argv[1]], cwd=v.REPO)
    verify(FIXTURE.is_file() and not FIXTURE.is_symlink() and FIXTURE.stat().st_size == 238387200 and
           FIXTURE.parent.stat().st_mode & 0o777 == 0o700 and FIXTURE.stat().st_mode & 0o777 == 0o400 and
           v.digest(FIXTURE) == FIXTURE.stem, "reference file")


def overlay():
    from row_recheck import OVERLAY, READY
    marker = OVERLAY / "ready.json"
    verify(v.digest(marker) == READY, "overlay identity")
    manifest = json.loads(marker.read_bytes())
    files = manifest["files"]
    verify(set(files) == {"experts.bin", "native_experts.txt", "row-signs.bin"}, "overlay contents")
    result = {marker: marker.stat()}
    for name, expected in files.items():
        path = OVERLAY / name
        result[path] = path.stat()
        verify(v.digest(path) == expected, name)
    return result


def point(stage, start):
    free = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
    print("replay", stage, round(time.monotonic() - start, 3), round(time.process_time(), 3),
          free, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
    verify(free >= 8 * 1024**2, "RAM pressure")


def evaluate():
    verify(v.digest(Path(hf.create_compression_mask.__code__.co_filename)) ==
           "895d12a9c84700b7b1b9c85808630e412f3b4cd30421cd67d5c44d2dc591604a", "mask")
    wire = sys.stdin.buffer.read((1 << 20) + 1)
    verify(0 < len(wire) <= 1 << 20 and hashlib.sha256(wire).hexdigest() == WIRE, "same corpus")
    docs = json.loads(wire)
    cases, probes = oracle.causal_cases(docs)
    verify(len(cases) == 45 and len(probes) == 12, "causality coverage")
    ref = torch.from_file(str(FIXTURE), shared=False, size=238387200//4,
                          dtype=torch.float32).reshape(30, 2, 4, 248320)
    verify(torch.isfinite(ref).all(), "nonfinite reference")
    preflight()
    validate_projections()
    start = time.monotonic()
    point("start", start)
    stamps, cfg = teacher.references()
    stamps.update(overlay())
    w = Weights()
    bank = Packed(w)
    batches = []
    for ids, _, _ in cases:
        (_, gg), kwargs = teacher.inputs(w, cfg, ids)
        batches.append(([gg.clone() for _ in ARMS], kwargs))

    # Reproduce the failed pair with the old A8 path independently
    # of the four fixed controls, including all routing decisions.
    i, row, src, dst = probes[2]
    verify((i, row, src, dst) == (1, 2, 1, 32), "causal witness indices")
    end0 = cases[src][1][row] + 1
    trace = PairTrace(end0)
    witness = (src, dst)
    original = {k: batches[k][0][2].clone() for k in witness}
    counts = [0, 0]
    for idx in range(40):
        with torch.device("meta"):
            layer = hf.Qwen4MoeTextDecoderLayer(cfg, idx)
        layer.mlp.experts = experts = Physical(w, idx, bank)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = Lookup(w)
        layer.eval()
        _, params = w.dense(idx)
        layer.load_state_dict(params, strict=True, assign=True)
        if idx <= 2:
            experts.variant = "a8"
            experts.trace = trace
            verify(tuple(original) == witness == (1, 32), "witness lifetime")
            for k in witness:
                if layer.ple is not None:
                    lookup = layer.ple.ple_embedding.ngram_embedding = Lookup(w)
                    lookup.arm = "gguf"
                original[k] = layer(original[k], **batches[k][1])
                verify(torch.isfinite(original[k]).all(), "legacy state")
            experts.trace = None
            verify(experts.counts.pop("a8") == 2 and trace.a is None, "legacy visits")
            experts.verified.clear()
            a, b = (bits(original[k][:, :end0]) for k in witness)
            same = torch.equal(a, b)
            print("legacy hidden", idx, int((a != b).sum()), trace.isolated, flush=True)
            verify(same == (not trace.changed) and (same or idx == 2), "legacy state mismatch")
            if idx == 2:
                verify(trace.changed and trace.isolated, "original failure not reproduced")
                original.clear()
        for arm, name in enumerate(ARMS):
            experts.variant = name
            for j, (states, kwargs) in enumerate(batches):
                if layer.ple is not None:
                    lookup = layer.ple.ple_embedding.ngram_embedding = Lookup(w)
                    lookup.arm = "gguf"
                states[arm] = layer(states[arm], **kwargs)
                verify(torch.isfinite(states[arm]).all() and experts.routes.shape ==
                       (cases[j][0].numel(), 8), ("bad state", idx, name, j))
                counts[0] += 1
            for i, row, src, dst in probes:
                end = cases[src][1][row] + 1
                a, b = (bits(batches[t][0][arm][:, :end]) for t in (src, dst))
                verify(torch.equal(a, b), ("prefix", idx, name, i, row))
                counts[1] += 1
        verify(experts.counts == dict.fromkeys(ARMS, 45) and len(experts.verified) == 6,
               ("projection coverage", idx))
        print("gate range", idx, bank.max_gate, flush=True)
        del layer, experts, params
        point(idx, start)
    verify(counts == [7200, 1920], "hidden replay")
    with torch.device("meta"):
        mixer = hf.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    mixer.load_state_dict({"hc_norm.weight": w.read("output_hc_norm.weight")-1,
                           "input_mix_weight_down.weight": w.read("output_hc_down.weight"),
                           "input_mix_weight_up.weight": w.read("output_hc_up.weight")},
                          strict=True, assign=True)
    head = torch.empty((248320, 2048), dtype=torch.float32)
    for first in range(0, len(head), 4096):
        sl = slice(first, first+4096)
        head[sl] = w.read("output.weight", sl)
    verify(w.used == w.tensors.keys(), "whole trunk")
    logits = []
    for i, (states, _) in enumerate(batches):
        rows = list(cases[i][1])
        values = torch.stack([F.linear(mixer(state[:, rows])[0], head) for state in states])
        verify(values.shape == (4, 4, 248320) and torch.isfinite(values).all(), "scores")
        if i < 30:
            verify(torch.equal(bits(values[0]), bits(ref[i, 1])), ("GGUF reference", i))
        logits.append(values)
    for i, row, src, dst in probes:
        verify(torch.equal(bits(logits[src][:, :row+1]), bits(logits[dst][:, :row+1])),
               ("final causality", i, row))
    print("reproduced", len(docs), *counts, len(probes)*len(ARMS), flush=True)
    teacher.finish(stamps)
    guard()
    point("done", start)

    results = {key: [] for key in ("bf16", *ARMS)}
    for i, doc in enumerate(docs):
        bf = ref[i, 0]
        truth = torch.tensor(doc["labels"])
        for key, current in zip(results, (bf, *logits[i]), strict=True):
            values = measures(bf, current, truth)
            verify(torch.isfinite(values).all(), "metrics")
            results[key].append(values)
        print("winners", i, [m.argmax(-1).tolist() for m in (bf, *logits[i])], flush=True)
        print("doc KL", i, [results[k][-1][:, 0].mean().item() for k in ARMS], flush=True)
    data = {k: torch.stack(rows) for k, rows in results.items()}
    for label, positions in (("ja", slice(10)), ("en", slice(10, 20)),
                             ("py", slice(20, 30)), ("all", slice(None))):
        table = {k: summarize(rows[positions]) for k, rows in data.items()}
        verify(all(value["count"] == (120 if label == "all" else 40)
                   for value in table.values()), "position count")
        print("physical quality", label, json.dumps(table), flush=True)
        for a, b in (("gguf", "weight"), ("gguf", "a8"), ("gguf", "ordered"),
                     ("weight", "a8"), ("a8", "ordered")):
            verdict = gates(table[a], table[b])
            print("physical gates", label, a, b, json.dumps(verdict), flush=True)
            if label == "all":
                print("physical intervals", a, b, json.dumps(oracle.intervals(data, a, b)), flush=True)
    print("physical comparison complete", flush=True)


if __name__ == "__main__":
    guard()
    import torch
    from torch.nn import functional as F
    from full_model import Lookup, hf
    from full_weights import LANG, ROOT, SHARDS, Weights
    from row_recheck import Packed, preflight
    from suffix_decode import PairTrace, Physical, validate_projections
    from suffix_experts import bits
    from distributions import gates, measures, summarize
    import teacher
    import suffix_score as oracle

    teacher.v = v
    teacher.torch = oracle.torch = torch
    teacher.ROOT, teacher.SHARDS, teacher.LANG, teacher.hf = ROOT, SHARDS, LANG, hf
    torch.set_num_threads(6)
    with torch.inference_mode():
        evaluate()
