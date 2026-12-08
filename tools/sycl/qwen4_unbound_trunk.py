#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yayoi
# SPDX-License-Identifier: MIT
"""Prepare the Unbound trunk for Strata's single gate/up format per layer."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def q8_projection(tensor, quants):
    """Convert a projection expert by expert and check the actual round trip."""
    shape = tuple(int(n) for n in reversed(tensor.shape))
    if shape != (256, 512, 2048):
        raise ValueError(f"unexpected projection shape: {tensor.name} {shape}")
    kind = tensor.tensor_type.name
    if kind not in {"Q4_K", "Q6_K"}:
        raise ValueError(f"unsupported mixed projection: {tensor.name} {kind}")
    result = np.empty((256, 512, 2048 // 32 * 34), dtype=np.uint8)
    signal = error = maximum = 0.0
    for i in range(shape[0]):
        before = quants.dequantize(tensor.data[i], kind)
        result[i] = quants.quantize(before, "Q8_0")
        after = quants.dequantize(result[i], "Q8_0")
        delta = after - before
        signal += float(np.sum(np.square(before), dtype=np.float64))
        error += float(np.sum(np.square(delta), dtype=np.float64))
        maximum = max(maximum, float(np.abs(delta).max()))
    relative = (error / signal) ** 0.5 if signal else 0.0 if error == 0 else float("inf")
    if not relative <= 0.01 or not np.isfinite(maximum):
        raise ValueError(f"{tensor.name}: unacceptable Q8_0 error {relative}")
    return result, {"source": kind, "relative_l2": relative, "max_abs": maximum}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("terminal", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.terminal / "tools"))
    import strata_gguf as gguf
    import strata_quants as quants
    from qwen4_split_gguf import merged_splits

    reader = gguf.GGUFReader(a.source)
    meta = {k: f.contents() for k, f in reader.fields.items()}
    arch = "qwen4exp"
    if (meta.get("general.architecture"), meta.get(f"{arch}.block_count"),
            meta.get(f"{arch}.nextn_predict_layers")) != (arch, 41, 1):
        raise ValueError("unexpected Unbound architecture or layer count")
    tensors = {t.name: t for t in reader.tensors}
    changed = {}
    for i in range(40):
        gu = [tensors[f"blk.{i}.ffn_{role}_exps.weight"] for role in ("gate", "up")]
        if gu[0].tensor_type != gu[1].tensor_type:
            for t in gu:
                if t.tensor_type.name != "Q8_0":
                    changed[t.name] = t
    if len(changed) != 21:
        raise ValueError(f"expected 21 mixed projections, found {len(changed)}")
    splits = merged_splits(meta)
    writer = gguf.GGUFWriter(a.output, arch=arch)
    writer.data_alignment = reader.alignment
    for k, f in reader.fields.items():
        if k.startswith(("GGUF.", "split.")) or k in ("general.architecture", f"{arch}.nextn_predict_layers"):
            continue
        value = f.contents()
        if k == f"{arch}.block_count":
            value = 40
        elif k in (f"{arch}.attention.compress_ratios", f"{arch}.attention.recurrent_layers"):
            value = list(value)[:40]
        writer.add_key_value(k, value, f.types[0], f.types[1] if len(f.types) > 1 else None)
    checks = {}
    for t in reader.tensors:
        if t.name.startswith("blk.40.") or t.name == "per_layer_token_embd.weight":
            continue
        if t.name in changed:
            packed, checks[t.name] = q8_projection(t, quants)
            writer.add_tensor(t.name, packed, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            print(f"{t.name}: {checks[t.name]}", flush=True)
        elif t.name in splits:
            rows = int(t.shape[1])
            parts = splits[t.name]
            if parts[-1][2] != rows:
                raise ValueError(f"invalid split for {t.name}")
            raw = t.data.reshape(-1).view(np.uint8).reshape(rows, -1)
            for name, start, end in parts:
                writer.add_tensor(name, raw[start:end], raw_dtype=t.tensor_type)
        else:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    a.output.with_suffix(".conversion.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
