"""Evaluate the actual Q8_0 promotion payloads in the Unbound trunk."""
import numpy as np
import torch
from gguf import GGMLQuantizationType, dequantize
from torch.nn import functional as F

from full_weights import BASE, PARTS, check
from gguf_reader import GGUFFile

TRUNK = BASE / "strata-v0229/trunk40.gguf"
ARMS = ("teacher", "gguf", "gate", "up", "early", "last", "both_gates", "mixed", "trunk")
MASK = {name: i for i, name in enumerate(ARMS[1:])}


def bit(layer, part):
    if layer < 10:
        return {"gate": 1, "up": 2, "down": 0}[part]
    return 4 if layer == 39 and part == "gate" else 0


class Promotions:
    def __init__(self, weights):
        source = GGUFFile(TRUNK)
        self.data = np.memmap(TRUNK, dtype=np.uint8, mode="r")
        self.views = {}
        report = weights.size_report()
        sizes = {a: report["trunk_bytes"] for a in MASK}
        tensors = {t.name: t for t in source.tensors}
        check(len(tensors) == len(source.tensors), "duplicate trunk name")
        for l in range(40):
            for p in PARTS:
                name = f"blk.{l}.ffn_{p}_exps.weight"
                orig = weights.tensors[name][0]
                t = tensors[name]
                b = bit(l, p)
                check(orig.shape == t.shape and orig.elements == 256*512*2048, name)
                if not b:
                    check(t.type_id == orig.type_id, name)
                    continue
                check(t.type_id == 8 and orig.type_id == (12 if b == 1 else 14), name)
                start = source.data_start + t.offset
                end = start + t.expected_bytes()
                check(start % 32 == 0 and end <= len(self.data), name)
                self.views[l, p] = self.data[start:end].reshape(256, 512, 2176)
                for arm, mask in MASK.items():
                    if mask & b:
                        sizes[arm] += t.expected_bytes() - orig.expected_bytes()
        check(len(self.views) == 21 and sizes["trunk"]-sizes["mixed"] == 1342177280, sizes)
        for a, n in sizes.items():
            print("payload", a, n, n*8/report["trunk_weights"], flush=True)

    def load(self, experts):
        for part, (w, q, _) in experts.source.items():
            key = experts.index, part
            if key not in self.views:
                continue
            alt = torch.empty_like(q)
            for i in range(0, 256, 8):
                batch = slice(i, i+8)
                values = dequantize(self.views[key][batch].reshape(-1, 2176), GGMLQuantizationType.Q8_0)
                alt[batch] = torch.from_numpy(values).view_as(alt[batch])
            experts.weights.audit(str(key)+".promoted", w, alt)
            experts.weights.audit(str(key)+".repack", q, alt)
            experts.parts[part] = alt

    @staticmethod
    def linear(experts, part, e, x):
        selected = MASK[experts.arm] & bit(experts.index, part)
        w = experts.parts[part] if selected else experts.source[part][1]
        return F.linear(x, w[e])
