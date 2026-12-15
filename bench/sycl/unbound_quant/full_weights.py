"""Read-only Unbound text weights for teacher-forced distribution evaluation."""
import json
from pathlib import Path
import numpy as np
import torch
from gguf import GGMLQuantizationType, dequantize
from safetensors import safe_open

from bf16_slices import TARGET
from gguf_reader import GGUFFile

ROOT = TARGET.parent
BASE = Path.home() / ".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M"
SHARDS = [BASE / f"Qwen4-35B-A3B-Unbound-Q4_K_M-{i:05d}-of-00002.gguf" for i in (1, 2)]
LANG = "model.language_model."
PARTS = ("gate", "up", "down")


def check(value, reason):
    if not value:
        raise ValueError(reason)


class Weights:
    def __init__(self):
        self.index = json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]
        self.tensors = {}
        self.maps = []
        for path in SHARDS:
            model = GGUFFile(path)
            data = np.memmap(path, dtype=np.uint8, mode="r")
            self.maps.append(data)
            for t in model.tensors:
                if t.name.startswith("blk.40."):
                    continue
                start = model.data_start + t.offset
                end = start + t.expected_bytes()
                check(t.name not in self.tensors and end <= len(data), t.name)
                self.tensors[t.name] = t, data[start:end].reshape(-1, t.expected_bytes() * t.shape[0] // t.elements)
        self.used = set()
        self.max_errors = {}

    def bf(self, name):
        with safe_open(ROOT / self.index[name], framework="pt") as f:
            return f.get_tensor(name)

    def read(self, key, rows=None):
        t, data = self.tensors[key]
        self.used.add(key)
        if rows is not None:
            data = data[rows]
        # 1D F32 vectors may be shorter than an ordinary weight block.
        if t.type_name == "F32":
            a = data.copy().view("<f4")
        else:
            a = dequantize(data, GGMLQuantizationType(t.type_id))
        return torch.from_numpy(a.copy() if not a.flags.writeable else a).reshape(
            tuple(reversed(t.shape)) if rows is None else (-1, t.shape[0]))

    def audit(self, key, teacher, quantized):
        check(teacher.shape == quantized.shape, (key, teacher.shape, quantized.shape))
        denom = torch.linalg.vector_norm(teacher)
        err = float(torch.linalg.vector_norm(teacher-quantized) / denom.clamp_min(1e-8))
        check(err < 0.30, (key, "mapping error", err))
        self.max_errors[key] = max(self.max_errors.get(key, 0), err)

    def dense(self, layer):
        prefix = f"layers.{layer}."
        truth = {k[len(LANG+prefix):]: self.bf(k).float() for k in self.index
                 if k.startswith(LANG+prefix) and ".experts." not in k and ".ngram_embedding." not in k}
        q = {}
        def read(suffix):
            return self.read(f"blk.{layer}.{suffix}")
        for role, hc in (("attn", "attn"), ("mlp", "ffn")):
            base = role + "_hyper_connection."
            low, inject = read(f"hc_{hc}_down_inject.weight").split((256, 4))
            q[base+"input_mix_weight_down.weight"] = low
            q[base+"block_inject_weight.weight"] = inject
            q[base+"hc_norm.weight"] = read(f"hc_{hc}_norm.weight") - 1
            q[base+"input_mix_weight_up.weight"] = read(f"hc_{hc}_up.weight")
        for part in PARTS:
            q[f"mlp.shared_expert.{part}_proj.weight"] = read(f"ffn_{part}_shexp.weight")
        q["mlp.shared_expert_gate.weight"] = read("ffn_gate_inp_shexp.weight")[None]
        q["mlp.gate.weight"] = read("ffn_gate_inp.weight")
        if layer == 1:
            for role in ("key", "value"):
                q[f"ple.{role}_proj.weight"] = read(f"ple_{role}.weight")
            for role in ("key", "query", "conv"):
                q[f"ple.norm_{role}.weight"] = read(f"ple_norm_{role}.weight") - 1
            q["ple.conv1d.weight"] = read("ple_conv1d.weight")[:, None]
            for name in list(truth):
                if name.startswith("ple.ple_embedding."):
                    q[name] = truth[name] = self.bf(LANG+prefix+name)
        if layer % 4 == 3:
            for proj, target in zip("qkvo", ("q", "k", "v", "output")):
                q[f"self_attn.{proj}_proj.weight"] = read(f"attn_{target}.weight")
            for role in "qk":
                q[f"self_attn.{role}_norm.weight"] = read(f"attn_{role}_norm.weight") - 1
                q[f"self_attn.indexer.{role}_layernorm.weight"] = read(f"indexer.{role}_norm.weight") - 1
            q["self_attn.indexer.index_qk_proj.weight"] = torch.cat(
                [read(f"indexer.{role}_proj.weight") for role in "qk"])
        else:
            perm = torch.arange(32).view(2, 16).T.reshape(-1)
            v = (perm[:, None]*128 + torch.arange(128)).reshape(-1)
            qkv = torch.cat((torch.arange(4096), 4096+v))
            proj, z = read("attn_qkv_gate.weight").split((8192, 4096))
            b, a = read("ssm_beta_alpha.weight").chunk(2)
            linear = {"in_proj_qkv.weight": proj[qkv], "in_proj_z.weight": z[v],
                      "in_proj_b.weight": b[perm], "in_proj_a.weight": a[perm],
                      "out_proj.weight": read("ssm_out.weight")[:, v],
                      "dt_bias": read("ssm_dt.bias")[perm], "A_log": (-read("ssm_a")[perm]).log(),
                      "norm.weight": read("ssm_norm.weight"),
                      "conv1d.weight": read("ssm_conv1d.weight")[qkv, None]}
            q.update({"linear_attn."+k: val for k, val in linear.items()})
        check(truth.keys() == q.keys(), truth.keys() ^ q.keys())
        for key in truth:
            if truth[key].is_floating_point():
                self.audit(key, truth[key], q[key])
        return truth, q

    def experts(self, layer):
        """Produce one layer of corresponding weights in HF [expert, output, input] order."""
        name = LANG + f"layers.{layer}.mlp.experts."
        a, b = self.bf(name+"gate_up_proj").chunk(2, dim=1)
        refs = dict(zip(PARTS, (a, b, self.bf(name+"down_proj"))))
        for part in PARTS:
            key = f"blk.{layer}.ffn_{part}_exps.weight"
            t, _ = self.tensors[key]
            w = refs[part].float().contiguous()
            q = torch.empty_like(w)
            for start in range(0, 256, 8):
                rows = slice(start*w.size(1), (start+8)*w.size(1))
                q[start:start+8] = self.read(key, rows).view_as(q[start:start+8])
            self.audit(key, w, q)
            yield part, w, q, t.type_name == "Q4_K"

    def lookup(self, ids):
        # Materialize only accessed rows of the contiguous logical Engram table.
        result = torch.empty(ids.numel(), 128)
        rows = ids.flatten()
        base = 0
        for i in range(128):
            name = LANG + f"layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
            table = self.bf(name)
            stop = base + len(table)
            which = torch.where((rows >= base) & (rows < stop))[0]
            if len(which):
                result[which] = table[rows[which]-base].float()
            base = stop
        key = "per_layer_token_embd.weight"
        check(0 <= rows.min() and rows.max() < base == self.tensors[key][0].shape[1], "PLE coverage")
        quant = self.read(key, rows.numpy())
        self.audit(key, result, quant)
        return [r.view(*ids.shape, 128) for r in (result, quant)]

    def size_report(self):
        sizes = {}
        for key, (t, _) in self.tensors.items():
            name = "ple" if key == "per_layer_token_embd.weight" else "trunk"
            n, b = sizes.get(name, (0, 0))
            sizes[name] = n+t.elements, b+t.expected_bytes()
        n, b = sizes["trunk"]
        en, eb = sizes["ple"]
        total = sum(len(m) for m in self.maps)
        mtp = sum(t.expected_bytes() for t in GGUFFile(SHARDS[0]).tensors if t.name.startswith("blk.40."))
        return {"trunk_weights": n, "trunk_bytes": b, "trunk_bpw": 8*b/n,
                "engram_bytes": eb, "engram_q8_0_bytes": en//32 * 34,
                "file_bytes": total, "mtp_payload": mtp, "other_bytes": total-b-eb-mtp}
