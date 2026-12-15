"""Teacher-forced, layer-streamed evaluation of four independently routed text models."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from batch_quant import fixed_codes
from distributions import gates, measures, summarize
from full_weights import LANG, PARTS, ROOT, Weights, check

ARMS = ("teacher", "gguf", "weight", "a8")


def integer_linear(x, codes, scale):
    step = (x.abs().amax(1, keepdim=True)/127).clamp_min(1e-30)
    a = (x/step).round().clamp(-127, 127)
    # FP32 represents all integers through 2**24 exactly. Bound the sum of
    # absolute products, so every reduction order gives the INT32 result.
    if a.abs().sum(1).max()*120 <= 2**24:
        dot = F.linear(a, codes.float())
    else:
        dot = (a.int() @ codes.int().T).float()
    return dot * scale * step


class Routed(nn.Module):
    def __init__(self, weights, index):
        super().__init__()
        self.parts = {}
        self.arm = "teacher"
        for part, w, q, changed in weights.experts(index):
            codes = unit = None
            restored = q
            if changed:
                codes = torch.empty_like(w, dtype=torch.int8)
                unit = torch.empty(w.shape[:2])
                for start in range(0, 256, 8):
                    batch = w[start:start+8]
                    v, s = fixed_codes(batch.flatten(0, 1).numpy())
                    codes[start:start+8] = torch.from_numpy(v).view_as(batch)
                    unit[start:start+8] = torch.from_numpy(s).reshape(batch.shape[:2])
                check(codes.min() >= -120 and codes.max() <= 105, "out-of-range code")
                restored = codes * unit[..., None]
                weights.audit(f"fixed.{index}.{part}", w, restored)
            self.parts[part] = (w, q, restored, codes, unit)

    def linear(self, part, e, x):
        w, q, grid, codes, scale = self.parts[part]
        if self.arm == "a8" and codes is not None:
            return integer_linear(x, codes[e], scale[e])
        m = w if self.arm == "teacher" else q if self.arm == "gguf" else grid
        return F.linear(x, m[e])

    def forward(self, x, indices, routing):
        out = torch.zeros_like(x)
        check(indices.shape == (len(x), 8) and indices.min() >= 0 and indices.max() < 256, "routing")
        self.routes = indices.clone()
        for e in indices.unique(sorted=True).tolist():
            slot, rows = torch.where(indices.T == e)
            v = x[rows]
            h = F.silu(self.linear("gate", e, v)) * self.linear("up", e, v)
            out.index_add_(0, rows, self.linear("down", e, h)*routing[rows, slot, None])
        return out


class Lookup(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weight = torch.empty(0)
        self.weights, self.ids = weights, None
        self.teacher = True

    def forward(self, ids):
        if self.ids is None:
            self.ids = ids.clone()
            self.values = self.weights.lookup(ids)
        check(torch.equal(ids, self.ids), "different Engram ids")
        return self.values[0 if self.teacher else 1]


def inputs(weights):
    tokenizer = Tokenizer.from_file(str(ROOT/"tokenizer-compat/tokenizer.json"))
    windows = Path(__file__).with_name("windows.txt").read_text().strip().split("\n---\n")
    tokens = torch.tensor([tokenizer.encode(w, add_special_tokens=False).ids[:112] for w in windows])
    check(tokens.shape == (12, 112), "token counts")
    ids = tokens[:, :-1]
    ref = weights.bf(LANG+"embed_tokens.weight")[ids].float()
    q = weights.read("token_embd.weight", ids.flatten().numpy()).view_as(ref)
    weights.audit("token_embd", ref, q)
    return ids, tokens[:, 1:], [(ref if arm == "teacher" else q).repeat(1, 1, 4) for arm in ARMS]


def decoder(weights, cfg, idx, states, kwargs):
    with torch.device("meta"):
        layer = hf.Qwen4MoeTextDecoderLayer(cfg, idx)
    layer.mlp.experts = experts = Routed(weights, idx)
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = Lookup(weights)
    layer.eval()
    bf, q = weights.dense(idx)
    result, routes = [], []
    for arm, x in zip(ARMS, states, strict=True):
        experts.arm = arm
        if arm in ("teacher", "gguf"):
            layer.load_state_dict(bf if arm == "teacher" else q, strict=True, assign=True)
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding.teacher = arm == "teacher"
        h = layer(x, **kwargs)
        check(torch.isfinite(h).all(), (idx, arm, "nonfinite hidden state"))
        result.append(h)
        routes.append(experts.routes)
    return result, routes


def finish(weights, cfg, states, labels):
    prefix = LANG+"hyper_connection_mixer."
    with torch.device("meta"):
        mixer = hf.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    bf = {k[len(prefix):]: weights.bf(k).float() for k in weights.index if k.startswith(prefix)}
    q = {"hc_norm.weight": weights.read("output_hc_norm.weight") - 1,
         "input_mix_weight_down.weight": weights.read("output_hc_down.weight"),
         "input_mix_weight_up.weight": weights.read("output_hc_up.weight")}
    for name in bf:
        weights.audit(name, bf[name], q[name])
    hidden = []
    for i, h in enumerate(states):
        mixer.load_state_dict(q if i else bf, assign=True)
        hidden.append(mixer(h))
    head = weights.bf("lm_head.weight").float()
    other = torch.empty_like(head)
    for start in range(0, len(head), 4096):
        rows = slice(start, start+4096)
        other[rows] = weights.read("output.weight", rows)
    weights.audit("lm_head", head, other)
    check(len(head) == 248320 and weights.used == weights.tensors.keys(), weights.tensors.keys()-weights.used)
    scores = {a: [] for a in ARMS}
    for seq in range(len(labels)):
        items = {a: [] for a in ARMS}
        for j in range(0, labels.size(1), 16):
            sl = slice(j, j+16)
            teacher = F.linear(hidden[0][seq, sl], head)
            for i, arm in enumerate(ARMS):
                logits = F.linear(hidden[i][seq, sl], other) if i else teacher
                items[arm].append(measures(teacher, logits, labels[seq, sl]))
        for arm, batches in items.items():
            scores[arm].append(torch.cat(batches))
        print("window", seq, json.dumps({arm: summarize(v[-1]) for arm, v in scores.items()}), flush=True)
    total = {a: summarize(torch.stack(v)) for a, v in scores.items()}
    print("total", json.dumps(total))
    print("gates", json.dumps({a: gates(total["gguf"], total[a]) for a in ("weight", "a8")}))


@torch.inference_mode()
def evaluate(prefix=False):
    torch.set_num_threads(6)
    cfg = hf.Qwen4MoeTextConfig(**json.loads((ROOT/"config.json").read_text())["text_config"])
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    check(cfg.num_hidden_layers == 40 and cfg.hidden_act == "silu", "geometry")
    w = Weights()
    print("size", w.size_report(), flush=True)
    ids, labels, states = inputs(w)
    positions = torch.arange(ids.size(1)).view(1, 1, -1).expand(3, len(ids), -1)
    emb = states[0][:, :, :cfg.hidden_size]
    kwargs = dict(position_embeddings=hf.Qwen4MoeTextRotaryEmbedding(cfg)(emb, positions),
                  attention_mask=hf.create_compression_mask(config=cfg, inputs_embeds=emb,
                                                           attention_mask=None, cache=None),
                  ple_input_ids=ids, cache=None)
    for idx in range(1 if prefix else 40):
        states, routes = decoder(w, cfg, idx, states, kwargs)
        overlap = [float((routes[0][..., None] == r[..., None, :]).any(-1).float().mean()) for r in routes[1:]]
        print("layer", idx, "top8 overlap", *overlap, flush=True)
    if not prefix:
        finish(w, cfg, states, labels)
