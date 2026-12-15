"""Teacher-forced, layer-streamed evaluation of independently routed text models."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

import x2a
import feedback
from distributions import gates, measures, summarize
from full_weights import LANG, PARTS, ROOT, Weights, check

ARMS = ("teacher", "gguf", "compact", "hybrid", "hybrid_gptq", "hybrid_cd",
        "protected", "protected_gptq", "protected_cd")


def config(arm, layer, part, changed):
    base, _, variant = arm.partition("_")
    if base=="protected" and not changed:
        return None
    five = base=="hybrid" and (part=="down" and layer>=10 or part=="gate" and 20<=layer<30)
    return 5 if five else 4, {"":0, "gptq":1, "cd":2}[variant]


def sizes(weights):
    report = weights.size_report()
    for arm in ARMS[2:]:
        size = report["trunk_bytes"]
        hist = [0, 0, 0]
        for i in range(40):
            for p in PARTS:
                t = weights.tensors[f"blk.{i}.ffn_{p}_exps.weight"][0]
                check(t.elements==256*512*2048, "routed shape")
                key = config(arm,i,p,t.type_name=="Q4_K")
                if key is None:
                    hist[0] += 1
                else:
                    hist[key[0]-3] += 1
                    size += t.elements//128*(70 if key[0]==4 else 86)-t.expected_bytes()
        print("payload", arm, *hist, size, size*8/report["trunk_weights"], flush=True)


class Routed(nn.Module):
    def __init__(self, weights, index):
        super().__init__()
        self.parts = {}
        self.arm = "teacher"
        self.index = index
        self.weights = weights
        self.count = torch.zeros(256)
        self.samples = {"gate":{}, "down":{}}
        self.source = {p: (w, q, changed) for p, w, q, changed in weights.experts(index)}

    def prepare(self):
        print("coverage", self.index, int((self.count>0).sum()), int(self.count.sum()), flush=True)
        for part, (w, _, changed) in self.source.items():
            keys = {config(a, self.index, part, changed) for a in ARMS[2:]} - {None}
            self.parts[part] = {key: (np.empty(w.shape, 'i2'),
                np.empty((*w.shape[:2], w.shape[-1]//128), 'f')) for key in sorted(keys)}
            samples = self.samples["down" if part=="down" else "gate"]
            for bits in sorted({key[0] for key in keys}):
                for e in range(256):
                    batch = w[e].numpy()
                    base = x2a.encode(batch, bits, True)
                    q, u, d = base
                    levels = (q,)
                    if (bits, 1) in keys:
                        levels += feedback.refine(batch, samples.get(e), bits, base)
                    for level, plane in enumerate(levels):
                        codes, scales = self.parts[part][bits, level]
                        v, gain, unit = x2a.restore(x2a.planes(plane,u,d,bits))
                        codes[e] = (v.astype('i2')*gain[..., None]).reshape(batch.shape)
                        scales[e] = unit.reshape(scales[e].shape)
                        if e == 0:
                            ref = x2a.transform(batch.reshape(-1, 128))
                            trial = codes[e].reshape(-1, 128)*unit[:, None].astype('f')
                            self.weights.audit(f"{bits}.{level}.{self.index}.{part}",
                                               torch.from_numpy(ref), torch.from_numpy(trial))

    def linear(self, part, e, x):
        if self.arm == "cal" and part in self.samples:
            self.samples[part][int(e)] = x.contiguous().numpy()
            if part == "gate":
                self.count[e] += len(x)
        w, q, changed = self.source[part]
        if self.arm in ARMS[2:]:
            key = config(self.arm, self.index, part, changed)
            if key is not None:
                codes, scale = self.parts[part][key]
                a, step = x2a.activation(x.contiguous().numpy(), True)
                return torch.from_numpy(x2a.product(a, step, codes[e], scale[e]))
        return F.linear(x, (w if self.arm in ("teacher","cal") else q)[e])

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
        self.arm = "teacher"

    def forward(self, ids):
        if self.ids is None:
            self.ids = ids.clone()
            self.values = self.weights.lookup(ids)
        check(torch.equal(ids, self.ids), "different Engram ids")
        return self.values[0 if self.arm == "teacher" else 1]


def inputs(weights):
    tokenizer = Tokenizer.from_file(str(ROOT/"tokenizer-compat/tokenizer.json"))
    windows = Path(__file__).with_name("windows.txt").read_text().strip().split("\n---\n")
    tokens = torch.tensor([tokenizer.encode(w, add_special_tokens=False).ids[:112] for w in windows])
    check(tokens.shape == (12, 112), "token counts")
    ids = tokens[:, :-1]
    ref = weights.bf(LANG+"embed_tokens.weight")[ids].float()
    q = weights.read("token_embd.weight", ids.flatten().numpy()).view_as(ref)
    weights.audit("token_embd", ref, q)
    cal = Path(__file__).with_name("calibration.txt").read_text().strip().split("\n---\n")
    cal_ids = torch.tensor([tokenizer.encode(w, add_special_tokens=False).ids[:64] for w in cal])
    check(cal_ids.shape == (4, 64) and not set(cal).intersection(windows), "calibration")
    cal_state = weights.bf(LANG+"embed_tokens.weight")[cal_ids].float().repeat(1, 1, 4)
    return cal_ids, cal_state, ids, tokens[:, 1:], [(ref if arm == "teacher" else q).repeat(1, 1, 4) for arm in ARMS]


def decoder(weights, cfg, idx, states, kwargs, cal_state, cal_kwargs):
    with torch.device("meta"):
        layer = hf.Qwen4MoeTextDecoderLayer(cfg, idx)
    layer.mlp.experts = experts = Routed(weights, idx)
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = Lookup(weights)
    layer.eval()
    bf, q = weights.dense(idx)
    layer.load_state_dict(bf, strict=True, assign=True)
    experts.arm = "cal"
    cal_state = layer(cal_state, **cal_kwargs)
    check(torch.isfinite(cal_state).all() and experts.count.sum()==cal_state.shape[0]*cal_state.shape[1]*8,
          "calibration routing")
    experts.prepare()
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = Lookup(weights)
    result, routes = [], []
    for arm, x in zip(ARMS, states, strict=True):
        experts.arm = arm
        if arm in ("teacher", "gguf"):
            layer.load_state_dict(bf if arm == "teacher" else q, strict=True, assign=True)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding.arm = arm
        h = layer(x, **kwargs)
        check(torch.isfinite(h).all(), (idx, arm, "nonfinite hidden state"))
        result.append(h)
        routes.append(experts.routes)
    return result, routes, cal_state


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
    print("gates", json.dumps({a: gates(total["gguf"], total[a]) for a in ARMS[2:]}))


@torch.inference_mode()
def evaluate(prefix=False):
    torch.set_num_threads(6)
    cfg = hf.Qwen4MoeTextConfig(**json.loads((ROOT/"config.json").read_text())["text_config"])
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    check(cfg.num_hidden_layers == 40 and cfg.hidden_act == "silu", "geometry")
    w = Weights()
    print("size", w.size_report(), flush=True)
    sizes(w)
    cal_ids, cal_state, ids, labels, states = inputs(w)
    def arguments(ids, emb):
        positions = torch.arange(ids.size(1)).view(1, 1, -1).expand(3, len(ids), -1)
        return dict(position_embeddings=hf.Qwen4MoeTextRotaryEmbedding(cfg)(emb, positions),
                      attention_mask=hf.create_compression_mask(config=cfg, inputs_embeds=emb,
                                                               attention_mask=None, cache=None),
                      ple_input_ids=ids, cache=None)
    kwargs = arguments(ids, states[0][:, :, :cfg.hidden_size])
    cal_kwargs = arguments(cal_ids, cal_state[:, :, :cfg.hidden_size])
    for idx in range(1 if prefix else 40):
        states, routes, cal_state = decoder(w, cfg, idx, states, kwargs, cal_state, cal_kwargs)
        overlap = [float((routes[0][..., None] == r[..., None, :]).any(-1).float().mean()) for r in routes[1:]]
        print("layer", idx, "top8 overlap", *overlap, flush=True)
    if not prefix:
        finish(w, cfg, states, labels)
