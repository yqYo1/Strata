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
from distributions import gates, measures, summarize
from full_weights import LANG, PARTS, ROOT, Weights, check

ARMS = ("teacher", "gguf", "compact", "hybrid", "down", "early", "late",
        "middle", "edges", "last", "first", "up", "gate")


def config(arm, layer, part):
    # All mixed arms use exactly forty Q5 tensors, carrying identical
    # byte cost. Paired arms also preserve per-projection counts.
    if arm=="hybrid":
        five = part=="down" and layer>=10 or part=="gate" and 20<=layer<30
    elif arm in ("early", "late", "middle", "edges"):
        band = {"early":layer<10, "late":layer>=30, "middle":20<=layer<30,
                "edges":layer<5 or layer>=35}[arm]
        five = part=="down" and layer>=10 or part=="up" and band
    elif arm in ("last", "first"):
        band = layer>=30 if arm=="last" else layer<10
        five = part=="down" and layer>=10 or part=="gate" and band
    else:
        five = part==arm
    return 5 if five else 4


def sizes(weights):
    report = weights.size_report()
    for arm in ARMS[2:]:
        size = report["trunk_bytes"]
        five = 0
        for i in range(40):
            for p in PARTS:
                t = weights.tensors[f"blk.{i}.ffn_{p}_exps.weight"][0]
                check(t.elements==256*512*2048, "routed shape")
                bits = config(arm,i,p)
                five += bits==5
                size += t.elements//128*(70 if bits==4 else 86)-t.expected_bytes()
        check(five==(0 if arm=="compact" else 40), "budget")
        print("payload", arm, five, size, size*8/report["trunk_weights"], flush=True)


class Routed(nn.Module):
    def __init__(self, weights, index, promotions=None):
        super().__init__()
        self.parts = {}
        self.arm = "teacher"
        self.index = index
        self.promotions = promotions
        self.weights = weights
        self.count = torch.zeros(256)
        self.source = {p: (w, q, changed) for p, w, q, changed in weights.experts(index)}

    def prepare(self):
        print("coverage", self.index, int((self.count>0).sum()), int(self.count.sum()), flush=True)
        for part, (w, _, _) in self.source.items():
            self.parts[part] = {}
            for bits in (4,5):
                codes = np.empty(w.shape, 'i2')
                scales = np.empty((*w.shape[:2], w.shape[-1]//128), 'f')
                for e in range(256):
                    batch = w[e].numpy()
                    packet = x2a.planes(*x2a.encode(batch, bits, True), bits)
                    q, u, d = x2a.restore(packet)
                    codes[e] = (q.astype('i2')*u[..., None]).reshape(batch.shape)
                    scales[e] = d.reshape(scales[e].shape)
                    if e == 0:
                        ref = x2a.transform(batch.reshape(-1, 128))
                        trial = codes[e].reshape(-1, 128)*d[:, None].astype('f')
                        self.weights.audit(f"{bits}.{self.index}.{part}",
                                           torch.from_numpy(ref), torch.from_numpy(trial))
                self.parts[part][bits] = (codes, scales)

    def linear(self, part, e, x):
        if self.arm == "cal" and part == "gate":
            self.count[e] += len(x)
        w, q, _ = self.source[part]
        if self.promotions is not None and self.arm not in ('teacher', 'cal'):
            return self.promotions.linear(self, part, e, x)
        if self.arm in ARMS[2:]:
            bits = config(self.arm, self.index, part)
            codes, scale = self.parts[part][bits]
            a, step = x2a.activation(x.contiguous().numpy(), True)
            return torch.from_numpy(x2a.product(a, step, codes[e], scale[e]))
        return F.linear(x, (q if self.arm == "gguf" else w)[e])

    def forward(self, x, indices, routing):
        if self.arm == "cal" and hasattr(self.promotions, "observe"):
            self.promotions.observe(x)
        out = torch.zeros_like(x)
        check(indices.shape == (len(x), 8) and indices.min() >= 0 and indices.max() < 256, "routing")
        self.routes = indices.clone()
        for e in indices.unique(sorted=True).tolist():
            slot, rows = torch.where(indices.T == e)
            v = x[rows]
            if self.arm in ("ordered", "uniform4", "lut4", "mid_gate", "mid_up", "mid_both"):
                self.promotions.positions = rows
                h = self.promotions.handoff(self.linear("gate", e, v), self.linear("up", e, v))
            else:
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


def inputs(weights, arms=ARMS, expanded=None, *, japanese=False):
    tokenizer = Tokenizer.from_file(str(ROOT/"tokenizer-compat/tokenizer.json"))
    windows = Path(__file__).with_name("windows.txt").read_text().strip().split("\n---\n")
    if "ordered" in arms:
        held = Path(__file__).with_name("heldout.txt").read_text().strip().split("\n---\n")
        cal = Path(__file__).with_name("calibration.txt").read_text().strip().split("\n---\n")
        def starts(texts):
            return {tuple(tokenizer.encode(w, add_special_tokens=False).ids[:64]) for w in texts}
        check(len(starts(held))==12 and starts(held).isdisjoint(starts(windows+cal)), "heldout overlap")
        windows = held
    if expanded is None:
        tokens = torch.tensor([tokenizer.encode(w, add_special_tokens=False).ids[:112] for w in windows])
        check(tokens.shape == (12, 112), "token counts")
    else:
        tokens = torch.tensor(expanded)
        count = 24 if japanese else 48
        check(tokens.shape == (count,112), "expanded counts")
    ids = tokens[:, :-1]
    ref = weights.bf(LANG+"embed_tokens.weight")[ids].float()
    q = weights.read("token_embd.weight", ids.flatten().numpy()).view_as(ref)
    weights.audit("token_embd", ref, q)
    cal = Path(__file__).with_name("calibration.txt").read_text().strip().split("\n---\n")
    cal_ids = torch.tensor([tokenizer.encode(w, add_special_tokens=False).ids[:64] for w in cal])
    check(cal_ids.shape == (4, 64) and not set(cal).intersection(windows), "calibration")
    cal_state = weights.bf(LANG+"embed_tokens.weight")[cal_ids].float().repeat(1, 1, 4)
    return cal_ids, cal_state, ids, tokens[:, 1:], [(ref if arm == "teacher" else q).repeat(1, 1, 4) for arm in arms]


def decoder(weights, cfg, idx, states, kwargs, cal_state, cal_kwargs, arms=ARMS, promotions=None,
            original=None, variants=None):
    with torch.device("meta"):
        layer = hf.Qwen4MoeTextDecoderLayer(cfg, idx)
    layer.mlp.experts = experts = Routed(weights, idx, promotions)
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = Lookup(weights)
    layer.eval()
    bf, q = weights.dense(idx)
    layer.load_state_dict(bf, strict=True, assign=True)
    experts.arm = "cal"
    cal_state = layer(cal_state, **cal_kwargs)
    check(torch.isfinite(cal_state).all() and experts.count.sum()==cal_state.shape[0]*cal_state.shape[1]*8,
          "calibration routing")
    if promotions is None:
        experts.prepare()
    else:
        promotions.load(experts)
    if original is not None:
        original.cal = promotions.cal.copy()
        original.load(experts)
        check(np.array_equal(original.basis,promotions.basis) and
              np.array_equal(original.spectrum,promotions.spectrum),"original calibration basis")
    if variants is not None:
        from lut_refit import calibration_stamp
        print("calibration hashes",idx,*calibration_stamp(promotions),flush=True)
    if variants:
        for v in variants.values():
            v.load_with_reference(experts,promotions)
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = Lookup(weights)
    result, routes = [], []
    for arm, x in zip(arms, states, strict=True):
        # The last gate changes only at layer 39. Reuse an identical
        # prefix only after checking the full input state bitwise.
        if promotions is not None and arms[-1] == "trunk" and idx < 39 and len(result) >= 5:
            src = len(result)-4
            check(torch.equal(x.view(torch.int32), states[src].view(torch.int32)), "prefix")
            result.append(result[src].clone())
            routes.append(routes[src].clone())
            continue
        experts.arm = arm
        if original is not None:
            experts.promotions = original if arm == "ordered" else promotions
        if variants and arm in variants:
            # Same physical precision and ordered handoff, separate stores,
            # per-expert code caches, activations and route decisions.
            experts.arm = "mid_both"
            experts.promotions = variants[arm]
        if arm in ("teacher", "gguf"):
            layer.load_state_dict(bf if arm == "teacher" else q, strict=True, assign=True)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding.arm = arm
        h = layer(x, **kwargs)
        check(torch.isfinite(h).all(), (idx, arm, "nonfinite hidden state"))
        result.append(h)
        routes.append(experts.routes)
    return result, routes, cal_state


def finish(weights, cfg, states, labels, arms=ARMS, *, headed=False, calibration=None):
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
    if headed:
        import head_fit
        check(calibration is not None and calibration.shape[:2]==(4,64),"independent head calibration")
        mixer.load_state_dict(bf, assign=True)
        observed=mixer(calibration)
        check(observed.shape==(4,64,2048) and torch.isfinite(observed).all(),"calibration post-mixer")
        buffer = head_fit.begin(weights, head, hidden, labels, arms, observed.numpy())
    scores = {a: [] for a in arms}
    for seq in range(len(labels)):
        items = {a: [] for a in arms}
        for j in range(0, labels.size(1), 16):
            sl = slice(j, j+16)
            teacher = F.linear(hidden[0][seq, sl], head)
            if headed:
                buffer[seq, sl] = teacher.numpy()
            for i, arm in enumerate(arms):
                logits = F.linear(hidden[i][seq, sl], other) if i else teacher
                items[arm].append(measures(teacher, logits, labels[seq, sl]))
        for arm, batches in items.items():
            scores[arm].append(torch.cat(batches))
        print("window", seq, json.dumps({arm: summarize(v[-1]) for arm, v in scores.items()}), flush=True)
    if len(labels) in (24,48):
        domains = ("narrative", "dialogue", "technical") if len(labels)==24 else ("ja", "en", "py")
        count = len(labels)//3
        for j, domain in enumerate(domains):
            report = {a: summarize(torch.stack(v[count*j:count*(j+1)])) for a, v in scores.items()}
            print("domain", domain, json.dumps(report), flush=True)
    if len(labels)==24 and len(arms)==4:
        # Pair whole documents, keeping eight samples per genre in each replicate.
        rng = np.random.default_rng(570)
        draws = rng.integers(0,8,(10000,3,8)) + 8*np.arange(3)[None,:,None]
        kl = {a: torch.stack(v)[:,:,0].mean(1).numpy() for a,v in scores.items()}
        for ref in ("gguf", "ordered"):
            delta = kl["mid_both"] - kl[ref]
            bounds = np.quantile(delta[draws].mean((1,2)), [.025,.975])
            print("paired KL difference", ref, float(delta.mean()), bounds.tolist(),
                  "lower", int((delta<0).sum()), "of", len(delta), flush=True)
    total = {a: summarize(torch.stack(v)) for a, v in scores.items()}
    print("total", json.dumps(total))
    print("gates", json.dumps({a: gates(total["gguf"], total[a]) for a in arms[2:]}))
    if headed:
        head_fit.seal(buffer, torch.stack([torch.stack(scores[a]) for a in arms]).numpy())
    if "spectrum" in arms:
        from lut_refit import ARMS as REFITS, paired
        check(len(labels) in (24,48) and arms[4:]==REFITS,"refit score coverage")
        paired(scores,domains)


@torch.inference_mode()
def evaluate(prefix=False, promoted=False, row=False, capture=None, export=None, expanded=None, tag_free=False, mixed=False, mixed_export=None, physical=False, japanese=False, refit=False, headed=False):
    torch.set_num_threads(6)
    cfg = hf.Qwen4MoeTextConfig(**json.loads((ROOT/"config.json").read_text())["text_config"])
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    check(cfg.num_hidden_layers == 40 and cfg.hidden_act == "silu", "geometry")
    w = Weights()
    original = None
    variants = None
    check(not (refit and headed), "one evaluation per run")
    check(not (refit or headed) or (physical and not (mixed or tag_free or mixed_export or prefix or
          promoted or capture or export) and expanded is not None and
          len(expanded)==(24 if japanese else 48)), "physical weights required")
    print("size", w.size_report(), flush=True)
    if mixed_export:
        from mixed_export import MixedWriter
        promotions = MixedWriter(w, mixed_export)
        arms = ("teacher",)
    elif physical:
        from mixed_export import Physical
        check(row and expanded is not None, "physical quality scope")
        promotions = Physical(w)
        arms = ("teacher","gguf","mid_both")
        if japanese or refit or headed:
            from row_recheck import Packed
            original = Packed(w)
            arms = ("teacher","gguf","ordered","mid_both")
        if refit:
            import lut_refit
            variants = {a:lut_refit.Refit(w,a) for a in lut_refit.ARMS}
            arms += lut_refit.ARMS
    elif tag_free:
        from tag_free import TagFree
        check(expanded is not None and row and not prefix and not export and not capture, "tag-free scope")
        if mixed:
            from tag_free import Mixed
            promotions = Mixed(w)
            arms = ("teacher", "gguf", *Mixed.parts)
        else:
            arms = ("teacher", "gguf", "uniform4", "lut4")
            promotions = TagFree(w)
    elif expanded is not None:
        from row_recheck import Packed
        arms = ("teacher","gguf","ordered")
        promotions = Packed(w)
    elif row:
        from row_scaled import RowScaled
        arms = ("teacher","gguf","row","ordered") if export else ("teacher","gguf","row")
        promotions = RowScaled(w, capture, export)
    elif promoted:
        from promotions import ARMS as arms, Promotions
        promotions = Promotions(w)
    else:
        arms, promotions = ARMS, None
        sizes(w)
    cal_ids, cal_state, ids, labels, states = inputs(w, arms, expanded, japanese=japanese)
    def arguments(ids, emb):
        positions = torch.arange(ids.size(1)).view(1, 1, -1).expand(3, len(ids), -1)
        return dict(position_embeddings=hf.Qwen4MoeTextRotaryEmbedding(cfg)(emb, positions),
                      attention_mask=hf.create_compression_mask(config=cfg, inputs_embeds=emb,
                                                               attention_mask=None, cache=None),
                      ple_input_ids=ids, cache=None)
    kwargs = arguments(ids, states[0][:, :, :cfg.hidden_size])
    cal_kwargs = arguments(cal_ids, cal_state[:, :, :cfg.hidden_size])
    for idx in range(6 if capture is not None else 1 if prefix else 40):
        if mixed_export:
            # Only calibration participates in fitting. No evaluation passage
            # is fed through the network or used to select expert codes.
            _, _, cal_state = decoder(w, cfg, idx, [], kwargs, cal_state, cal_kwargs, (), promotions)
            if idx == 39:
                promotions.verify_files()
                return promotions
            continue
        # All four expert policies are identical until the first changed layer.
        if variants and idx < promotions.start:
            check(all(torch.equal(x.view(torch.int32),states[3].view(torch.int32)) for x in states[4:]),
                  "common LUT input")
            states, routes, cal_state = decoder(w,cfg,idx,states[:4],kwargs,cal_state,cal_kwargs,
                                                arms[:4],promotions,original,{})
            states.extend(states[3].clone() for _ in variants)
            routes.extend(routes[3].clone() for _ in variants)
        elif mixed and idx < promotions.start:
            check(all(torch.equal(h.view(torch.int32), states[2].view(torch.int32))
                      for h in states[3:]), "common input")
            states, routes, cal_state = decoder(w, cfg, idx, states[:3], kwargs, cal_state, cal_kwargs,
                                                arms[:3], promotions)
            states.extend([states[2].clone() for _ in arms[3:]])
            routes.extend([routes[2].clone() for _ in arms[3:]])
        else:
            states, routes, cal_state = decoder(w, cfg, idx, states, kwargs, cal_state, cal_kwargs,
                                                arms, promotions, original, variants)
            if variants:
                for v in variants.values():
                    v.report(idx,PARTS)
                lut_refit.compare_fits(idx,variants)
        if original is not None:
            check(original.checked==set(PARTS), "original coverage")
            if idx < promotions.start:
                check(torch.equal(states[2].view(torch.int32), states[3].view(torch.int32)) and
                      torch.equal(routes[2], routes[3]), ("Japanese unchanged prefix", idx))
        if row:
            check(promotions.checked == set(PARTS), "row coverage")
        if mixed:
            active = arms[2:3] if idx < promotions.start else arms[2:]
            check(all(promotions.seen[a] == set(PARTS) for a in active), "mixed coverage")
            check(bool(promotions.banks[True]) == (promotions.start <= idx < promotions.stop), "mixed layer")
            print("gate by arm", idx, {a: promotions.maxima[a] for a in active}, flush=True)
        elif tag_free:
            check(all(s == set(PARTS) for s in promotions.seen.values()), "book coverage")
        if export or expanded is not None:
            print("max gate", idx, promotions.max_gate, flush=True)
        overlap = [float((routes[0][..., None] == r[..., None, :]).any(-1).float().mean()) for r in routes[1:]]
        print("layer", idx, "top8 overlap", *overlap, flush=True)
    if not prefix and capture is None:
        finish(w, cfg, states, labels, arms, headed=headed, calibration=cal_state if headed else None)
