"""Compare next-token distributions at matched prefixes of the short PP fixture."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

# Rows excludes the final input ID processed by the verifier.
ROWS = tuple(range(2048, 512, -96))
HERE = Path(__file__).resolve().parent
QUANT = HERE.parent/"unbound_quant"


def guard():
    v.guard()
    for path in (Path(__file__).resolve(), HERE.parent/"row_service.py"):
        committed = subprocess.check_output(
            ["git", "show", sys.argv[1]+":"+str(path.relative_to(v.REPO))], cwd=v.REPO)
        v.verify(committed == path.read_bytes(), path)


def weights_guard():
    v.verify(v.digest(Path(hf.__file__)) == "6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce",
             "decoder")
    checks = dict(zip(SHARDS, ("fe484b6fa33a1e400ad4fc07b7c997a666137cb023dbd02de165f931754f625d",
                               "4efe6316660dd33f098820555c7f94b5c4d8c895421185b228314be08c8fd651"), strict=True))
    for line in (QUANT/"bf16.sha256").read_text().splitlines():
        sha, path = line.split()
        checks[ROOT/path] = sha
    v.verify(len(checks)==38, "weight set")
    stamps = {path: path.stat() for path in checks}
    for path, sha in checks.items():
        v.verify(not Path(str(path)+".aria2").exists() and v.digest(path)==sha, path)
    print("verified weights",len(stamps),flush=True)
    return stamps


def predict(w, cfg, ids):
    embed = w.bf(LANG+"embed_tokens.weight")[ids].float()
    q = w.read("token_embd.weight", ids.flatten().numpy()).view_as(embed)
    w.audit("token_embd",embed,q)
    states = [x.repeat(1,1,4) for x in (embed,q)]
    positions = torch.arange(ids.size(1)).view(1,1,-1).expand(3,1,-1)
    kwargs = dict(position_embeddings=hf.Qwen4MoeTextRotaryEmbedding(cfg)(embed,positions),
                  attention_mask=hf.create_compression_mask(config=cfg, inputs_embeds=embed,
                                                           attention_mask=None, cache=None),
                  ple_input_ids=ids,cache=None)
    # Match full_model.decoder without its calibration and candidate encoding.
    for idx in range(40):
        with torch.device("meta"):
            layer = hf.Qwen4MoeTextDecoderLayer(cfg,idx)
        layer.mlp.experts = experts = Routed(w,idx)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = Lookup(w)
        layer.eval()
        for i, params in enumerate(w.dense(idx)):
            experts.arm = ("teacher","gguf")[i]
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding.arm = experts.arm
            layer.load_state_dict(params,strict=True,assign=True)
            states[i] = layer(states[i],**kwargs)
            v.verify(torch.isfinite(states[i]).all() and experts.routes.shape==(ids.numel(),8),
                     (idx,experts.arm))
        del layer, experts, params
        print("decoder",idx,flush=True)

    prefix = LANG+"hyper_connection_mixer."
    with torch.device("meta"):
        mixer = hf.Qwen4MoeTextGatedResidual(cfg,use_combine=False)
    bf = {k[len(prefix):]:w.bf(k).float() for k in w.index if k.startswith(prefix)}
    gg = {"hc_norm.weight":w.read("output_hc_norm.weight")-1,
          "input_mix_weight_down.weight":w.read("output_hc_down.weight"),
          "input_mix_weight_up.weight":w.read("output_hc_up.weight")}
    for name in bf:
        w.audit(name,bf[name],gg[name])
    head = w.bf("lm_head.weight").float()
    other = torch.empty_like(head)
    for start in range(0,len(head),4096):
        sl = slice(start,start+4096)
        other[sl] = w.read("output.weight",sl)
    w.audit("lm_head",head,other)
    v.verify(len(head)==248320 and w.used==w.tensors.keys(),"trunk coverage")
    predictions = []
    for state, params, matrix in zip(states,(bf,gg),(head,other),strict=True):
        mixer.load_state_dict(params,strict=True,assign=True)
        predictions.append(torch.nn.functional.linear(mixer(state[:,list(ROWS)])[0],matrix))
    return predictions


def evaluate():
    packet = sys.stdin.buffer.read(70<<20)
    v.verify(hashlib.sha256(packet).hexdigest()==os.environ["ROW_PACKET_SHA"],"packet")
    line,quit_line,data = packet.split(b"\n",2)
    wire = line+b"\n"+quit_line+b"\n"
    v.verify(hashlib.sha256(wire).hexdigest()=="28c36909aa72d1221232be2e7a1e528f077760432937eaa93b97410e3985b16d",
             "fixture")
    ids = torch.tensor(list(map(int,line.split()[-1].split(b","))))
    native = torch.frombuffer(bytearray(data),dtype=torch.float64).reshape(2,len(ROWS),248320)
    v.verify(native.logsumexp(-1).abs().max()<1e-9 and native[:,0].argmax(-1).tolist()==[14,381],
             "LP layout")
    stamps = weights_guard()
    guard()
    cfg = hf.Qwen4MoeTextConfig(**json.loads((ROOT/"config.json").read_text())["text_config"])
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    v.verify(cfg.num_hidden_layers==40 and cfg.hidden_act=="silu","geometry")
    teacher,gguf = predict(Weights(),cfg,ids[:ROWS[0]+1].view(1,-1))
    labels = ids[torch.tensor(ROWS)+1]
    scores = {}
    for name,logits in zip(("bf16","gguf","verify","layer"),(teacher,gguf,*native),strict=True):
        values = measures(teacher,logits,labels)
        scores[name] = summarize(values)
        print(name,"argmax",logits.argmax(-1).tolist(),"KL",values[:,0].tolist(),flush=True)
    for path, old in stamps.items():
        new = path.stat()
        v.verify((old.st_ino,old.st_size,old.st_mtime_ns)==(new.st_ino,new.st_size,new.st_mtime_ns),path)
    guard()
    print("summary",json.dumps(scores),flush=True)
    for name in ("gguf","verify"):
        print("layer vs",name,gates(scores[name],scores["layer"]),flush=True)


if __name__=="__main__":
    sys.path[:0] = [str(QUANT),str(HERE.parents[2]/"tools")]
    import verify_full as v
    guard()
    import torch
    from full_weights import ROOT, SHARDS, LANG, Weights
    from full_model import Routed, Lookup, hf
    from distributions import measures, summarize, gates
    torch.set_num_threads(6)
    with torch.inference_mode():
        evaluate()
