"""Compare next-token distributions at matched prefixes of the short PP fixture."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

# Rows excludes the final input ID processed by the verifier.
ROWS = tuple(range(2048, 512, -96))
ANSWER_SHA = "36c6f1da4e0d54745a6a1ba7a83ba0d2179810dae04aa6ea3bd76219aba4f806"
ANSWER_ROWS = tuple(range(1664, 703, -64))
ANSWER_SOURCE = "725fa9c127752b4ff61a80bdf29d0f61209ee00a"
ANSWERS = (
    ("ja","bench/results/2026-10-15-pr6-recovery-audit/gdn-current-contract-next-v1.ja.md",
     "# 現在のGDN","GDNの最適化を評価するため、比較条件と検証手順を日本語の技術メモにまとめてください。"),
    ("en","docs/DETAILS.md","## Using it\n",
     "Write a practical guide for a new Strata user. Explain the interfaces and how to use them."),
    ("py","serve/responses.py","def error_body(",
     "Implement the Python helpers for mapping Responses API requests onto the chat service. Return Python only."),
)


def answer_wire(tokenizer, read, check):
    """Pin the same continuations for every arm, including the next-ID labels."""
    result = {}
    for domain,path,marker,request in ANSWERS:
        text = read(ANSWER_SOURCE+":"+path).decode()
        start = text.index(marker)
        opening = ("<|im_start|>user\n"+request+"<|im_end|>\n"
                   "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        header = tokenizer.encode(opening,parse_special=True)
        check(tokenizer.decode(header,errors="strict")==opening and len(header)<min(ANSWER_ROWS),
              "answer template")
        ids = header + tokenizer.encode(text[start:])
        size = ANSWER_ROWS[0]+2
        check(len(ids)>=size and max(ids[:size])<248320 and min(ids[:size])>=0,domain)
        result[domain] = ids[:size]
        print("fixture",domain,len(header),len(ids),hashlib.sha256(text.encode()).hexdigest(),flush=True)
    return json.dumps(result,separators=(",",":")).encode()+b"\n"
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


def inputs(w, cfg, ids):
    embed = w.bf(LANG+"embed_tokens.weight")[ids].float()
    q = w.read("token_embd.weight", ids.flatten().numpy()).view_as(embed)
    w.audit("token_embd",embed,q)
    states = [x.repeat(1,1,4) for x in (embed,q)]
    positions = torch.arange(ids.size(1)).view(1,1,-1).expand(3,1,-1)
    kwargs = dict(position_embeddings=hf.Qwen4MoeTextRotaryEmbedding(cfg)(embed,positions),
                  attention_mask=hf.create_compression_mask(config=cfg, inputs_embeds=embed,
                                                           attention_mask=None, cache=None),
                  ple_input_ids=ids,cache=None)
    return states,kwargs


def predict(w, cfg, cases, compare_prefix=True):
    batches = [inputs(w,cfg,tokens) for tokens,_,_ in cases]
    first = {}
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
            layer.load_state_dict(params,strict=True,assign=True)
            for j, ((states,kwargs),(tokens,rows,name)) in enumerate(zip(batches,cases,strict=True)):
                if layer.ple is not None:
                    # A lookup cache is valid for only one ID sequence.
                    layer.ple.ple_embedding.ngram_embedding = Lookup(w)
                    layer.ple.ple_embedding.ngram_embedding.arm = experts.arm
                states[i] = layer(states[i],**kwargs)
                v.verify(torch.isfinite(states[i]).all() and experts.routes.shape==(tokens.numel(),8),
                         (idx,experts.arm))
                if not compare_prefix:
                    continue
                if j==0:
                    reference = states[i]
                    routes = experts.routes
                    continue
                end = rows[0]+1
                delta = (reference[:,:end]-states[i][:,:end]).abs().max().item()
                moved = (routes[:end].sort(-1).values!=experts.routes[:end].sort(-1).values).any(-1).sum().item()
                for key,value in (("hidden",delta),("routes",moved)):
                    if value and (i,j,key) not in first:
                        first[i,j,key]=idx
                        print("first",name,experts.arm,key,idx,value,flush=True)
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
    for (states,_),(_,rows,_) in zip(batches,cases,strict=True):
        pair = []
        for state, params, matrix in zip(states,(bf,gg),(head,other),strict=True):
            mixer.load_state_dict(params,strict=True,assign=True)
            pair.append(torch.nn.functional.linear(mixer(state[:,list(rows)])[0],matrix))
        predictions.append(pair)
    return predictions


def references():
    stamps = weights_guard()
    guard()
    cfg = hf.Qwen4MoeTextConfig(**json.loads((ROOT/"config.json").read_text())["text_config"])
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    v.verify(cfg.num_hidden_layers==40 and cfg.hidden_act=="silu","geometry")
    return stamps,cfg


def finish(stamps):
    for path, old in stamps.items():
        new = path.stat()
        v.verify((old.st_ino,old.st_size,old.st_mtime_ns)==(new.st_ino,new.st_size,new.st_mtime_ns),path)
    guard()


def answers(packet, mode):
    header,data = packet.split(b"\n",1)
    v.verify(hashlib.sha256(header+b"\n").hexdigest()==ANSWER_SHA,"answer inputs")
    ids = json.loads(header)
    v.verify(list(ids)==[a[0] for a in ANSWERS],"domain order")
    candidates = {"answers":("layer",), "mixed":("layer","mixed"), "residual":("layer","mixed","hc")}[mode]
    native = torch.frombuffer(bytearray(data),dtype=torch.float64).reshape(
        len(ids),1+len(candidates),len(ANSWER_ROWS),248320)
    v.verify(native.logsumexp(-1).abs().max()<1e-9,"answer LP layout")
    stamps,cfg = references()
    cases = [(torch.tensor(values[:-1]).view(1,-1),ANSWER_ROWS,key) for key,values in ids.items()]
    pairs = predict(Weights(),cfg,cases,compare_prefix=False)
    finish(stamps)
    scores = {a:[] for a in ("bf16","gguf","verify",*candidates)}
    for (key,values),pair,actual in zip(ids.items(),pairs,native,strict=True):
        labels = torch.tensor(values)[torch.tensor(ANSWER_ROWS)+1]
        for arm,logits in zip(scores,(*pair,*actual),strict=True):
            data = measures(pair[0],logits,labels)
            scores[arm].append(data)
            print("positions",key,arm,json.dumps(data.tolist()),flush=True)
        print("domain",key,json.dumps({a:summarize(vs[-1]) for a,vs in scores.items()}),flush=True)
    total = {a:summarize(torch.cat(vs)) for a,vs in scores.items()}
    print("summary",json.dumps(total),flush=True)
    for candidate in candidates:
        for ref in ("gguf","verify"):
            print(candidate,"vs",ref,gates(total[ref],total[candidate]),flush=True)


def evaluate():
    mode = os.environ["ROW_TEACHER_MODE"]
    packet = sys.stdin.buffer.read((400 if mode in ("mixed","residual") else 200)<<20)
    v.verify(hashlib.sha256(packet).hexdigest()==os.environ["ROW_PACKET_SHA"],"packet")
    if mode in ("answers","residual","mixed"):
        return answers(packet,mode)
    line,quit_line,data = packet.split(b"\n",2)
    wire = line+b"\n"+quit_line+b"\n"
    v.verify(hashlib.sha256(wire).hexdigest()=="28c36909aa72d1221232be2e7a1e528f077760432937eaa93b97410e3985b16d",
             "fixture")
    ids = torch.tensor(list(map(int,line.split()[-1].split(b","))))
    prefix = os.environ["ROW_TEACHER_MODE"]=="prefix"
    if prefix:
        v.verify(not data,"unexpected native data")
    else:
        native = torch.frombuffer(bytearray(data),dtype=torch.float64).reshape(2,len(ROWS),248320)
        v.verify(native.logsumexp(-1).abs().max()<1e-9 and native[:,0].argmax(-1).tolist()==[14,381],
                 "LP layout")
    stamps,cfg = references()
    full = ids[:ROWS[0]+1].view(1,-1)
    cases = [(full,ROWS,"base")]
    if prefix:
        v.verify(v.digest(Path(hf.create_compression_mask.__code__.co_filename))==
                 "895d12a9c84700b7b1b9c85808630e412f3b4cd30421cd67d5c44d2dc591604a","mask source")
        for length in (705,1569):
            altered = full.clone()
            altered[:,length:] = full[:,length:].flip(1)
            v.verify(not torch.equal(altered,full),"suffix unchanged")
            rows = (length-1,)*len(ROWS)  # hold head GEMM shape fixed
            cases.extend(((altered,rows,f"reversed{length}"),(full[:,:length].clone(),rows,f"cut{length}")))
    predictions = predict(Weights(),cfg,cases)
    teacher,gguf = predictions[0]
    labels = ids[torch.tensor(ROWS)+1]
    scores = {}
    if prefix:
        for (_,rows,name),pair in zip(cases[1:],predictions[1:],strict=True):
            pos = ROWS.index(rows[0])
            label = labels[pos:pos+1]
            for ref,new,arm in zip(predictions[0],pair,("bf16","gguf"),strict=True):
                diff = measures(ref[pos:pos+1],new[:1],label)[0]
                print("prefix",name,arm,int(ref[pos].argmax()),int(new[0].argmax()),diff[:2].tolist(),flush=True)
            print("paired",name,measures(pair[0][:1],pair[1][:1],label)[0].tolist(),flush=True)
    arms = {"bf16":teacher,"gguf":gguf}
    if not prefix:
        arms.update(verify=native[0],layer=native[1])
    for name,logits in arms.items():
        values = measures(teacher,logits,labels)
        scores[name] = summarize(values)
        print(name,"argmax",logits.argmax(-1).tolist(),"KL",values[:,0].tolist(),flush=True)
    finish(stamps)
    print("summary",json.dumps(scores),flush=True)
    if prefix:
        return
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
