"""Capture three independent layer inputs from a cold direct GEN request."""
import array
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import HOME, SOURCE, HERE, LOCK, check, digest, env, git, inputs, rendered

ASSETS = HOME/".local/share/strata-sycl/models/qwen4-35b-a3b"
MODEL = ASSETS/"Unbound-Q4_K_M"
PACK = MODEL/"strata-v0229"
PLE = MODEL/"Qwen4-35B-A3B-Unbound-Q4_K_M-00002-of-00002.gguf"
PROFILE = SOURCE/"terminal/data/qwen4_strp_ranks.bin"
DRAFT = ASSETS/"dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
SITE = ASSETS.parents[1]/"venv/lib/python3.12/site-packages"


def request():
    subprocess.run(["/usr/bin/sha256sum","--quiet","-c",HERE/"regex.sha256"],cwd=SITE,check=True)
    sys.path.extend([str(SITE),str(SOURCE/"terminal/tools")])
    from strata_tokenizer import Tokenizer
    folder = PACK/"pack/tokenizer"
    meta = json.loads((folder/"tokenizer.json").read_text())
    vocab = json.loads((folder/"vocab.json").read_text())
    check(sorted(vocab.values())==list(range(len(vocab))),"vocabulary")
    tok = Tokenizer(sorted(vocab,key=vocab.get),(folder/"merges.txt").read_text().splitlines(),
                    json.loads((folder/"token_type.json").read_text()),meta["pre"],meta["special_ids"])
    content = git(SOURCE,"show","HEAD:engine/sycl/src/program/generate.cpp").decode()
    prefix = tok.encode("<|im_start|>user\nPlease summarize this inference code.\n",parse_special=True)
    suffix = tok.encode("\n<|im_end|>\n<|im_start|>assistant\n<think>\n",parse_special=True)
    ids = prefix+tok.encode(content[:180000])[:32769-len(prefix)-len(suffix)]+suffix
    check(len(ids)==32769 and min(ids)>=0 and max(ids)<len(vocab),"tokens")
    return ("GEN 8 temperature=0 "+",".join(map(str,ids))+"\nQUIT\n").encode()


def assets(check_only=False):
    check(digest(PACK/"ready.json")=="5ad9932056b89a5d9fd542c81db7bc5779a90cb36cd630cd50eddae2eebc00a1","ready")
    files={PACK/p:h for p,h in json.loads((PACK/"ready.json").read_text())["sha256"].items()}
    files.update({PLE:"4efe6316660dd33f098820555c7f94b5c4d8c895421185b228314be08c8fd651",
                  PROFILE:"0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628",
                  DRAFT:"5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b"})
    if check_only:
        return [PACK/"ready.json",*files]
    for p,h in files.items():
        check(digest(p)==h,p)


def inspect(path):
    check(path.stat().st_size==32768*(4096+8*8),path)
    with path.open("rb") as f:
        f.seek(32768*4096)
        ids = array.array("i")
        weights = array.array("f")
        ids.fromfile(f,32768*8)
        weights.fromfile(f,32768*8)
    check(min(ids)>=0 and max(ids)<256 and all(len(set(ids[i:i+8]))==8 for i in range(0,len(ids),8)),"routes")
    check(all(math.isfinite(w) and w>=0 for w in weights),"weights")
    counts = [0]*256
    for e in ids:
        counts[e]+=1
    print(path.name,digest(path),min(counts),max(counts),sum(c>0 for c in counts),flush=True)


WORK = Path(os.environ["STRATA_ROW_OBSERVER"]).resolve(strict=True)
PRODUCTS = {"prefill.cpp": [498337, "f51262d28db0512eabbdb8c277425a158836ac4726b6d9aa97f92d3a29fbad78"], "prefill.cpp.o": [1378112, "526fa76b4123851f7a029d17962d530c08ec67c28b74e65b3566935f8ef06b4c"], "libstrata_prefill.a": [7373220, "f60275766004f56dcebf3d0e0e50eb51a805ada1479a1f321166004181c8b07e"], "strata": [165248080, "4be6445e324a1bf60d9e20e134063837e02564f0513bcf89ddc7f5d170fbec2d"]}

def launch():
    args = [WORK/"strata","--serve","--pack",PACK/"pack","--native",PACK/"trunk40.gguf",
            "--native-dense-gguf",PACK/"trunk40.gguf","--ple-gguf",PLE,"--expert-profile",PROFILE,
            "--expert-cache","1420","--prefill","4096","--vram-reserve-mib","1024","--kv","nvfp4",
            "--spec","8","--max-context","65536","--suffix-draft","0","--ple-io","ram","--draft","dflash2",
            "--draft-model",DRAFT,"--draft-tap","block-input","--draft-fallback","none","--draft-conf","0.6",
            "--draft-cap","8","--adapt-every","0","--prompt-cache","2","--conversation-cache-mib","0"]
    child=env()
    child.update(STRATA_QWEN4_LAYER_MAJOR="1",
                 STRATA_QWEN4_LM_MAX_W="40960",STRATA_QWEN4_LM_SUBCHUNK="2048",
                 STRATA_QWEN4_LM_BALANCE="0",STRATA_QWEN4_PREFILL_QSA="4",
                 STRATA_QWEN4_PREFILL_REPORT="1",STRATA_QWEN4_DECODE_COMBINE="1")
    return args,child


def run():
    inputs()
    check((WORK/"prefill.cpp").read_text()==rendered(),"source")
    def verify():
        inputs()
        for name, (size, sha) in PRODUCTS.items():
            p = WORK/name
            check(p.stat().st_size==size and digest(p)==sha,p)
    verify()
    assets()
    wire = request()
    check(hashlib.sha256(wire).hexdigest()=="28c36909aa72d1221232be2e7a1e528f077760432937eaa93b97410e3985b16d","request")
    print("tokens",hashlib.sha256(wire).hexdigest(),flush=True)
    out = Path(tempfile.mkdtemp(prefix="strata-row-banks-"))
    print("banks",out,flush=True)
    args,child=launch()
    child.update(STRATA_ROW_CAPTURE=str(out))
    verify()
    start=int(time.time())
    try:
        r=subprocess.run(args,input=wire,env=child,cwd=SOURCE/"terminal",capture_output=True,timeout=540)
    finally:
        log=subprocess.check_output(["journalctl","-k","--since","@"+str(start),"--no-pager"],text=True,timeout=30)
        check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\\*error\\*)",log,re.I),"driver")
    print(r.returncode,r.stdout[-500:],r.stderr[-1300:],flush=True)
    check(r.returncode==0 and len(r.stderr)<1<<24 and b"READY " in r.stdout and b"ERR " not in r.stdout
          and re.search(rb"^DONE 8 32769 ",r.stdout,re.M),"direct request")
    for layer in (10,24,31):
        inspect(out/f"layer{layer}")
    verify()
    print("closed",flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
