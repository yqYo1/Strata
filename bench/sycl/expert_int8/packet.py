"""One matrix of real up rows and independent scalar-oracle inputs."""
from pathlib import Path
import hashlib
import sys
from importlib.metadata import version
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"unbound_quant"))
from calibrated import calibrated_codes


def require(ok):
    if not ok:
        raise ValueError("packet guard")


def fixture():
    for library, pin in (("numpy", "2.5.5"), ("numba", "0.68.1"), ("llvmlite", "0.50.0")):
        require(version(library)==pin)
    p = Path("/data/llm_models/nokeepai/Qwen4-35B-A3B-Unbound/"
             "51d1db697eb4613ba5aa478d485f0df0feb06190/expert-rows-held-out-v1.bf16")
    data = p.read_bytes()
    require(hashlib.sha256(data).hexdigest()=="581f21cdc68734593564dc03267a4e4b1e80f348702ec66ee98b76dbeda400c0")
    rows = np.frombuffer(data, "<u2").reshape(6, -1)[:, 3*32*2048:6*32*2048]
    w = (rows.reshape(-1,2048)[:512].astype("<u4")<<16).view("<f4")
    q, scale = calibrated_codes(w, np.ones((16,2048), "f"))
    # Find a valid nibble factorization for each expanded group. Tail pairs
    # must share a gain regardless of which equivalent factorization wins.
    codes = np.empty_like(q, dtype="u1")
    gains = np.empty((512,256), dtype="u1")
    for sl, length in ((slice(0,-64),8), (slice(-64,None),16)):
        groups = q[:,sl].reshape(512,-1,length).astype("i")
        g = np.zeros(groups.shape[:2], dtype="u1")
        for v in range(1,16):
            g[((groups%v==0)&(groups>=-8*v)&(groups<=7*v)).all(-1)] = v
        require(g.min()>0)
        codes[:,sl] = (groups//g[...,None]+8).reshape(512,-1)
        if length==8:
            gains[:,:-8] = g
        else:
            gains[:,-8:] = np.repeat(g,2,axis=1)
    require(np.array_equal((codes.astype("i")-8)*gains.repeat(8,axis=1), q))
    packed = codes.reshape(32,16,64,4,2,4).transpose(0,2,3,1,4,5)
    bits = packed[...,0,:] | packed[...,1,:]<<4
    g = gains.reshape(32,16,64,4).transpose(0,2,1,3).astype("<u2")
    fields = g[...,0] | g[...,1]<<4 | g[...,2]<<8 | g[...,3]<<12
    x = np.random.default_rng(570).normal(size=(32,2048)).astype("f")
    x[0] = 0
    x[1] = np.arange(2048)%254-126.5
    x[1,0] = 127
    x[2] *= 1e-32
    x[3,0] = -2000
    step = np.maximum(np.abs(x).max(1)/127,np.float32(1e-30))
    a = np.rint(x/step[:,None]).clip(-127,127).astype("i1")
    dot = a.astype("i")@q.astype("i").T
    out = dot.astype("f")*scale*step[:,None]
    return b"".join(v.tobytes() for v in (bits,fields,scale,x,step,a,dot,out))


if __name__=="__main__":
    sys.stdout.buffer.write(fixture())
