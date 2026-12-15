"""Reproducible real X2A packet plus independent integer dot oracle."""
import hashlib
from pathlib import Path
import sys
from importlib.metadata import version
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"unbound_quant"))
import x2a


def packet():
    for library, pin in (("numpy", "2.5.5"), ("numba", "0.68.1"), ("llvmlite", "0.50.0")):
        if version(library)!=pin:
            raise ValueError(library)
    p = Path("/data/llm_models/nokeepai/Qwen4-35B-A3B-Unbound/"
             "51d1db697eb4613ba5aa478d485f0df0feb06190/expert-rows-held-out-v1.bf16")
    data = p.read_bytes()
    if hashlib.sha256(data).hexdigest()!="581f21cdc68734593564dc03267a4e4b1e80f348702ec66ee98b76dbeda400c0":
        raise ValueError("teacher sample")
    rows = np.frombuffer(data, "<u2").reshape(6, -1)[:, 3*32*2048:6*32*2048]
    w = (rows.reshape(-1,2048)[:512].astype("<u4")<<16).view("<f4")
    x = np.random.default_rng(570).normal(size=(32,2048)).astype("f")
    x[4] = 0
    x[5] *= 1e-32
    x[6,0] = -2000
    a, step = x2a.activation(x, True)
    yield from (x, a, step)
    for bits in (4,5):
        fields = x2a.planes(*x2a.encode(w,bits,True),bits)
        q,u,d = x2a.restore(fields)
        for field in fields:
            if field is not None:
                yield field
        codes = (q.astype('i2')*u[...,None]).reshape(w.shape)
        raw = np.empty((32,512,16),'i')
        for b in range(16):
            sl = slice(b*128,b*128+128)
            raw[:,:,b] = a[:,sl].astype('i')@codes[:,sl].astype('i').T
        yield raw
        yield x2a.product(a,step,codes,d.astype('f').reshape(512,16))


if __name__=="__main__":
    for array in packet():
        sys.stdout.buffer.write(array.tobytes())
