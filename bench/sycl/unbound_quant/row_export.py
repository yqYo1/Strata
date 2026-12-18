"""Export all routed weights and rotation signs, without touching the GGUF."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from numba import njit

from full_weights import BASE, PARTS, check
from row_packet import pack


@njit
def verify_strip(lo, hi, tags, codes, bits):
    n,k = codes.shape
    for r in range(n):
        lane = r%16
        for t in range(k//32):
            w = (r//16)*(k//32)+t
            tag = int(tags[16*w+lane])
            gain = tag>>3
            bias = ((tag & 7)^4)-4
            for j in range(32):
                q = (int(lo[64*w+(j//8)*16+lane])>>(4*(j%8)))&15
                if bits == 6:
                    high = (int(hi[32*w+(j//16)*16+lane])>>(2*(j%16)))&3
                    q += ((high^2)<<4)
                    off = 63 + 4*bias
                else:
                    off = 15 + bias
                if (2*q-off)*gain != codes[r,32*t+j]:
                    return False
    return True


class Export:
    def __init__(self, revision):
        check(shutil.disk_usage(BASE).free > 25*2**30, "export space")
        self.path = Path(tempfile.mkdtemp(dir=BASE, prefix="row-v1-"))
        self.manifest = dict(format="row-v1", revision=revision, layers=[])
        print("export", self.path, flush=True)

    def layer(self, model, routed):
        layer = routed.index
        check(layer == len(self.manifest["layers"]), "export order")
        path = self.path / f"layer-{layer:02d}.bin"
        digest = hashlib.sha256()
        with path.open("xb") as f:
            def write(data):
                digest.update(data)
                f.write(data)
            # FP32 +/-1 vectors precede the 256 equal-stride expert records.
            for k in (2048,512):
                write(model.signs[k].astype("<f4").tobytes())
            for e in range(256):
                for part in PARTS:
                    codes, scale, meta, bits = model.encode(routed, part, e)
                    fields = pack(codes, scale, meta, bits)
                    lo, hi, tags, unit = fields
                    check(verify_strip(lo.ravel(),hi.ravel(),tags.ravel(),codes,bits), "strip")
                    check(np.array_equal(scale, unit.astype("f")), "weight scale")
                    for field in fields:
                        write(field.tobytes())
                    model.cache[part,e] = codes, scale
        stride = 3*(524288+32768)+6144+(262144 if layer>=5 else 0)
        length = 10240+256*stride
        check(path.stat().st_size == length, "export size")
        with path.open("rb") as f:
            check(hashlib.file_digest(f,"sha256").digest()==digest.digest(), "export readback")
        self.manifest["layers"].append(dict(file=path.name, size=length, stride=stride,
                                            sha256=digest.hexdigest()))
        print("packed",layer,length,digest.hexdigest(),flush=True)

    def finish(self):
        layers = self.manifest["layers"]
        check(len(layers)==40 and sum(l["size"] for l in layers)==19524485120+409600, "model size")
        data = json.dumps(self.manifest,sort_keys=True,indent=2).encode()
        with (self.path/"manifest.json").open("xb") as f:
            f.write(data)
        print("manifest",hashlib.sha256(data).hexdigest(),flush=True)
