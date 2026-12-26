"""Produce the mid_both overlay alongside the validated row-v1 source."""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from full_weights import BASE, check
from row_recheck import OVERLAY, READY, GATE
from tag_free import Mixed, pack_lut


class MixedWriter(Mixed):
    def __init__(self, weights, revision):
        super().__init__(weights)
        check(shutil.disk_usage(BASE).free > 22*2**30, "mixed export space")
        self.path = Path(tempfile.mkdtemp(dir=BASE, prefix="row-lut-"))
        print("mixed output", self.path, flush=True)
        self.revision = revision
        self.layers = []
        self.header = ["row-lut-v1 40 256 2048 512"]
        shutil.copyfile(OVERLAY/"row-signs.bin", self.path/"row-signs.bin")
        self.file = self.path/"experts.bin"

    def load(self, routed):
        super().load(routed)
        layer = routed.index
        check(layer == len(self.layers), "mixed layer order")
        mask = 3 if self.start <= layer < self.stop else 0
        stride = self.stride - (65536 if mask else 0)
        sha = hashlib.sha256()
        with self.file.open("xb" if not layer else "ab") as out:
            start = out.tell()
            self.header.append(f"{layer} {start} {stride} {4 if layer<5 else 6} {mask}")
            for expert in range(256):
                pos = self.base + self.stride*expert
                original = memoryview(self.data[pos:pos+self.stride])
                if mask:
                    for part in ("gate", "up"):
                        book = self.books["lut4"]
                        codes, scale, _, _ = self.fit_book(routed, part, expert, book)
                        words, _ = pack_lut(codes, book)
                        unit = scale.astype("<f2")
                        check(np.array_equal(unit.astype("f"), scale), "mixed scale")
                        value = words.tobytes()+unit.tobytes()
                        check(len(value)==525312, "mixed projection")
                        sha.update(value)
                        out.write(value)
                    original = original[2*GATE:]
                sha.update(original)
                out.write(original)
                check(out.tell()==start+(expert+1)*stride, "mixed record offset")
        self.layers.append((start, stride, sha.hexdigest()))
        print("mixed layer", layer, *self.layers[-1], flush=True)

    def verify_files(self):
        check(len(self.layers)==40 and self.file.stat().st_size==19256049664, "mixed extent")
        check((self.path/"row-signs.bin").read_bytes()==self.table.tobytes(), "mixed rotations")
        with self.file.open("rb") as src:
            for start, stride, digest in self.layers:
                check(src.tell()==start, "mixed offset")
                sha = hashlib.sha256()
                for _ in range(256):
                    record = src.read(stride)
                    check(len(record)==stride, "short record")
                    sha.update(record)
                check(sha.hexdigest()==digest, "mixed layer readback")
            check(not src.read(1), "mixed trailing bytes")
        (self.path/"native_experts.txt").write_text("\n".join(self.header)+"\n")
        self.files = {}
        for name in ("native_experts.txt","experts.bin","row-signs.bin"):
            with (self.path/name).open("rb") as f:
                self.files[name] = hashlib.file_digest(f,"sha256").hexdigest()

    def finish(self):
        record = dict(revision=self.revision, source=READY, files=self.files)
        data = json.dumps(record, sort_keys=True, indent=2).encode()
        with (self.path/"ready.json").open("xb") as f:
            f.write(data)
        print("mixed ready", hashlib.sha256(data).hexdigest(), record, flush=True)


MIXED_PATH = BASE/"row-lut-kxv8911m"
MIXED_READY = "d0d57c50c354ec6b36eb2b842e570c64c24b71c2af84409ee8100c4fbb31d848"


class Physical(Mixed):
    """Use only the exported bytes as expert weights in the quality pass."""
    def __init__(self, weights):
        super().__init__(weights)
        self.data = np.memmap(MIXED_PATH/"experts.bin", dtype="u1", mode="r")
        self.table = np.fromfile(MIXED_PATH/"row-signs.bin", dtype="<f4").reshape(40,2560)
        lines = (MIXED_PATH/"native_experts.txt").read_text().splitlines()
        check(len(lines)==41 and lines[0]=="row-lut-v1 40 256 2048 512", "mixed header")
        self.offsets = []
        offset = 0
        for l in range(40):
            short = self.start <= l < self.stop
            stride = (1677312 if l < 5 else 1939456) - (65536 if short else 0)
            check(lines[l+1]==f"{l} {offset} {stride} {4 if l<5 else 6} {3 if short else 0}", "mixed stride")
            self.offsets.append((offset, stride, 525312 if short else GATE))
            offset += 256*stride
        check(offset==len(self.data)==19256049664, "mixed file extent")

    def load(self, routed):
        super().load(routed)
        self.base, self.stride, self.gate = self.offsets[routed.index]

    def encode(self, routed, part, e):
        if not self.selected(routed, part):
            return super().encode(routed, part, e)
        codes, scale = self.stored(part,e)
        if part not in self.checked:
            ref, units, _, _ = self.tail_reference(routed, part, e)
            check(np.array_equal(codes,ref) and np.array_equal(scale,units), "physical refit")
        return codes, scale, None, 4

    def stored(self, part, e):
        from tag_free import restore_lut
        pos = self.base+int(e)*self.stride+int(part=="up")*self.gate
        words = self.data[pos:pos+524288].view("<u4")
        scale = self.data[pos+524288:pos+self.gate].view("<f2").astype("f")
        check(scale.size==512 and np.isfinite(scale).all() and (scale>=2**-14).all(), "physical scale")
        book = np.array([-22,-16,-12,-9,-7,-5,-3,-1,1,3,5,7,9,12,16,22], dtype="i2")
        codes = restore_lut(words, book, 512, 2048)
        return codes, scale
