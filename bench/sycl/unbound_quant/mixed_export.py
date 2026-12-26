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
