"""Read-only Unbound mixed gate fixture for the SYCL panel. Repository LICENSE."""
from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from gguf_reader import GGUFFile

MODEL = Path.home() / ".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M"
SOURCE = MODEL / "Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf"
TRUNK = MODEL / "strata-v0229/trunk40.gguf"
INDEX = TRUNK.parent / "pack/native_experts.txt"
DIGESTS = {
    SOURCE: "fe484b6fa33a1e400ad4fc07b7c997a666137cb023dbd02de165f931754f625d",
    TRUNK: "2bef11355d7e900ccb6cbaaf43bdd5c292a14ebbd6261a7cda252af0e83bd6cd",
    INDEX: "db9b6fa613cc32d46824fa1718ecae83e87e47f8e76777d3f083179a68c3d7a8",
}
ROLES = ("gate", "up", "down")


def require(test, detail):
    if not test:
        raise ValueError(detail)


@dataclass(frozen=True)
class Projection:
    path: Path
    kind: int
    offset: int
    stride: int

    def span(self, expert):
        require(0 <= expert < 256, expert)
        return self.offset + expert * self.stride, self.stride


def projections(path):
    reader = GGUFFile(path)
    tensors = {t.name: t for t in reader.tensors}
    require(len(tensors) == len(reader.tensors), "duplicate tensor")
    end = path.stat().st_size
    result = []
    for layer in range(40):
        parts = []
        for role in ROLES:
            t = tensors[f"blk.{layer}.ffn_{role}_exps.weight"]
            shape = [512, 2048, 256] if role == "down" else [2048, 512, 256]
            stride = {8: 1114112, 12: 589824, 14: 860160}[t.type_id]
            offset = reader.data_start + t.offset
            require(t.shape == shape and t.expected_bytes() == 256 * stride and
                    offset % 32 == 0 and offset + 256 * stride <= end, t.name)
            parts.append(Projection(path, t.type_id, offset, stride))
        result.append(tuple(parts))
    return result


def mixed_layout(source, trunk, lines):
    require(len(lines) == len(source) == len(trunk) == 40, "layer count")
    base = 0
    mixed = []
    for i, (raw, packed, line) in enumerate(zip(source, trunk, lines)):
        gate, up, down = packed
        size = sum(p.stride for p in packed)
        expected = [i, gate.kind, down.kind, base, size, gate.offset, up.offset, down.offset]
        require(list(map(int, line.split())) == expected and gate.kind == up.kind, (i, line))
        base += size * 256
        kinds = tuple(p.kind for p in raw)
        if i < 10:
            require(kinds == (12, 14, down.kind) and up.kind == 8, i)
            mixed.append((raw[0], up, down))
        else:
            expected = (14, 8, down.kind) if i == 39 else (gate.kind, up.kind, down.kind)
            require(kinds == expected and (i != 39 or gate.kind == 8), i)
            mixed.append(packed)
    return mixed


def validate(groups=False):
    for path, digest in DIGESTS.items():
        with path.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, path)
    raw, trunk = projections(SOURCE), projections(TRUNK)
    lines = INDEX.read_text().splitlines()[1:]
    mixed = mixed_layout(raw, trunk, lines)
    if groups:
        for layer, parts in enumerate(mixed[:10]):
            for start in range(0, 256, 32):
                print(layer, start, *(p.span(start)[0] for p in parts), parts[2].stride // 512)
        return
    for column in range(8):
        bad = lines.copy()
        fields = bad[9].split()
        fields[column] = str(int(fields[column]) + 1)
        bad[9] = " ".join(fields)
        try:
            mixed_layout(raw, trunk, bad)
        except ValueError:
            continue
        raise AssertionError(column)
    # Check the two GGUFs independently, including every unchanged expert payload.
    digest = hashlib.sha256()
    identical = converted = total = 0
    with SOURCE.open("rb") as a, TRUNK.open("rb") as b:
        for layer, parts in enumerate(mixed):
            for expert in range(256):
                for role, part in enumerate(parts):
                    r, t = raw[layer][role], trunk[layer][role]
                    a.seek(r.offset + expert * r.stride)
                    b.seek(t.offset + expert * t.stride)
                    x, y = a.read(r.stride), b.read(t.stride)
                    require(len(x) == r.stride and len(y) == t.stride, (layer, expert))
                    if r.kind == t.kind:
                        require(x == y, (layer, role, expert))
                        identical += 1
                    else:
                        converted += 1
                    payload = x if layer < 10 and role == 0 else y
                    require(part == (r if layer < 10 and role == 0 else t), (layer, role))
                    require(part.span(expert) == ((a if part.path == SOURCE else b).tell() - len(payload), len(payload)), part)
                    digest.update(payload)
                    total += len(payload)
    require((identical, converted, total) == (99*256, 21*256, 21690843136-1342177280), total)
    print(identical, converted, total, digest.hexdigest())
    print(Counter(tuple(p.kind for p in layer) for layer in mixed))


if __name__ == "__main__":
    rev, *options = sys.argv[1:]
    require(options in ([], ["--groups"]), options)
    git = lambda *args: subprocess.check_output(["git", *args], cwd=ROOT).strip()
    require(git("rev-parse", "HEAD") == git("rev-parse", "@{u}") == rev.encode(), rev)
    require(not git("status", "--porcelain"), "dirty worktree")
    with Path(sys.executable).open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() ==
                "6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410", "python")
    validate(bool(options))
