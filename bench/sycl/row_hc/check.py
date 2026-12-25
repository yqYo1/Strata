"""Unbound layer-local HC reconstruction. No model writes or timing."""
import fcntl
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_int"))
from run import IC, LOCK, ROOT, check, command, digest, env, git, guard

PACK = Path.home()/".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M/strata-v0229"
TRUNK = PACK/"trunk40.gguf"
DENSE = PACK/"pack/dense.bin"
INDEX = PACK/"pack/index.txt"
DATA = {
    TRUNK: "2bef11355d7e900ccb6cbaaf43bdd5c292a14ebbd6261a7cda252af0e83bd6cd",
    DENSE: "63240607176a3a75d1553fd8d65c3c7064570caa0dd2f579010626a0659560e5",
    INDEX: "e0e286ad435fabba6f0cad632e6ed31aa0bd0506930bc4623df618f1285874e2",
}


def inputs():
    guard(overlay=True)
    for p in [HERE/"check.py", HERE/"check.cpp", HERE/"prefill.hpp", HERE/"decode.hpp", ROOT/"tools/gguf_reader.py"]:
        check(git(ROOT, "show", sys.argv[1]+":"+str(p.relative_to(ROOT))) == p.read_bytes(), p)


def offsets():
    sys.path.insert(0, str(ROOT/"tools"))
    from gguf_reader import GGUFFile
    gg = GGUFFile(TRUNK)
    tensors = {t.name: t for t in gg.tensors}
    lines = [line.split() for line in INDEX.read_text().splitlines() if ".hc_" in line]
    index = {row[0]: row for row in lines}
    check(len(tensors) == len(gg.tensors) and len(index) == len(lines), "duplicate name")
    pairs = []
    for layer in range(40):
        for half in ("attn", "ffn"):
            for part, dims in (("down", [8192, 256]), ("up", [256, 8192])):
                name = f"blk.{layer}.hc_{half}_{part}.weight"
                t, row = tensors[name], index[name]
                check(t.shape == dims and t.type_name == "Q8_0" and
                      t.expected_bytes() == 65536 * 34, name)
                check(row[1:3] == ["0", "4"] and row[3:5] == row[5:7] and
                      int(row[4]) == 4194304 and list(map(int, row[7:9])) == dims, name)
                pairs.append((gg.data_start + t.offset, int(row[3])))
    for col, size, path in ((0, 65536*34, TRUNK), (1, 4194304, DENSE)):
        starts = sorted(pair[col] for pair in pairs)
        check(starts[0] >= 0 and starts[-1]+size <= path.stat().st_size and
              all(b-a >= size for a,b in zip(starts, starts[1:])), path)
    return "".join(f"{a} {b}\n" for a,b in pairs).encode()


def main():
    inputs()
    stamps = {p:p.stat() for p in DATA}
    for p, expected in DATA.items():
        check(digest(p) == expected, p)
    table = offsets()
    tmp = Path(tempfile.mkdtemp(prefix="strata-row-hc-"))
    binary = tmp/"component"
    environment = env()
    print(sys.argv[1], tmp, hashlib.sha256(table).hexdigest(), flush=True)
    command([IC+"/bin/icpx", "-O3", "-std=c++20", "-march=znver3",
             "-fp-model=precise", "-ffp-contract=off", "-fsycl", "-fsycl-targets=spir64_gen",
             "-fsycl-device-code-split=per_kernel", "-Xsycl-target-backend=spir64_gen",
             "-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt",
             HERE/"check.cpp", "-o", binary], tmp, environment, 240)
    record = binary.stat().st_size, digest(binary)
    print("built", record, flush=True)
    inputs()
    for p, old in stamps.items():
        now = p.stat()
        check((old.st_dev, old.st_ino, old.st_size, old.st_ctime_ns) ==
              (now.st_dev, now.st_ino, now.st_size, now.st_ctime_ns), p)
    check(offsets() == table and (binary.stat().st_size, digest(binary)) == record, "identity")
    subprocess.run([binary, TRUNK, DENSE], cwd=tmp, input=table, env=environment,
                   timeout=180, check=True)


if __name__ == "__main__":
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
