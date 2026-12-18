"""Generate the two-shard descriptor and test the panel's real host parser."""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from q4_mixed_layout import ROOT, SOURCE, TRUNK, DIGESTS, INDEX, mixed_layout, projections
from q4_residency_failure import ENV, PINS, BASE, check, sha

TREE = BASE / "qwen4-arc-0178-opt-panel"
BUILD = Path.home() / ".local/state/strata-sycl/qwen4-arc-0178-opt-panel/build"
PATCHES = [HERE / n for n in ("43-qwen4-mixed-layout.patch","45-qwen4-mixed-cpu.patch")]
QUANT = BUILD / "libstrata_quant.a"
GEO = BUILD / "strata_geometry"
LIB = Path("/opt/intel/oneapi/compiler/2026.2/lib")
FILES = [INDEX, SOURCE, TRUNK]


def descriptor(parts):
    shard = os.path.relpath(SOURCE, TRUNK.parent)
    check(not any(c in shard for c in " ,\t\n"), shard)
    rows = []
    total = 0
    for i, (g, u, d) in enumerate(parts):
        pair = str(g.kind) if g.kind == u.kind else f"{g.kind}/{u.kind}"
        size = g.stride + u.stride + d.stride
        col = f" {shard},," if g.path == SOURCE else ""
        rows.append(f"{i} {pair} {d.kind} {total} {size} {g.offset} {u.offset} {d.offset}{col}")
        total += size * 256
    check(total == 20348665856, total)
    header = f"# strata native experts v4: layer gate/up down offset bytes go uo do shard (n_expert 256, total {total})"
    return "\n".join([header, *rows, ""])


def verify(rev):
    def git(path, *args):
        return subprocess.check_output(["git", *args], cwd=path, env=ENV)
    check(git(ROOT, "rev-parse", "HEAD", "@{u}").split() == [rev.encode()]*2 and
          not git(ROOT, "status", "--porcelain"), "controller")
    check(git(TREE, "rev-parse", "HEAD").strip() == b"3c18849d1ec6a9d737c05a691b0f339f502da6e5" and
          sha(git(TREE, "diff", "--cached", "--binary")) ==
          "6f44b954ce1fe2f03522c15a905979bce6efd7be61b196be0ba52e367b8c4c99" and
          not git(TREE, "diff") and not git(TREE, "ls-files", "--others", "--", "engine/include",
                                           "engine/src/kernels/cpu", "engine/third_party/ggml", "engine/sycl/include"), "panel")
    check((BUILD.parent / "build-revision").read_text().strip() == "5561b5de7190d9a0ace10b77c3a3959e3d32326f", "G24")
    return [(p.stat().st_ino,p.stat().st_size,p.stat().st_ctime_ns) for p in FILES]


def main(rev):
    check(sys.executable == "/usr/bin/python3", "python")
    stamp = verify(rev)
    for path, digest in {**PINS, "/usr/bin/patch": "fddc0deb3d3ddc0ab68670b10b1da2d32ff36d1218a214595ddb7f5a33a2ab86",
                         LIB / "libirc.a": "182aeaab931a9802ac7d2f950bc525828bcdaa5d9104b5fc6477cb5c81e7af03",
                         LIB / "libimf.so": "9719b3f27190525761f2b8fd999e51da668a9ca0af2b5706de677d7517fe916a",
                         LIB / "libsvml.so": "999f130b17e1fe405d738f22202c00f92fbce86139e2b9c9c3f6068e5cd2a582",
                         LIB / "libintlc.so.5": "40430265fd3f5345385efe89dfcb14a552b13d012df208b189b309704b4c2f48",
                         QUANT: "cc3d98a3e663027be0156dd96cf32c441779a550033e2164b31b761f13e9fb72",
                         GEO / "strata/core/geometry_selected.hpp": "9c24bc264428144c8248ecfcbd9628509a5ba536caaf784bef8d0e70ecc96278"}.items():
        check(sha(Path(path).read_bytes()) == digest, path)
    with tempfile.TemporaryDirectory(prefix="q4-parser-") as tmp:
        root = Path(tmp)
        for patch in PATCHES:
            for line in patch.read_text().splitlines():
                if line.startswith("--- a/"):
                    name = line[6:]
                    (root/name).parent.mkdir(parents=True, exist_ok=True)
                    if not (root/name).exists():
                        shutil.copyfile(TREE/name, root/name)
            subprocess.run(["/usr/bin/patch","-p1","--fuzz=0","--batch","-i",patch], cwd=root, env=ENV, check=True)
        exe = root / "loader"
        engine = TREE / "engine"
        cpu = engine / "src/kernels/cpu"
        subprocess.run(["/usr/bin/g++","-std=c++20","-O2","-ffunction-sections","-fdata-sections",
                        "-DSTRATA_NATIVE_EXPERTS","-DSTRATA_OWN_CPU_QUANT","-DSTRATA_Q6K_EXPERTS",
                        "-I",root/"engine/include","-I",GEO,"-I",engine/"third_party/ggml","-I",engine/"sycl/include","-I",engine/"include",
                        HERE/"q4_mixed/loader.cpp",root/"engine/src/kernels/cpu/expert_layout.cpp",
                        root/"engine/src/kernels/cpu/native_expert.cpp",
                        root/"engine/src/kernels/cpu/q4_decode_mixed.cpp",
                        "-mavx2","-mf16c","-mfma","-ffp-contract=off","-fno-associative-math",
                        cpu/"tq_cpu.cpp",cpu/"hadamard.cpp",QUANT,"-no-pie","-Wl,--gc-sections",
                        LIB/"libirc.a",LIB/"libimf.so",LIB/"libsvml.so",LIB/"libintlc.so.5","-o",exe],
                       cwd=root, env=ENV, check=True, timeout=90)
        digest = sha(exe.read_bytes())
        print("loader", exe.stat().st_size, digest, flush=True)
        for p, model_digest in DIGESTS.items():
            with p.open("rb") as stream:
                check(hashlib.file_digest(stream, "sha256").hexdigest() == model_digest, p)
        raw, trunk = projections(SOURCE), projections(TRUNK)
        mixed = mixed_layout(raw, trunk, INDEX.read_text().splitlines()[1:])
        text = descriptor(mixed)
        print("descriptor", sha(text.encode()), flush=True)

        def run(data, layers=None):
            check(stamp == verify(rev) and sha(exe.read_bytes()) == digest, "inputs")
            if data:
                (root/INDEX.name).write_text(data)
            r = subprocess.run([exe, root if data else INDEX.parent, "mixed" if data else "legacy"],
                               env=dict(ENV,LD_LIBRARY_PATH=str(LIB),Q4_NATIVE=str(TRUNK)), capture_output=True, timeout=10)
            if layers is None:
                check(r.returncode == 2 and r.stderr, r)
                return
            check(r.returncode == 0 and len(r.stdout.splitlines()) == 40, r)
            base = 0
            for i, (g, u, d) in enumerate(layers):
                size = g.stride + u.stride + d.stride
                check(list(map(int,r.stdout.splitlines()[i].split())) ==
                      [i,g.kind,u.kind,d.kind,base,size,g.stride,g.stride+u.stride,g.offset,u.offset,d.offset], i)
                base += size*256
            print("accepted", base)
        run(None, trunk)
        run(text, mixed)
        for old, new in [("12/8","8/8"),("12/8","12/14"),("12/8","12"),("v4:","v3:"),
                         ("12/8 14","12/8 8"),("12/8 14 0","12/8 14 1"),
                         ("../"+SOURCE.name+",,",",,")]:
            check(old in text, old)
            run(text.replace(old,new,1))
        check(stamp == verify(rev) and sha(exe.read_bytes()) == digest, "retirement")
        print("PASS 80 layers 7 invalid")


if __name__ == "__main__":
    main(sys.argv[1])
