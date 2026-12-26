"""Check the committed mixed export against row-v1, AVX2 and both B570 phases."""
import fcntl
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_int"))
from run import ROOT, LOCK, IC, check, command, digest, env, git, guard

BASE = Path.home()/".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M"
ORIGINAL = BASE/"row-mmap-bondn7mq"
READY = "7c0ba39cfd96f9fe667e1015951889e29d1cc103c9733a82bf44d655768a349b"
MIXED = BASE/"row-lut-kxv8911m"
EXPORT = "309dbe01c4d2b04000a5b8b253a1eef78dec5630"
EXPECTED = "d0d57c50c354ec6b36eb2b842e570c64c24b71c2af84409ee8100c4fbb31d848"


def verify():
    guard(overlay=True)
    paths = git(ROOT, "ls-files", "bench/sycl/lut_probe", "docs/QWEN4_ARC.md").decode().splitlines()
    check(set(HERE.iterdir()) == {ROOT/p for p in paths if (ROOT/p).parent == HERE}, "local inputs")
    for path in paths:
        check((ROOT/path).read_bytes() == git(ROOT, "show", f"{sys.argv[1]}:{path}"), path)
    git(ROOT, "merge-base", "--is-ancestor", EXPORT, sys.argv[1])


def stamp(p):
    s = p.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def inputs():
    stamps = {}
    hashes = {}
    for root, sha in [(ORIGINAL, READY), (MIXED, EXPECTED)]:
        ready = root/"ready.json"
        stamps[ready] = stamp(ready)
        check(digest(ready) == sha, "manifest")
        manifest = json.loads(ready.read_bytes())
        if root == MIXED:
            check(manifest["revision"] == EXPORT and manifest["source"] == READY, "export source")
        files = manifest["files"]
        check(set(files)=={"experts.bin","native_experts.txt","row-signs.bin"}, "files")
        for name, identity in files.items():
            path = root/name
            stamps[path] = stamp(path)
            if name != "experts.bin":
                check(digest(path) == identity, name)
        hashes[root] = files
    check(hashes[MIXED]["row-signs.bin"] == hashes[ORIGINAL]["row-signs.bin"], "sign change")
    before, after = hashlib.sha256(), hashlib.sha256()
    with (ORIGINAL/"experts.bin").open("rb") as a, (MIXED/"experts.bin").open("rb") as b:
        for l in range(40):
            changed = 16 <= l < 32
            size = 1677312 if l < 5 else 1939456
            new = size - (65536 if changed else 0)
            for e in range(256):
                src, dst = a.read(size), b.read(new)
                check(len(src)==size and len(dst)==new, (l,e))
                before.update(src)
                after.update(dst)
                keep = 823296 if changed else size
                check(src[-keep:]==dst[-keep:], ("unchanged",l,e))
        check(not a.read(1) and not b.read(1), "payload tail")
    check(before.hexdigest()==hashes[ORIGINAL]["experts.bin"] and
          after.hexdigest()==hashes[MIXED]["experts.bin"], "payload hash")
    return stamps


def main():
    verify()
    import engine
    engine.inputs()
    rendered = engine.sources()
    generator = rendered[engine.CORE.parent/"program/generate.cpp"]
    for marker in ("groups.init(", "groups.first(ix)", "groups.last(ix)",
                   "row_owners.publish(slot,i)", "layout.blob_bytes(s.victim_layer)!=size",
                   "row ownership requires a fixed slot table", "ROWPUBLISHED ", "ROWREFILL ",
                   "ROWKEPT ", "ROWADJACENT ", "row logit sink", "c.backend=\"sycl-row\""):
        check(generator.count(marker)==1, marker)
    check(rendered[engine.CORE/"expert_source.cpp"].count("ROWPLAN ")==1, "row plan producer")
    check(rendered[engine.PREFILL].count("slot_room(slot)!=size_t(lay.blob_bytes(i/256))")==1,
          "prefill slot room")
    stamps = inputs()
    environment = env()

    def validate():
        verify()
        check(all(stamp(p)==s for p,s in stamps.items()), "file change")

    validate()
    with tempfile.TemporaryDirectory(prefix="strata-mixed-") as tmp:
        target = Path(tmp)/"component"
        host = Path(tmp)/"host.o"
        flags = [IC+"/bin/icpx", "-O3", "-std=c++20", "-march=znver3", "-fp-model=precise",
                 "-ffp-contract=off", "-I", ROOT/"include/strata/sycl"]
        print(command(flags+["-c", HERE/"mixed_host.cpp", "-o", host], tmp, environment, 120))
        obj = digest(host)
        validate()
        check(digest(host)==obj, "host object")
        print(command(flags+["-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-code-split=per_kernel",
                     "-Xsycl-target-backend=spir64_gen",
                     "-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt",
                     HERE/"mixed_gpu.cpp",host,"-o",target], tmp, environment, 240))

        def identity():
            validate()
            return digest(host), target.stat().st_size, digest(target)

        record = identity()
        print(sys.argv[1], record, flush=True)
        start = int(time.time())
        check(record[0]==obj and identity()==record, "component")
        out = command([target,MIXED], tmp, environment, 180)
        print(out, flush=True)
        check(identity()==record, "component changed")
        check(out.splitlines()==[
            f"parity {l} {1677312 if l<5 else 1873920 if 16<=l<32 else 1939456}"
            for l in range(40)], "parity coverage")
        journal = command(["journalctl","-k","--since",f"@{start}","--quiet","--no-pager"],
                          tmp, environment, 20)
        check(not re.search(r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)",
                            journal,re.I),journal[:500])


if __name__ == "__main__":
    with LOCK.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
