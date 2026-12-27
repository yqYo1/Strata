"""Run offline quality checks from this exact revision with -IB and one BLAS thread."""
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def verify(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def guard():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO)
    rev = git("rev-parse", "HEAD").decode().strip()
    verify(sys.argv[1:] in ([rev], [rev, "--prefix"], [rev, "--wait-shards"], [rev, "--promotions"],
                           [rev, "--row-prefix"], [rev, "--row"], [rev, "--row-packet"], [rev, "--row-export"],
                           [rev, "--packed-check"], [rev, "--tag-free"], [rev, "--mixed-lut"], [rev, "--mixed-export"],
                           [rev, "--physical"], [rev, "--japanese"], [rev, "--refit-check"],
                           [rev, "--refit-ja"], [rev, "--refit-multi"], [rev, "--head-check"],
                           [rev, "--head-ja"], [rev, "--head-multi"]),
           "expected source revision and valid evaluation mode")
    verify(sys.flags.isolated and sys.dont_write_bytecode, "use -IB")
    paths = git("ls-files", "--", str(HERE.relative_to(REPO)), "tools/gguf_reader.py",
                "docs/QWEN4_ARC.md").decode().splitlines()
    verify({p.name for p in HERE.glob("*.py")} == {Path(s).name for s in paths if (REPO/s).parent == HERE
                                                  and s.endswith(".py")}, "untracked Python input")
    for s in paths:
        verify((REPO/s).read_bytes() == git("show", f"{rev}:{s}"), s)
    verify(digest(Path(sys.executable)) == "6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410",
           "python")
    for name, expected in {"torch": "2.15.0+cpu", "transformers": "5.27.1", "numpy": "2.5.5",
                           "llvmlite": "0.50.0", "numba": "0.68.1", "safetensors": "0.8.0",
                           "tokenizers": "0.23.3", "gguf": "0.19.0"}.items():
        verify(version(name) == expected, name)
    for name, expected in {"HF_HUB_OFFLINE": "1", "OPENBLAS_NUM_THREADS": "1",
                           "NUMBA_NUM_THREADS": "6", "OMP_NUM_THREADS": "6"}.items():
        verify(os.environ.get(name) == expected, name)
    print("verified source", rev, flush=True)


if __name__ == "__main__":
    guard()
    sys.path[:0] = [str(HERE), str(REPO/"tools")]
    refit = sys.argv[-1] in ("--refit-ja","--refit-multi")
    headed = sys.argv[-1] in ("--head-ja", "--head-multi")
    if headed or sys.argv[-1] == "--head-check":
        import head_fit
        head_fit.reference()
        if not headed:
            if os.environ.get('STRATA_HEAD_DATA'):
                head_fit.synthetic()
            guard()
            sys.exit(0)
    if refit or sys.argv[-1]=="--refit-check":
        import lut_refit
        lut_refit.reference_checks()
        if not refit:
            guard()
            sys.exit(0)
    from full_model import evaluate, hf
    from full_weights import ROOT, SHARDS
    verify(digest(Path(hf.__file__)) == "6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce",
           "decoder")
    prefix = sys.argv[-1] in ("--prefix", "--row-prefix")
    checks = dict(zip(SHARDS, ("fe484b6fa33a1e400ad4fc07b7c997a666137cb023dbd02de165f931754f625d",
                               "4efe6316660dd33f098820555c7f94b5c4d8c895421185b228314be08c8fd651")))
    for line in (HERE/"bf16.sha256").read_text().splitlines():
        sha, path = line.split()
        if prefix and path.endswith(".safetensors") and int(path[6:11]) not in (11, 12, 31, 32, 33):
            continue
        checks[ROOT/path] = sha
    verify(len(checks) == (10 if prefix else 38), "file count")
    promoted = sys.argv[-1] == "--promotions"
    if promoted:
        from promotions import TRUNK
        checks[TRUNK] = "2bef11355d7e900ccb6cbaaf43bdd5c292a14ebbd6261a7cda252af0e83bd6cd"
    if sys.argv[-1] == "--row-export":
        from tokenizers import Tokenizer
        vocab = ROOT/"tokenizer-compat/tokenizer.json"
        verify(digest(vocab) == checks[vocab], "tokenizer")
        tok = Tokenizer.from_file(str(vocab))
        texts = (HERE/"heldout.txt").read_text().strip().split("\n---\n")
        lengths = [len(tok.encode(x,add_special_tokens=False).ids) for x in texts]
        print("heldout lengths", lengths, flush=True)
        verify(len(lengths)==12 and min(lengths)>=112, "heldout lengths")
    expanded = None
    tag_free = sys.argv[-1] in ("--tag-free", "--mixed-lut")
    japanese = sys.argv[-1] in ("--japanese","--refit-ja","--head-ja")
    physical = japanese or refit or headed or sys.argv[-1]=="--physical"
    if tag_free or physical or sys.argv[-1] in ("--packed-check", "--mixed-export"):
        from tokenizers import Tokenizer
        from row_recheck import passages, preflight, OVERLAY, READY
        preflight()
        import json
        vocab = ROOT/"tokenizer-compat/tokenizer.json"
        verify(digest(vocab)==checks[vocab], "tokenizer")
        prior = []
        for name in ("windows", "heldout", "calibration"):
            prior.extend((HERE/(name+".txt")).read_text().strip().split("\n---\n"))
        tok = Tokenizer.from_file(str(vocab))
        expanded = passages(tok, prior)
        if japanese:
            from row_recheck import japanese_passages
            expanded = japanese_passages(tok, prior, expanded)
        ready = OVERLAY/"ready.json"
        verify(digest(ready)==READY,"ready")
        checks[ready] = READY
        manifest = json.loads(ready.read_bytes())
        verify(set(manifest["files"])=={"experts.bin","native_experts.txt","row-signs.bin"}, "packed files")
        for name, sha in manifest["files"].items():
            checks[OVERLAY/name] = sha
    if physical:
        from mixed_export import MIXED_PATH, MIXED_READY
        ready = MIXED_PATH/"ready.json"
        verify(digest(ready)==MIXED_READY, "mixed ready")
        checks[ready] = MIXED_READY
        manifest = json.loads(ready.read_bytes())
        verify(manifest["source"]==READY and manifest["revision"]=="309dbe01c4d2b04000a5b8b253a1eef78dec5630",
               "mixed source")
        verify(set(manifest["files"])=={"experts.bin","native_experts.txt","row-signs.bin"}, "mixed files")
        for name, sha in manifest["files"].items():
            checks[MIXED_PATH/name] = sha
    stamps = {}
    deadline = time.monotonic() + 7200
    # Verify already downloaded weights first. Never access a partial shard.
    def order(path):
        if path.suffix != ".safetensors":
            return 0
        return 1 + (int(path.name[6:11]) - 11) % 33

    for path in sorted(checks, key=order):
        sha = checks[path]
        if sys.argv[-1] == "--wait-shards" and path.suffix == ".safetensors":
            while not path.exists() or Path(str(path)+".aria2").exists() or path.stat().st_size == 0:
                verify(time.monotonic() < deadline, ("download timeout", path))
                time.sleep(10)
        stat = path.stat()
        verify(not Path(str(path)+".aria2").exists() and digest(path) == sha, path)
        stamps[path] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        print("verified", path.name, flush=True)
    guard()
    capture = None
    if sys.argv[-1] == "--row-packet":
        from row_packet import Capture
        capture = Capture()
    export = None
    if sys.argv[-1] == "--row-export":
        from row_export import Export
        export = Export(sys.argv[1])
    writer = evaluate(prefix, promoted, physical or tag_free or sys.argv[-1] in ("--row-prefix", "--row", "--row-packet", "--row-export", "--packed-check"),
             capture, export, expanded, tag_free=tag_free, mixed=sys.argv[-1] == "--mixed-lut",
             mixed_export=sys.argv[1] if sys.argv[-1]=="--mixed-export" else None,
             physical=physical, japanese=japanese, refit=refit, headed=headed)
    for path, stamp in stamps.items():
        s = path.stat()
        verify((s.st_ino, s.st_size, s.st_mtime_ns) == stamp, path)
    guard()
    if sys.argv[-1]=="--mixed-export":
        writer.finish()
        sys.exit(0)
    if export is not None:
        export.finish()
    if capture is not None:
        capture.finish()
    else:
        print("prefix complete" if prefix else "quality complete")
