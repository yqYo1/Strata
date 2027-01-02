"""Compare isolated serial TG dense Q8_0 projections on the registered G25 recipe."""

import fcntl
from hashlib import sha256
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import draft_projection as recipe
from draft_projection import BUILD, SOURCE, ROOT, LOCK, check, command, env, git, digest

FILES = ("dense_graph.cpp", "dense_graph.py", "dense_tg.hpp")
SOURCES = {
    "src/kernels/cuda/native_mmvq.dp.cpp": "7acc1c7ff9e648d5c0cb312a62941f9f952afc3b3951cae72ae18b182275cf28",
    "src/kernels/cuda/shared_expert.dp.cpp": "7edf74a0eecc57662bb69972c0046ebc9e0c379a260233d1c63d2f09bc7c5f6c",
    "src/kernels/cuda/weight_permute.dp.cpp": "8a93393cf944242bf8397ea84a1041fa2d61489b02d66aa10e2aaffe87112ec1",
    "src/core/native_dense.cpp": "8d1dafb9233d1a0c5540de2b2f19686d5dd36078816b58a0946fd5ffa9eacbdf",
    "src/core/verify.cpp": "8ea9e483c8ba7c9346c716037d48c3356efb748c6cd2164369e0603beff0e21b",
    "include/b60_mtp_q8_cache.hpp": "8f7acff5465a0bb02a529a2974ea1bc00c060bcaa3d20a0c11f5d2fd2c440e46",
}
PACK = Path.home() / ".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M/strata-v0229/pack"
INDEX = "e0e286ad435fabba6f0cad632e6ed31aa0bd0506930bc4623df618f1285874e2"


def inventory():
    src = (PACK / "index.txt").read_bytes()
    check(sha256(src).hexdigest() == INDEX, "projection index")
    actual = {}
    for line in src.decode().splitlines():
        v = line.split()
        if v and v[0].startswith("blk.") and v[9] == "8":
            check(v[0] not in actual, "repeated tensor")
            actual[v[0]] = tuple(map(int, v[7:9]))
    check(actual.pop("blk.1.ple_key.weight") == (2048, 8192), "separate PLE")
    shared = {"ffn_gate_shexp": (2048, 512), "ffn_up_shexp": (2048, 512), "ffn_down_shexp": (512, 2048)}
    gdn = {"attn_qkv": (2048, 8192), "attn_gate": (2048, 4096), "ssm_out": (4096, 2048)}
    qsa = {"attn_k": (2048, 512), "attn_v": (2048, 512), "attn_q": (2048, 8192), "attn_output": (4096, 2048)}
    for layer in range(40):
        for key, dims in ((qsa if layer % 4 == 3 else gdn) | shared).items():
            check(actual.pop(f"blk.{layer}.{key}.weight") == dims, "projection geometry")
    check(not actual, "unaccounted tensors")


def inputs():
    for name in FILES:
        path = HERE / name
        check(path.read_bytes() == git(ROOT, "show", f"{sys.argv[1]}:{path.relative_to(ROOT)}"), name)
    for name, expected in SOURCES.items():
        check(digest(SOURCE / "engine/sycl" / name) == expected, name)
    inventory()
    build, link = recipe.inputs()
    lines = subprocess.check_output(
        ["/usr/bin/ninja", "-t", "commands", "strata"], cwd=BUILD, timeout=30
    ).splitlines(keepends=True)
    (line,) = [s for s in lines if s.endswith(b"/native_mmvq.dp.cpp\n")]
    check(sha256(line).hexdigest() == "a0ef212edf174eb45cd625087c902dffe794d3821aad3da51db1c52720d3e69f",
          "dense command")
    args = shlex.split(line.decode())
    check(args[:args.index("-MD")] == build, "dense flags")
    return build, link


def comparisons(arms):
    for arm in arms[1:]:
        yield -1, arm
        if arm:
            if arm & 8:
                # Compact DPAS requires fixed T2.
                yield arm ^ 8, arm
            for bit in (1, 2, 4):
                if arm & bit and (arm ^ bit) in arms:
                    yield arm ^ bit, arm
            if arm.bit_count() > 1:
                yield 0, arm


def analyze(output):
    lines = iter(output.splitlines())
    label, n, total = next(lines).split()
    check((label, n) == ("timer", "8192") and int(total) > 0, "timer")
    check(next(lines) == "shapes 250 160 1492910080 599040 391680 665600", "shapes")
    floor = 1 << 63
    word, *items = next(lines).split()
    words, differing, vs_w, vs_x, ambiguous = map(int, items)
    check(word == "contract" and words == 16384 and 0 <= ambiguous <= differing and
          0 < min(differing, vs_w, vs_x) <= max(differing, vs_w, vs_x) <= words, "rounding evidence")
    # The independent register order was separate, fused, activation first, weight first.
    check(differing == 9248 and ambiguous == 688, "separate and ambiguous counts")
    check(vs_x == 10122 and vs_w == 10159, "activation and weight association counts")
    for t in (2, 3, 4):
        arms = list(range(-1, 8))
        if t == 2:
            arms.extend(range(12, 16))
        size = len(arms)

        def equal(pattern):
            expected = f"equal {t} {pattern} {size} {t * 665600} {t * 250 * 9}"
            check(next(lines) == expected, "output proof")

        equal(1)
        equal(0)
        samples = [{arm: [] for arm in arms} for _ in range(2)]
        for rep in range(2):
            for rev, runs in enumerate(samples):
                for row in range(size):
                    for col in range(size):
                        i = (row + col) % size
                        arm = arms[size - 1 - i if rev else i]
                        word, *fields = next(lines).split()
                        prefix = list(map(int, fields[:7]))
                        wall, user, system, nv, ni = map(int, fields[7:])
                        check(word == "batch" and prefix == [t, rep, rev, row, col, arm, 4]
                              and wall >= 2_000_000 and min(user, system, nv, ni) >= 0, "batch")
                        floor = min(floor, wall)
                        runs[arm].append(wall / 4000)
        equal(0)
        eligible = set(arms[2:])
        for rev, runs in enumerate(samples):
            print("median us", t, rev, *(round(median(r), 3) for r in runs.values()))
            for old, new in comparisons(arms):
                ds = [a - b for a, b in zip(runs[old], runs[new], strict=True)]
                wins = sum(d > 0 for d in ds)
                check(len(ds) == 2 * size, "paired")
                if wins <= size or median(ds) <= 0 or median(runs[new]) >= median(runs[old]):
                    eligible.discard(new)
                print("gain us", t, rev, old, new, round(median(ds), 3), wins)
        print("eligible", t, sorted(eligible))
        winner = min(sorted(eligible), key=lambda m: median(samples[0][m] + samples[1][m]), default=-1)
        print("selection", t, winner, median(samples[0][winner] + samples[1][winner]))
    check(next(lines, None) is None and 2000 * int(total) / 8192 < floor, "coverage / overhead")
    print("minimum ns", floor)


def trial():
    build, link = inputs()
    environment = env()
    environment.pop("UR_ENABLE_LAYERS")
    environment.pop("UR_LOG_VALIDATION")
    with tempfile.TemporaryDirectory(prefix="strata-row-dense-") as tmp:
        def validate():
            check(inputs() == (build, link), "recipe")

        validate()
        obj = Path(tmp) / "dense.o"
        target = Path(tmp) / "component"
        compile_line = build + ["-c", HERE / "dense_graph.cpp", "-o", obj]
        print(command(compile_line, BUILD, environment, 600))
        before = digest(obj)
        validate()
        check(digest(obj) == before, "link inputs")
        args = link.copy()
        args[args.index("CMakeFiles/strata.dir/src/program/generate.cpp.o")] = obj
        args[args.index("strata")] = target
        print(command(args, BUILD, environment, 600))

        def identity():
            validate()
            return digest(obj), target.stat().st_size, digest(target)

        record = identity()
        print("component", sys.argv[1], record, flush=True)
        check(record[0] == before and identity() == record, "build identity")

        def execute(*args):
            check(identity() == record, 'launch')
            start = int(time.time())
            p = subprocess.run(
                [target, *args],
                cwd=tmp,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=900,
            )
            check(len(p.stdout) < 1 << 20, "output limit")
            out = p.stdout.decode()
            print(out, end="", flush=True)
            same = identity() == record
            journal = command(
                ["journalctl", "-k", "--since", f"@{start}", "--quiet", "--no-pager"], tmp, environment, 20
            )
            check(
                not re.search(
                    r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)",
                    journal,
                    re.I,
                ),
                journal[:500],
            )
            check(same and p.returncode == 0, "component execution")
            return out

        analyze(execute())
        print("dense graph checks complete")


if __name__ == "__main__":
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial()
