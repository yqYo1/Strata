"""Resident grouped projection proof and service screen, only for row-v1 TG."""

from hashlib import sha256
import fcntl
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lut_probe"))
import run_mixed as packed
from run import IC, ROOT, LOCK, check, command, env, git, digest

SOURCE = "d9570db907a07eb20ab0bc701adc828fba6550f1"
PLANS = 64
CYCLES = 8


def inputs():
    packed.verify()
    paths = git(ROOT, "ls-files", "bench/sycl/row_tg").decode().splitlines()
    check(set(HERE.iterdir()) == {ROOT / p for p in paths}, "TG component inputs")
    for path in paths:
        check((ROOT / path).read_bytes() == git(ROOT, "show", f"{sys.argv[1]}:{path}"), path)
    git(ROOT, "merge-base", "--is-ancestor", SOURCE, sys.argv[1])


def route_counts():
    # This is an aggregate histogram. It cannot reconstruct sequence locality.
    report = git(ROOT, "show", SOURCE + ":docs/QWEN4_ARC.md").decode()
    section = report.split("##### Route-conditioned host demand on row-v1")
    check(len(section) == 2, "distribution")
    windows = [0] * 8
    jobs = [[[0] * (t + 1) for t in range(8)] for _ in range(2)]
    for key, nwin, njobs in (("summary", 906, 409928), ("ja", 1023, 452460)):
        detail = section[1].split(f"**{key}**.")[1].split("\n**")[0]
        row = re.search(r"Counts at widths 1\.\.8 are\n([\d, ]+)\.", detail)
        widths = list(map(int, row[1].split(",")))
        check(len(widths) == 8 and sum(widths) == nwin, "window counts")
        windows = [x + y for x, y in zip(windows, widths, strict=True)]
        total = 0
        for g in range(2):
            data = re.findall(rf"^    1 {g} ([\d, /]+)$", detail, re.M)
            check(len(data) == 1, "job counts")
            for t, cell in enumerate(data[0].split(" / ")):
                for m, v in enumerate(map(int, cell.split(","))):
                    jobs[g][t][m] += v
                    total += v
                check(m == t, "triangle")
            check(t == 7, "widths")
        check(total == njobs, "resident total")
    return jobs, windows


def schedule():
    jobs, windows = route_counts()
    plan = []
    expected = {}
    for g, (l, n) in enumerate(((0, 5), (5, 35))):
        for w, counts in enumerate(jobs[g]):
            t = w + 1
            scale = n * windows[w]
            hist = [(PLANS * c + scale // 2) // scale for c in counts]
            groups = [[] for _ in range(PLANS)]
            for m in range(t, 0, -1):
                for _ in range(hist[m - 1]):
                    idx = min(range(PLANS), key=lambda i: (sum(groups[i]), i))
                    groups[idx].append(m)
            for group in groups if t == 1 else groups * 2:
                check(sum(group) <= t * 8, "oversize job")
                plan.append(" ".join(map(str, [len(group), *group])))
            expected[(l, t)] = hist
    wire = ("\n".join(plan) + "\n").encode()
    return wire, windows, expected


def order(t):
    n = 4 if t == 3 else 2
    for turn in range(2 * n):
        row = turn if turn < n else 2 * n - 1 - turn
        for phase in range(2):
            for c in range(n):
                arm = (row + (c if turn < n else n - 1 - c)) % n
                yield phase ^ (turn & 1), turn * n + c, arm * (1 if t <= 3 else 2), int(turn >= n)


def analyze(output, windows, expected):
    lines = iter(output.splitlines())
    summary = {}
    for (l, t), hist in expected.items():
        print("jobs", l, t, *hist)
        for shape in [1, 0] if t == 1 else [1, 0, 2]:
            tag, *rest = next(lines).split()
            check(tag == "shape", "shape marker")
            layer, width, kind, total, *observed = map(int, rest)
            check(
                (layer, width, kind) == (l, t, shape)
                and len(observed) == t
                and total == sum(i * f for i, f in enumerate(observed, 1)),
                "shape",
            )
            check(all(observed) if shape == 1 else observed == hist, "multiplicities")
            check(next(lines) == f"exact {l} {t} {shape}", "parity")
            if t == 1 or shape == 1:
                continue
            for down, seq, arm, side in order(t):
                tag, *fields, wall, cpu = next(lines).split()
                check(
                    tag == "time" and list(map(int, fields)) == [l, t, down, seq, arm, PLANS * CYCLES],
                    "time order",
                )
                wall, cpu = map(float, (wall, cpu))
                check(0 < wall < 1e8 and 0 < cpu < 1e8, "clock")
                summary.setdefault((shape, l, t, down, arm, side), []).append(wall / (PLANS * CYCLES))
    check(next(lines, None) is None, "excess output")
    for t in range(2, 9):
        for down in range(2):
            for a, b in [(0, 1), (0, 2), (0, 3), (1, 3), (2, 3)] if t == 3 else [(0, 1 if t == 2 else 2)]:
                for shape in (0, 2):
                    # Cost proxy for the same mixture of layers and T at every setting.
                    def est(arm, side):
                        return sum(
                            n * median(summary[shape, l, t, down, arm, side]) for l, n in ((0, 5), (5, 35))
                        )

                    delta = [est(a, i) - est(b, i) for i in range(2)]
                    print(
                        "saving_us",
                        shape,
                        t,
                        down,
                        a,
                        b,
                        *delta,
                        "weighted",
                        *(x * windows[t - 1] / sum(windows) for x in delta),
                        int(min(delta) > 0),
                    )


def main():
    inputs()
    wire, windows, expected = schedule()
    print("shape_sha256", sha256(wire).hexdigest(), windows, flush=True)
    stamps = packed.inputs()
    environment = env()
    # Keep parameter validation out of the wall samples. Use the same
    # Level Zero v2 adapter and queue defaults as the reference.
    environment.pop("UR_ENABLE_LAYERS")
    environment.pop("UR_LOG_VALIDATION")

    def validate():
        inputs()
        check(all(packed.stamp(p) == s for p, s in stamps.items()), "changed assets")
        check(schedule()[0] == wire, "changed work")

    validate()
    with tempfile.TemporaryDirectory(prefix="strata-row-three-") as tmp:
        target = Path(tmp) / "component"
        host = Path(tmp) / "host.o"
        flags = [
            IC + "/bin/icpx",
            "-O3",
            "-std=c++20",
            "-march=znver3",
            "-fp-model=precise",
            "-ffp-contract=off",
            "-I",
            ROOT / "include/strata/sycl",
        ]
        print(command(flags + ["-c", HERE / "three_cpu.cpp", "-o", host], tmp, environment, 120))
        obj = digest(host)
        validate()
        check(digest(host) == obj, "host input")
        print(
            command(
                flags
                + [
                    "-fsycl",
                    "-fsycl-targets=spir64_gen",
                    "-fsycl-device-code-split=per_kernel",
                    "-Xsycl-target-backend=spir64_gen",
                    "-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt",
                    HERE / "three_gpu.cpp",
                    host,
                    "-o",
                    target,
                ],
                tmp,
                environment,
                300,
            )
        )

        def identity():
            validate()
            return digest(host), target.stat().st_size, digest(target)

        record = identity()
        print(sys.argv[1], record, flush=True)
        check(record[0] == obj and identity() == record, "component")
        start = int(time.time())
        p = subprocess.run(
            [target, packed.ORIGINAL],
            input=wire,
            env=environment,
            cwd=tmp,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=480,
        )
        check(len(p.stdout) < 1 << 20, "output limit")
        out = p.stdout.decode()
        print(out, end="", flush=True)
        check(p.returncode == 0 and identity() == record, "execution")
        analyze(out, windows, expected)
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
        print("projection checks complete")


if __name__ == "__main__":
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
