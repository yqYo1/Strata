"""Decision support for directly recording Level Zero clocks in the TG verifier."""

import fcntl
from pathlib import Path
from statistics import median
import math
import re
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_int"))
from run import LOCK, IC, ROOT, command, env, check, digest, guard, git


EXTRA = """91735cf4add345459ea48ddd3db60c87d3febf561699ae58945cb92173755c9b  /usr/include/level_zero/ze_api.h
739cc99cf40fdd53a2d7f33525d0516f2b625da5d5f8b7c45639f3954998fac7  /lib/x86_64-linux-gnu/libze_loader.so.1
733c389f172f8ef45d74f89ae07de1823d5aeb5bfca66d89a5883065db8e54b3  /opt/intel/oneapi/compiler/latest/include/sycl/handler.hpp
a655414d647d5b7c92f87f8bb1c21ed19d80f7cb47c9f1552aee3a6963aaea1c  /opt/intel/oneapi/compiler/latest/include/sycl/interop_handle.hpp
3307be81e73cdc1dd6149bac1a4b9e351f74641130aa6a4d720330f65c496711  /opt/intel/oneapi/compiler/latest/include/sycl/detail/backend_traits_level_zero.hpp
c7406f99f309f237bac7bf7a5577b71ebd378a06a739ed6cc21cc6c743e76fd7  /opt/intel/oneapi/compiler/latest/include/sycl/ext/oneapi/experimental/graph/command_graph.hpp"""


def seal():
    guard(overlay=True)
    for line in EXTRA.splitlines():
        sha, file = line.split()
        check(digest(Path(file)) == sha, file)
    for path in [
        Path(__file__).resolve(),
        HERE / "native_stamps.hpp",
        HERE / "native_stamps.cpp",
        ROOT / "docs/QWEN4_ARC.md",
    ]:
        check(
            git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))) == path.read_bytes(),
            str(path),
        )


def analyze(raw):
    clock = re.findall(r"^counter (\d+) (\d+)$", raw, re.M)
    check(len(clock) == 1 and int(clock[0][0]) <= 64 and int(clock[0][1]) > 0, "counter")
    schedule = [0, 1, 2] + [(i + k) % 3 for k in range(3) for i in (0, 1, 2, 2, 1, 0)]
    samples = [s.split() for s in raw.splitlines() if s.startswith("sample ")]
    check(len(samples) == len(schedule) == 21, "count")
    means = [[], [], []]
    for seq, (sample, arm) in enumerate(zip(samples, schedule, strict=True), -3):
        check(list(map(int, sample[1:3])) == [seq, arm], "order")
        wall, user, system, begin, work, end, small, mid, large = map(float, sample[3:])
        check(
            math.isfinite(wall + user + system + work + begin + end + small + mid + large)
            and min(begin, end, user, system) >= 0
            and wall > 0,
            "sample",
        )
        if arm:
            check(
                0 < small < mid < large
                and abs(work - small - mid - large) <= 0.005
                and work <= wall * 1.01 + 5,
                "duration and ordering",
            )
        else:
            check(begin == work == end == small == mid == large == 0, "unstamped")
        if seq >= 0:
            means[arm].append(wall / 8)
    for arm in (1, 2):
        deltas = [(sum(means[arm][i : i + 2]) - sum(means[0][i : i + 2])) / 26 for i in (0, 2, 4)]
        print("cost us/node", arm, deltas, median(deltas), max(deltas) < 8.0, flush=True)


def main():
    seal()
    e = env()
    e.pop("UR_ENABLE_LAYERS")
    e.pop("UR_LOG_VALIDATION")
    with tempfile.TemporaryDirectory(prefix="strata-row-stamps-") as temp:
        p = Path(temp) / "component"
        print(
            command(
                [
                    IC + "/bin/icpx",
                    "-O3",
                    "-std=c++20",
                    "-march=znver3",
                    "-fsycl",
                    "-fsycl-targets=spir64_gen",
                    "-fsycl-device-code-split=per_kernel",
                    "-Xsycl-target-backend=spir64_gen",
                    "-device bmg-g21",
                    HERE / "native_stamps.cpp",
                    "/lib/x86_64-linux-gnu/libze_loader.so.1",
                    "-o",
                    p,
                ],
                temp,
                e,
                360,
            )
        )
        identity = p.stat().st_size, digest(p)
        print("identity", sys.argv[1], *identity, flush=True)
        seal()
        check(identity == (p.stat().st_size, digest(p)), "link")
        start = int(time.time())
        raw = command([p], temp, e, 120)
        print(raw, end="", flush=True)
        check(identity == (p.stat().st_size, digest(p)), "post-run")
        seal()
        report = command(["journalctl", "-k", "--quiet", "--since", f"@{start}", "--no-pager"], temp, e, 30)
        check(
            not re.search(
                r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)",
                report,
                re.I,
            ),
            report[:700],
        )
        analyze(raw)
        print("native recording verified")


if __name__ == "__main__":
    with LOCK.open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
