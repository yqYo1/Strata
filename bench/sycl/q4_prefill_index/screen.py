"""Build and compare prefill-only Qwen4 index scoring on B570."""
import hashlib
import json
import os
import math
import re
import statistics
import time
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
BASE = "b03f33e9fb0d5768a56073988c54b6c22a372cf9"
SOURCE = Path.home() / "ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt"
SYCL = SOURCE / "engine/sycl"
KERNEL = SYCL / "src/kernels/cuda/qsa_select.dp.cpp"
FIXTURE = Path(__file__).with_name("screen.cpp")
ADMISSION = FIXTURE.parent.parent / "q4_prefill_admission.hpp"
SHAPE = "4d6a3045554541973c167945854e4ad8353bfcf47b43079ad02eacb2a4c81018"
COMPILER = "/opt/intel/oneapi/compiler/2026.2/bin/icpx"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def selected_geometry():
    # Use the original CMake writer on the retained source with its
    # existing absolute path. No reference engine or build directory.
    recipe = (SOURCE / "engine/cmake/strata_geometry.cmake").read_text()
    header = SOURCE / "engine/include/strata/core/geometries/q4_lite.hpp"
    token = "${_strata_geo_header}"
    body = recipe.split('/geometry_selected.hpp.tmp"\n', 1)[1].splitlines()[0].strip()
    require(body.endswith('")') and token in body and header.is_file(), "geometry renderer")
    data = json.loads(body[:-1]).replace(token, str(header)).encode()
    require(digest(data) == SHAPE, "generated geometry")
    return data


def baseline():
    if digest(Path(COMPILER).read_bytes()) != "91ec5016b4a4fef52406e9286f3d932f8bea2da98b3a22228909f908df27832c":
        raise ValueError("compiler changed")
    if digest(KERNEL.read_bytes()) != "d4c9f3d5b40e1bb93616c6680510c04c0e18a5d5917970eb97e92d79d7e3c8ef":
        raise ValueError("different B selection kernel")
    return FIXTURE.read_text()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def require(test, why):
    if not test:
        raise RuntimeError(why)


def check_inputs():
    require(digest(Path(sys.executable).read_bytes()) ==
            "6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410", "Python")
    rev = git("rev-parse", "HEAD")
    folder = str(FIXTURE.parent.relative_to(ROOT))
    git("diff", "--exit-code", rev, "--", folder, "tools/sycl/patches")
    require(not git("ls-files", "--others", "--", folder), "unexpected fixture")
    for fi in (Path(__file__), ADMISSION, FIXTURE, FIXTURE.with_suffix(".sh"),
               FIXTURE.with_name("index_xmx.hpp"), FIXTURE.with_name("reference.inc")):
        name = str(fi.relative_to(ROOT))
        require(git("hash-object", name) == git("rev-parse", rev + ":" + name), name)
    git("merge-base", "--is-ancestor", BASE, rev)
    git("diff", "--exit-code", BASE, rev, "--", "tools/sycl/patches")
    require(git("rev-parse", BASE + ":tools/sycl/qwen4_arc.sh") ==
            "55f7979173382f4b4f92d97fd8df73225d664392", "B recipe")
    patches = sorted(p.relative_to(ROOT) for p in (ROOT / "tools/sycl/patches").glob("*.patch"))
    tools = ["/opt/intel/oneapi/2026.2/oneapi-vars.sh", "/opt/intel/oneapi/compiler/2026.2/bin/icx",
             COMPILER, "/opt/intel/oneapi/compiler/2026.2/bin/compiler/clang-23",
             "/usr/bin/cmake", "/usr/bin/ninja", "/usr/bin/ocloc",
             "/opt/intel/oneapi/compiler/2026.2/lib/libur_adapter_level_zero_v2.so.0",
             "/opt/intel/oneapi/compiler/2026.2/lib/libsycl.so",
             "/opt/intel/oneapi/compiler/2026.2/lib/libur_loader.so",
             "/opt/intel/oneapi/mkl/2026.2/lib/libmkl_sycl_blas.so"]
    for files, sha in (
            (tools, "1c7f8dd425d63e8f6a4c3af654ca64b53e7a43036bd566175454e50c4cf08193"),
            (patches, "6255865c810b800d644dc72cf5652528674327bf4cdcc093ec44b9345960b003")):
        require(digest(subprocess.check_output(["sha256sum", *files], cwd=ROOT)) == sha, "manifest")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE).decode().strip() != "3c18849d1ec6a9d737c05a691b0f339f502da6e5":
        raise ValueError("wrong source")
    diff = subprocess.check_output(["git", "diff", "--no-ext-diff", "--binary", "HEAD"], cwd=SOURCE)
    if digest(diff) != "407b354d7ff3a7c3e4d1966922ed68290a2c39d4d76a8ff99fbdda46957d74bc":
        raise ValueError("unexpected production source")
    if subprocess.check_output(["git", "ls-files", "--others"], cwd=SOURCE):
        raise ValueError("unexpected files")
    return rev


def inputs(rev, source, geometry):
    flags = ["-std=c++20", "-O3", "-fsycl-max-parallel-link-jobs=5", "-DNDEBUG", "-fsycl", "-fsycl-targets=spir64_gen",
             "-fsycl-default-sub-group-size=32", "-fsycl-device-code-split=per_kernel",
             "-fp-model=precise", "-qmkl=sequential", "-march=znver3", "-DSTRATA_XMX_SG16=1", "-DSTRATA_KV_NVFP4=1", "-DSTRATA_KV_FP8=1",
             "-Xsycl-target-backend=spir64_gen", "-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt"]
    for path in (ADMISSION.parent, geometry, KERNEL.parent, FIXTURE.parent, SYCL / "include", SOURCE / "engine/include", SOURCE / "engine/third_party/ggml"):
        flags.extend(["-I", str(path)])
    return dict(revision=rev, generated=digest(source), flags=flags, shape=SHAPE, base=BASE,
                admission=digest(ADMISSION.read_bytes()),
                fixture=git("rev-parse", rev + ":" + str(FIXTURE.parent.relative_to(ROOT))))


def identity(exe):
    return {"sha256": digest(exe.read_bytes()), "size": exe.stat().st_size}


def run(log, cmd, seconds):
    started = time.monotonic()
    with log.open("xb") as output:
        with subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT, start_new_session=True) as proc:
            try:
                while proc.poll() is None:
                    require(time.monotonic() - started <= seconds, "process deadline")
                    require(log.stat().st_size < 16 << 20, "log budget")
                    time.sleep(.25)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, 9)
                    proc.wait(30)
            require(proc.returncode == 0 and log.stat().st_size < 16 << 20, (proc.returncode, log))
    return log.read_text(errors="replace")


CHECK = ((8191, 65536), (16384, 65536), (16385, 65536), (16639, 65536), (16640, 65536), (16642, 65536),
         (33184, 65536), (262127, 262144), (1048576, 1048576))
TRACE = ((33343, 65536),)
SPEED = ((32768, 65536), (131072, 262144), (262144, 262144), (1048559, 1048576))
TILES = (4259, 4096, 4096, 4096, 4096, 4096, 16384, 32768, 4096, 4096, 4096, 16384)
ROW = re.compile(r"^index cells=(\d+) active=(\d+) stride=(\d+) ld=(\d+) calls=(\d+) count=(\d+) "
                 r"round=(-?\d+) mode=(\d+) peak=(\S+) changed=(\d+) us=([\d.]+)$", re.M)


def sample(log, action):
    label = "index-" + action
    timed = action in ("first", "second")
    trace = action == "trace"
    shapes = SPEED if timed else TRACE if trace else CHECK
    for bad in ("UR_RESULT_ERROR", "parity failed", "SYCL exception", "device lost", "Exception caught"):
        require(bad not in log, bad)
    require(log.count("prefill index PASS " + label) == 1 and "B570" in log, "index completion")
    require(log.count("index lanes rounding=131072 dots=524288 correction=10") == int(action == "check"),
            "missing or unexpected pack, lane or correction checks")
    for marker in ("admission buffers=8 ", "allocated buffers=8 "):
        require(log.count(marker) == len(shapes), "memory admission")
    if timed:
        clocks = re.findall(r"^index timer_ns=([0-9.]+)$", log, re.M)
        require(len(clocks) == 1 and 0 < float(clocks[0]) < 1000, "timer")
    rows = iter(ROW.findall(log))
    results = {}
    rejected = set()
    for cells, context in shapes:
        active = cells // 4 + 1
        prefix = (cells - 255) // 4 // 128 * 128
        require(0 < active - prefix <= 192, "causal edge")
        passes = math.ceil(524288 / active) if timed else 1
        values = [[] for _ in TILES]
        for r in range(-1, len(TILES)) if timed else (0,):
            for i in range(len(TILES)):
                m = (i + max(0, r)) % len(TILES)
                if action == "second":
                    m = len(TILES) - 1 - m
                ld = TILES[m]
                calls = math.ceil(prefix / ld) if m not in (0, 8) else 0
                row = next(rows)
                expected = (cells, active, context // 4 + 2, ld, passes * calls, passes, r, m)
                require(tuple(map(int, row[:8])) == expected, ("index shape or order", expected, row))
                peak, changed, duration = float(row[8]), int(row[9]), float(row[10])
                rounded = not timed and cells in (33184, 262127)
                require(0 <= peak <= ((.04 if m in (2, 4) else .0001) if rounded else 0), "score error")
                require(0 <= changed <= (256 * 2051 if rounded and m else 0), "ID divergence")
                if changed:
                    print(cells, m, "changed IDs", changed, "peak", peak, flush=True)
                    rejected.add(m)
                if trace:
                    begin, end = f"index begin {m}\n", f"index end {m}\n"
                    require(log.count(begin) == log.count(end) == 1, "trace delimiters")
                    span = log.split(begin)[1].split(end)[0]
                    launches = [x for x in span.splitlines() if "<--- urEnqueueKernelLaunch" in x]
                    minimum = 2 * math.ceil(active / ld) if not calls else 2 + 2 * calls
                    if m >= 9:
                        minimum += 2 + (calls if m == 9 else 0)
                    if 2 <= m <= 7:
                        minimum += 1 + (calls if m < 4 else 0)
                    require(len(launches) >= minimum and all("UR_RESULT_SUCCESS" in x for x in launches),
                            ("index dispatch", m, minimum, len(launches)))
                    print("mode", m, "minimum", minimum, "observed launches", len(launches), flush=True)
                if timed:
                    require(2000 <= duration < 9e8, "index duration")
                    if r >= 0:
                        values[m].append(duration / passes)
        if timed:
            results[cells] = [statistics.median(x) for x in values]
            print(cells, "median us", results[cells], flush=True)
    require(next(rows, None) is None, "extra observations")
    return results, rejected


def decisions(results, fail):
    for n, _ in SPEED:
        for a, b in ((0, 8), (8, 1), (0, 1), (1, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5), (5, 6), (5, 7), (6, 7), (3, 9), (5, 10), (6, 11), (9, 10), (10, 11)):
            print(n, a, b, [x[n][b] / x[n][a] for x in results], flush=True)
        for m in (3, 5, 6, 7, 9, 10, 11):
            refs = (0, 8, 1) if m == 3 else (0, 8, 1, 3) if m == 5 else (0, 8, 1, 5)
            if m >= 9:
                refs = (0, 8, 1) + ({9: (), 10: (9,), 11: (10,)}[m])
            eligible = m not in fail and all(x[n][m] < x[n][r] for x in results for r in refs)
            print(n, "mode", m, "component", "eligible" if eligible else "miss", flush=True)


def main():
    action, directory = sys.argv[1:]
    require(action in ("build", "trace", "check", "first", "second"), action)
    out = Path(directory).resolve()
    require(out.parent.parent == Path("/tmp") and out.parent.name.startswith("q4-prefill-index-")
            and out.name == "fixture", "private output path")
    for comm in Path("/proc").glob("[0-9]*/comm"):
        try:
            require(comm.read_text().strip() not in ("strata", "q4_context_gate", "q4_dflash2_pari", "q4_tail_probe", "ninja",
                                                      "prefill_index"), "busy")
        except (FileNotFoundError, ProcessLookupError):
            pass
    rev = check_inputs()
    source = baseline().encode()
    require(out.parent.is_dir() and out.parent.stat().st_mode & 0o077 == 0, "private output root")
    exe, receipt = out / "prefill_index", out / "build.json"
    log = out / (action + ".log")
    base = out / "strata_geometry"
    header = base / "strata/core/geometry_selected.hpp"
    record = inputs(rev, source, base)
    data = selected_geometry()
    if action == "build":
        out.mkdir(mode=0o700)
        header.parent.mkdir(parents=True)
        with header.open("xb") as f:
            f.write(data)
    require(header.read_bytes() == data and
            [x for x in base.rglob("*") if x.is_symlink() or not x.is_dir()] == [header],
            "unexpected geometry")
    if action == "build":
        run(log, [COMPILER, *record["flags"], FIXTURE, "-o", exe], 720)
        require(check_inputs() == rev and FIXTURE.read_bytes() == source and header.read_bytes() == data,
                "changed during build")
        record["exe"] = identity(exe)
        require(record["exe"]["size"] <= 128 << 20, "binary budget")
        receipt.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record))
        return
    record["exe"] = identity(exe)
    require(FIXTURE.read_bytes() == source and json.loads(receipt.read_bytes()) == record, "build identity")
    previous = []
    for stage in ("trace", "check", "first", "second"):
        if stage == action:
            break
        path = out / (stage + ".log")
        require((out / (stage + ".passed")).read_text() == digest(path.read_bytes()), stage)
        previous.append((path, stage))
    require(not log.exists() and not (out / (action + ".passed")).exists(), "stage exists")
    start = int(time.time())
    try:
        result = run(log, [exe, "index-" + action], 900)
    finally:
        kernel = subprocess.check_output(["journalctl", "-k", "--since", "@" + str(start), "--no-pager"],
                                         text=True, timeout=20).lower()
        for bad in ("gpu hang", "gpu reset", "devcoredump", "xe 0000:05:00.0: [drm] *error*"):
            require(bad not in kernel, bad)
        for line in kernel.splitlines():
            if "xe 0000:05:00.0:" in line:
                require(not re.search(r"\b(?:engine|gt\d*|tile\d*|device|guc) reset\b|\bwedged\b|\*error\*", line),
                        "Arc driver event")
    require(check_inputs() == rev and identity(exe) == record["exe"] and header.read_bytes() == data,
            "input changed during run")
    current, rejected = sample(result, action)
    if action == "second":
        earlier = {}
        for path, stage in previous:
            values, changed = sample(path.read_text(errors="replace"), stage)
            rejected.update(changed)
            if stage == "first":
                earlier = values
        decisions((earlier, current), rejected)
    with (out / (action + ".passed")).open("x") as handle:
        handle.write(digest(log.read_bytes()))
    print(action, "checks passed")


if __name__ == "__main__":
    main()
