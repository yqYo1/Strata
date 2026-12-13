"""Build and compare the retained Qwen4 prompt kernel with local NVFP4 variants."""
import hashlib
import json
import os
import time
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
STATE = Path.home() / ".local/state/strata-sycl/qwen4-arc-0178-opt"
SOURCE = Path.home() / "ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt"
SYCL = SOURCE / "engine/sycl"
KERNEL = SYCL / "src/kernels/cuda/qsa_prompt_attn_esimd.dp.cpp"
FIXTURE = Path(__file__).with_name("screen.cpp")
ADMISSION = FIXTURE.parent.parent / "q4_prefill_admission.hpp"
GEOMETRY = STATE / "build/strata_geometry"
COMPILER = "/opt/intel/oneapi/compiler/2026.2/bin/icpx"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def baseline():
    if digest(Path(COMPILER).read_bytes()) != "91ec5016b4a4fef52406e9286f3d932f8bea2da98b3a22228909f908df27832c":
        raise ValueError("compiler changed")
    if digest((GEOMETRY / "strata/core/geometry_selected.hpp").read_bytes()) != "4d6a3045554541973c167945854e4ad8353bfcf47b43079ad02eacb2a4c81018":
        raise ValueError("geometry changed")
    memory = Path("/opt/intel/oneapi/compiler/2026.2/include/sycl/ext/intel/esimd/memory.hpp")
    if digest(memory.read_bytes()) != "f88218c06286c829261dd6ff7ee31a401c41d806ba35d9345727d50611f7da73":
        raise ValueError("ESIMD byte-offset interface changed")
    original = KERNEL.read_text()
    # Instantiate only the measured LV=2 NVFP4 specialization in each namespace.
    start = original.index("    if (lv == 3)")
    end = original.index("\n}", start)
    original = original[:start] + "    launch<2, 2, NVFP4>(q, b, nb);" + original[end:]
    original = original.replace("else launch_lv<false>(lv, *st, b, nb);", "else return false;")
    if digest(KERNEL.read_bytes()) != "4d24c6179775af1bbc7a04976f259aec81ce3ef4f385e679df408a788a8a076f":
        raise ValueError("different B prompt kernel")
    return original


def paired(code):
    # Same integer product and column layout as the trial at 2722b16b65.
    start = code.index("                        bq[l][0].template select<8, 16>(hh)")
    end = code.index("                    }", start)
    code = code[:start] + """                        // One output column per (half-block, head). Opposite K lanes stay zero.
                        static_assert(G == 8 && QL == 2 && NVFP4);
                        bq[l][0].template select<4, 16>(hh) = qd.template select<4, 1>(0);
                        bq[l][0].template select<4, 16>(72 + hh) = qd.template select<4, 1>(4);
                        bq[l][1].template select<4, 16>(hh) = qd.template select<4, 1>(8);
                        bq[l][1].template select<4, 16>(72 + hh) = qd.template select<4, 1>(12);
""" + code[end:]
    start = code.index("#pragma unroll 1\n                for (int h16 = 0;")
    end = code.index("            }\n        }\n    } else {\n    simd<int, 512> kall;", start)
    code = code[:start] + """                // Keep both 16-wide subproducts distinct through scaling.
                simd<int8_t, 256> dec = unpack_nvfp4_pairs<128>(pk);
                const simd<int, 64> A = dec.template bit_cast_view<int>();
                const simd<int, 128> z = 0;
                const uint32_t addr = QT_OFF + uint32_t(s * QL) * 512u;
                const simd<int, 128> hi = dpas8(z, slm_block_load<int, 128>(addr), A);
                const simd<int, 128> lo = dpas8(z, slm_block_load<int, 128>(addr + 512u), A);
                simd<float, 128> dots = hi * 254 + lo;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const simd<float, 8> part = dots.template select<8, 1>(16 * j + 8 * h);
                        const float scale = ksf[8 * j + 2 * ss + h];
                        sacc.template select<8, 1>(16 * j) += part * scale;
                    }
                }
""" + code[end:]
    return code


def fp16_qk(code):
    # Keep the existing four work-items and software softmax.
    start = code.index("            // ---- Q: per-head")
    end = code.index("            // the selection's first cell", start)
    code = code[:start] + """            prefill_q_to_slm(qp, t);
            barrier();
""" + code[end:]
    start = code.index("#pragma unroll\n                for (int tl = 0;")
    end = code.index("                barrier();", start)
    code = code[:start] + """#pragma unroll
                for (int tile = 0; tile < 2; ++tile) {
                    const int first = 32 * t + 16 * tile;
                    prefill_qk_fp16(a, rowsK.template select<16, 1>(16 * tile),
                                    c0 + first, n, S_OFF + uint32_t(first * 64));
                }
""" + code[end:]
    code = code.replace("S_OFF = 8u * QL * 512u;", "S_OFF = 16u * 256u;")
    return include(code, "qk.hpp")


def fp16_pv(code):
    start = code.index("                        const simd<float, 32> dummy = 0.0f;")
    end = code.index("                    } else {", start)
    code = code[:start] + """                        const uint32_t off = S_OFF + uint32_t(32 * st) * 64u;
                        if (fastv) prefill_pv_fp16<true>(a, O, lsum, m_new, off, vd, ok, rowsV, t);
                        else prefill_pv_fp16<false>(a, O, lsum, m_new, off, vd, ok, rowsV, t);
""" + code[end:]
    return include(code, "pv.hpp")


def include(code, header):
    pos = code.index("template <int QL, int PL, bool NVFP4> struct TagEsimdAttn;")
    return code[:pos] + FIXTURE.with_name(header).read_text() + "\n" + code[pos:]


def render():
    original = baseline()
    variants = []
    for name in ("reference", "paired", "half_q", "half_v", "half_qv", "paired_half_v"):
        code = original.replace("namespace strata::kernels {", "namespace strata::kernels::" + name + " {")
        if name.startswith("paired"):
            code = paired(code)
        if name.startswith("half_q"):
            code = fp16_qk(code)
        if name.endswith("v"):
            code = fp16_pv(code)
        variants.append(code)
    return "\n".join(variants) + "\n" + FIXTURE.read_text()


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
               FIXTURE.with_name("pv.hpp"), FIXTURE.with_name("qk.hpp")):
        name = str(fi.relative_to(ROOT))
        require(git("hash-object", name) == git("rev-parse", rev + ":" + name), name)
    for name, sha in [
        ("build-inputs.sha256", "1c7f8dd425d63e8f6a4c3af654ca64b53e7a43036bd566175454e50c4cf08193"),
        ("patches.sha256", "6255865c810b800d644dc72cf5652528674327bf4cdcc093ec44b9345960b003"),
        ("strata.sha256", "d629001855941c4b5755f2b2ca754ff0b09d9b271f91c95c2ceae9a25fd608bd"),
    ]:
        require(digest((STATE / name).read_bytes()) == sha, name)
    require((STATE / "build/strata").stat().st_size == 163011080, "reference size")
    require((STATE / "build-recipe").read_text().strip() == "55f7979173382f4b4f92d97fd8df73225d664392",
            "B recipe")
    for name in ("build-inputs.sha256", "strata.sha256", "patches.sha256"):
        subprocess.run(["sha256sum", "--check", "--status", STATE / name], cwd=ROOT, check=True)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE).decode().strip() != "3c18849d1ec6a9d737c05a691b0f339f502da6e5":
        raise ValueError("wrong source")
    diff = subprocess.check_output(["git", "diff", "--no-ext-diff", "--binary", "HEAD"], cwd=SOURCE)
    if digest(diff) != "407b354d7ff3a7c3e4d1966922ed68290a2c39d4d76a8ff99fbdda46957d74bc":
        raise ValueError("unexpected production source")
    if subprocess.check_output(["git", "ls-files", "--others"], cwd=SOURCE):
        raise ValueError("unexpected files")
    return rev


def inputs(rev, source):
    flags = ["-std=c++20", "-O3", "-fsycl-max-parallel-link-jobs=5", "-DNDEBUG", "-fsycl", "-fsycl-targets=spir64_gen",
             "-fsycl-default-sub-group-size=32", "-fsycl-device-code-split=per_kernel",
             "-fp-model=precise", "-DSTRATA_KV_NVFP4=1", "-DSTRATA_KV_FP8=1",
             "-Xsycl-target-backend=spir64_gen", "-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt"]
    for path in (ADMISSION.parent, GEOMETRY, SYCL / "include", SOURCE / "engine/include", SOURCE / "engine/third_party/ggml"):
        flags.extend(["-I", str(path)])
    return dict(revision=rev, generated=digest(source), flags=flags,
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


def main():
    action, directory = sys.argv[1:]
    require(action in ("build", "check", "first", "second"), action)
    out = Path(directory).resolve()
    require(out.parent.parent == Path("/tmp") and out.parent.name.startswith("q4-prefill-fp16-")
            and out.name == "fixture", "private output path")
    for comm in Path("/proc").glob("[0-9]*/comm"):
        try:
            require(comm.read_text().strip() not in ("strata", "q4_context_gate", "q4_dflash2_pari", "q4_tail_probe", "ninja",
                                                      "prefill_dp_test"), "busy")
        except (FileNotFoundError, ProcessLookupError):
            pass
    rev = check_inputs()
    source = render().encode()
    record = inputs(rev, source)
    cpp, exe, receipt = (out / name for name in ("prefill.cpp", "prefill_dp_test", "build.json"))
    log = out / (action + ".log")
    if action == "build":
        out.mkdir(mode=0o700)
        cpp.write_bytes(source)
        run(log, [COMPILER, *record["flags"], cpp, "-o", exe], 720)
        require(check_inputs() == rev and cpp.read_bytes() == source, "changed during build")
        record["exe"] = identity(exe)
        receipt.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record))
        return
    record["exe"] = identity(exe)
    require(cpp.read_bytes() == source and json.loads(receipt.read_bytes()) == record, "build identity")
    for stage in ("check", "first"):
        if stage == action:
            break
        path = out / (stage + ".log")
        require((out / (stage + ".passed")).read_text() == digest(path.read_bytes()), stage)
    start = int(time.time())
    result = run(log, [exe, action], 240)
    require(check_inputs() == rev and identity(exe) == record["exe"], "input changed during run")
    kernel = subprocess.check_output(["journalctl", "-k", "--since", "@" + str(start), "--no-pager"],
                                     text=True).lower()
    for bad in ("gpu hang", "gpu reset", "devcoredump", "xe 0000:05:00.0: [drm] *error*"):
        require(bad not in kernel, bad)
    require("UR_RESULT_ERROR" not in result and "SYCL exception" not in result, "runtime failure")
    require(result.count("prompt attention on the nvfp4 DPAS") == 6, "dispatch")
    shapes = 10 if action == "check" else 2
    require(result.count("admission buffers=") == result.count("allocated buffers=") == shapes,
            "device admission")
    if action == "check":
        launches = [l for l in result.splitlines() if "<--- urEnqueueKernelLaunch" in l]
        require(len(launches) == 52 and all("UR_RESULT_SUCCESS" in l for l in launches), "trace")
        require(result.count("parity width=") == 52, "numerical checks")
        require(result.count("off-grid Q width=") == 2, "Q rounding cases")
        require(result.count("QK layout max_log_ratio_error=") == 1 and result.count("PV layout exact") == 3,
                "QK and PV coordinates")
    else:
        require(result.count("sample width=") == 144, "missing times")
    require("prefill screen PASS" in result, "unfinished")
    (out / (action + ".passed")).write_text(digest(log.read_bytes()))
    print(action, "execution and parity passed")


if __name__ == "__main__":
    main()
