"""Isolate the ten serial Qwen4 NVFP4 decode attention pairs for verification widths 1..4."""

import fcntl
from hashlib import sha256
import shlex
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import draft_projection as recipe
from draft_projection import BUILD, SOURCE, ROOT, LOCK, check, command, env, git, digest

HEADERS = ("qsa_graph.py", "qsa_graph.cpp")
SOURCES = {
    "engine/include/strata/kernels/kv_q8.hpp": "f29c649201f756c018a510f244c6597d896233af031db8eb10e77e6306e8006c",
    "engine/include/strata/kernels/kv_q4.hpp": "f6e35e2764934c0c4949f2651513dc9a90c5b4cf764c92916de4b0ea9a80a22d",
    "engine/sycl/include/strata/kernels/qsa_decode_attn.hpp": "590f50af5d5d15192217a87802d34c5d95bfc31194710cf203a015d317dc34f1",
    "engine/include/strata/kernels/qsa_decode_attn.hpp": "9fd3efb3e7065438de0fb4f0d9db6bcdd4b2c64986f527823699b210d5cbcfba",
    "engine/include/strata/kernels/qsa.hpp": "aaddd114ec22668b549e30d14ebe8d1e35888dec454fd70b442cc1d05f5be538",
    "engine/include/strata/kernels/kv_nvfp4.hpp": "8b17e15c4ba7071ff839274187a19652541562ce6f0d69c9f5b2dc77cada5cc5",
    "engine/include/strata/kernels/qsa_select.hpp": "f45376be86f4908ef6ccb1dbec05643ce4c78bc18f351bd1be81d070210cd1f6",
    "engine/sycl/src/kernels/cuda/qsa_decode_attn.dp.cpp": "43a2a58dee315d43d0adc318cbe3de565de41c65b389239b36af7cc6bbb629f7",
    "engine/sycl/src/core/verify.cpp": "8ea9e483c8ba7c9346c716037d48c3356efb748c6cd2164369e0603beff0e21b",
    "engine/include/strata/core/geometry.hpp": "175775db467519ede2abf16deb923922264b85d1824631f4229ced24b33eff93",
    "engine/sycl/include/b60_layout_state.hpp": "78ae98f678e0a6ea5df824348511527c94a7d99a9d30542a80cf795a770d8d89",
    "engine/include/strata/kernels/window_limits.hpp": "71edc447e4cfe3b6d7eabc043aaeb8d62731dfd267600786bf60499e9c919a14",
    "engine/sycl/include/strata/qsa_decode_attn_multi.hpp": "e95d3a4367c5fdc2823549c3351d8b68de5d73ebdb06303e5e1f30a535a80e1e",
}
QSA = "engine/sycl/src/kernels/cuda/qsa_decode_attn.dp.cpp"


def inputs():
    for name in HEADERS:
        path = HERE / name
        check(path.read_bytes() == git(ROOT, "show", f"{sys.argv[1]}:{path.relative_to(ROOT)}"), name)
    for name, expected in SOURCES.items():
        check(digest(SOURCE / name) == expected, name)
    build, link = recipe.inputs()
    lines = subprocess.check_output(
        ["/usr/bin/ninja", "-t", "commands", "strata"], cwd=BUILD, timeout=30
    ).splitlines(keepends=True)
    (line,) = [s for s in lines if s.endswith(b"/qsa_decode_attn.dp.cpp\n")]
    check(sha256(line).hexdigest() == "6410b1e26630a68d3422edb5d26fd98c20ff46ba764ee57140f57644402bf9b7",
          "QSA command")
    args = shlex.split(line.decode())
    check(args[:args.index("-MD")] == build and "-DSTRATA_KV_NVFP4=1" in build, "QSA build")
    return build, link


def reference():
    license_file = SOURCE / "LICENSE"
    check(digest(license_file) == "949b9b0aada7476006469e58ee4ffb0e0f68c2d9137e90a356757b61a09d37f0",
          "Niko MIT license")
    src = (SOURCE / QSA).read_text().splitlines(keepends=True)

    def section(a, b):
        return "".join(src[a - 1:b])

    # Only use the live Qwen4 vector path and its helpers, plus the existing
    # ordered active merge normally used by other widths. All sections come
    # from the pinned, patched Niko SYCL source. No native symbols replaced.
    # Evaluate the two code paths and the scale path independently.
    defs = (section(32, 38) + section(53, 65) + section(622, 710)
            + section(1624, 1629))
    # Each nibble of the constant is twice one positive E2M1 level.
    defs += """
inline int table_code(uint32_t code) {
    const int a = int((0xc8643210u >> ((code & 7u) * 4u)) & 15u);
    return (code & 8u) ? -a : a;
}
inline float table_scale(uint8_t byte) {
    // For subnormals use exponent one and subtract the implicit leading
    // bit. Both values are dyadic, the subtraction is exact even at zero.
    unsigned u = byte < 127 ? unsigned(byte) : 0u;
    unsigned bits = ((119u << 3) + u + (u < 8 ? 8u : 0u)) << 20;
    return sycl::bit_cast<float>(bits) - (u < 8 ? 0x1p-7f : 0.f);
}
"""
    key = "template<int Mode>\n" + section(113, 125)
    value = section(126, 157)
    chunk = section(1779, 1943)
    check("chunk_vector_codes_kernel(" in chunk and key.count("nvfp4_e2m1_doubled(") == 2
          and value.count("nvfp4_e2m1_doubled(") == 1, "serial first stage")
    for arg in ("b & 0x0Fu", "b >> 4"):
        key = key.replace(f"nvfp4_e2m1_doubled({arg})",
                          f"((Mode & 1) ? table_code({arg}) : nvfp4_e2m1_doubled({arg}))")
    value = value.replace("nvfp4_e2m1_doubled(nib)",
                          "((Mode & 2) ? table_code(nib) : nvfp4_e2m1_doubled(nib))")
    defs += key + value.replace("template <int KV_MODE>", "template <int KV_MODE, int Mode>")
    check(defs.count("ue4m3_to_f32_half(sbyte)") == 2, "K and V scales")
    defs = defs.replace("ue4m3_to_f32_half(sbyte)",
                        "((Mode & 4) ? table_scale(sbyte) : ue4m3_to_f32_half(sbyte))")
    chunk = chunk.replace("template <int KV_MODE>", "template <int KV_MODE, int Mode>")
    chunk = chunk.replace("private_load8_vector_codes<KV_MODE>(", "load8_nvfp4<Mode>(")
    chunk = chunk.replace("load1_v_common<KV_MODE>(", "load1_v_common<KV_MODE, Mode>(")
    check(chunk.count("load8_nvfp4<Mode>(") == 1 and chunk.count("load1_v_common<KV_MODE, Mode>(") == 2,
          "both PV paths")
    return ("/*\n" + license_file.read_text() + "\n*/\nnamespace row_tg::vector_decode {\n"
            "using namespace strata::kernels;\n" + defs + chunk + "\n}\n")


def analyze(output):
    lines = iter(output.splitlines())
    label, n, total = next(lines).split()
    check((label, n) == ("timer", "8192") and int(total) > 0, "timer")
    check(next(lines) == "NVFP4 4096", "full scale x code")
    floor = 1 << 63

    edges = [(-1, 0)]
    for new in range(1, 8):
        edges.extend([(new ^ bit, new) for bit in (1, 2, 4) if new & bit])
        edges.append((-1, new))
    for pos in (22, 23, 32, 33, 12, 13, 42, 43):
        width, kind = divmod(pos, 10)
        if kind == 2:
            passing = set(edges)
            for edge in range(2):
                check(next(lines) == f"equal {width} {edge} 9 10 136288 4096", "bounds")
        ok = f"equal {width} {kind} 9 10 136288 4096"
        check(next(lines) == ok, "pre")
        samples = [{i: [] for i in range(-1, 8)} for _ in range(2)]
        for rep in range(2):
            for rev, runs in enumerate(samples):
                for row in range(9):
                    for col in range(9):
                        i = (row + col) % 9
                        arm = 7 - i if rev else i - 1
                        word, *fields = next(lines).split()
                        prefix = list(map(int, fields[:7]))
                        wall, user, system, nv, ni = map(int, fields[7:])
                        check(word == "batch" and prefix == [pos, rep, rev, row, col, arm, 16]
                              and wall >= 2_000_000 and min(user, system, nv, ni) >= 0, "batch")
                        floor = min(floor, wall)
                        runs[arm].append(wall / 16000)
        check(next(lines) == ok, "post")
        for rev, runs in enumerate(samples):
            print("median us", pos, rev, *(round(median(t), 3) for t in runs.values()))
            for old, new in edges:
                ds = [a - b for a, b in zip(runs[old], runs[new], strict=True)]
                wins = sum(d > 0 for d in ds)
                check(len(ds) == 18, "paired")
                if wins <= 9 or median(ds) <= 0 or median(runs[new]) >= median(runs[old]):
                    passing.discard((old, new))
                print("gain us", pos, rev, old, new, round(median(ds), 3), wins)
        if kind == 3:
            print("passed edges", width, sorted(passing))
    check(next(lines, None) is None and 200 * int(total) / 8192 < floor, "coverage / overhead")
    print("minimum ns", floor)


def trial():
    build, link = inputs()
    environment = env()
    environment.pop("UR_ENABLE_LAYERS")
    environment.pop("UR_LOG_VALIDATION")
    with tempfile.TemporaryDirectory(prefix="strata-row-decode-qsa-") as tmp:
        generated = Path(tmp) / "qsa_graph.inc"
        generated.write_text(reference())
        print("reference", generated.stat().st_size, digest(generated), flush=True)

        def validate():
            check(inputs() == (build, link) and generated.read_text() == reference(), "recipe")

        validate()
        obj = Path(tmp) / "qsa.o"
        target = Path(tmp) / "component"
        compile_line = build + ["-iquote", tmp, "-c", HERE / "qsa_graph.cpp", "-o", obj]
        print(command(compile_line, BUILD, environment, 360))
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
                timeout=480,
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
        print("decode QSA checks complete")


if __name__ == "__main__":
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial()
