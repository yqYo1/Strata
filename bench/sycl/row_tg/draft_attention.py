"""Check DFlash2 serial decode attention against the linked Niko implementation."""

import fcntl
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

HEADERS = ("draft_attention.py", "draft_attention.cpp", "draft_round.hpp")


def inputs():
    for name in HEADERS:
        path = HERE / name
        check(path.read_bytes() == git(ROOT, "show", f"{sys.argv[1]}:{path.relative_to(ROOT)}"), name)
    # Validate the original library, tools, source and command line.
    mode = SOURCE / "engine/include/strata/core/dflash2_attention_mode.hpp"
    check(digest(mode) == "7d910997de28c4286d5221868665c3817a816cfb366a581a73d6fd57c4fe6138",
          "causal Qwen4")
    build, link = recipe.inputs()
    check(not any("DF2_ATTN" in s for s in build), "pinned defaults")
    return build, link


def reference():
    license_file = SOURCE / "LICENSE"
    check(digest(license_file) == "949b9b0aada7476006469e58ee4ffb0e0f68c2d9137e90a356757b61a09d37f0",
          "Niko MIT license")
    src = (SOURCE / "engine/sycl/src/kernels/cuda/dflash2.dp.cpp").read_text()
    check("#define DF2_ATTN_AUTO 2\n" in src and "#define DF2_ATTN_CHUNK_AUTO 64\n" in src,
          "SG16, CK64")
    helpers = "\n".join(s for s in src.splitlines() if s.startswith(
        ("#define DF2_SG", "using sycl::nd_item;", "inline float xorf(",
         "inline void bar(const nd_item<2>", "constexpr int AS4", "constexpr int PS4",
         "constexpr int HD ")))
    check(len(helpers.splitlines()) == 8, "attention helpers")
    quant = src[src.index("inline void quant_block("):src.index("// ---- the grouped dynamic")]
    body = src[src.index("void df2_attention("):]
    signature = body[:body.index("    static const int env_v")]
    signature = signature.replace("void df2_attention(", "template<int Mask> static void launch(")
    signature = signature.replace("strata::q_of(stream)", "static_cast<sycl::queue*>(stream)")
    chunks = body[body.index("    static const int env_ck"):body.index("    if (av == 2)")]
    chunks = chunks.replace("g_attn_chunk != 0 ? g_attn_chunk : ", "").replace("DF2_ATTN_CHUNK_AUTO", "64")
    first = body[body.index("        qu->submit("):body.index("    } else\n    qu->submit(")]
    merge = body[body.index("    qu->parallel_for(sycl::nd_range<1>((size_t) nqg * 32 * HD"):]
    merge = merge[:merge.index("\n}\n") + 3]

    def edit(before, after, n=1):
        nonlocal first
        check(first.count(before) == n, before)
        first = first.replace(before, after)

    # Independent trial bits 1 (PV column layout), 2 (direct scores) and
    # 4 (persistent row statistics). Keep the original post-V barrier.
    edit("dg_pv * 2], vb = Ks[t * AS4 + dg_pv * 2 + 1]",
         "((Mask & 1) ? dg_pv : dg_pv * 2)], "
         "vb = Ks[t * AS4 + ((Mask & 1) ? dg_pv + 16 : dg_pv * 2 + 1)]")
    edit(" * 130 + 2 + dg_pv * 8;", " * 130 + 2;")
    edit("o[j] = O[i][j];",
         "o[(Mask & 1) ? dg_pv * 4 + (j & 3) + (j >> 2) * 64 : dg_pv * 8 + j] = O[i][j];")
    edit("Sc(32 * 33, h), m_s(32, h), l_s(32, h), corr_s(32, h);",
         "Sc((Mask & 2) ? 1 : 32 * 33, h), m_s((Mask & 4) ? 1 : 32, h), "
         "l_s((Mask & 4) ? 1 : 32, h), corr_s((Mask & 4) ? 1 : 32, h);")
    edit("if (tid < 32) { m_s[tid]", """constexpr bool shuffle = Mask & 2, local = Mask & 4;
                const int side = (tid >> 3) & 1;
                const int qrow = 2 * (tid >> 4) + side;
                const int slot = tid & 7;
                float m = -INFINITY, sum = 0.f, adjust = 0.f;
                if (!local && tid < 32) { m_s[tid]""")
    edit("{   // S tile:", "float selected[2][2];\n                    {   // S tile:")
    edit("Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;",
         """const float score = ok ? acc[i][j] : -INFINITY;
                                if constexpr (shuffle) selected[i][j] = score;
                                else Sc[qi * 33 + t] = score;""")
    # Keep the original logical reduction on lanes 0..7 or 8..15.
    # Pair lane d with d+8 so the subgroup reductions remain 1,2,4.
    edit("kg * 2 + j", "(shuffle ? 4 * slot + 2 * side + j : kg * 2 + j)", 2)
    # Each pair of lanes now holds 2x4 logits. Exchange the off-diagonal
    # pair, preserving the order of keys within each group of four as well
    # as the old order between groups. All SG16 lanes participate.
    edit("bar(it);\n                    {   // online softmax:",
         "if constexpr (!shuffle) bar(it);\n                    {   // online softmax:")
    edit("const int qi = tid >> 3, sub = tid & 7;", "const int qi = qrow, sub = slot;")
    edit("""#pragma unroll
                        for (int u = 0; u < 4; ++u) { v[u] = Sc[qi * 33 + sub * 4 + u]; tmax = sycl::fmax(tmax, v[u]); }""",
         """                        if constexpr (shuffle) {
#pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                float remote = xorf(sg, side ? selected[0][j] : selected[1][j], 8);
                                v[j] = side ? remote : selected[0][j];
                                v[j + 2] = side ? selected[1][j] : remote;
                            }
                        } else {
#pragma unroll
                            for (int u = 0; u < 4; ++u) v[u] = Sc[qi * 33 + sub * 4 + u];
                        }
#pragma unroll
                        for (int u = 0; u < 4; ++u) tmax = sycl::fmax(tmax, v[u]);""")
    edit("const float m_old = m_s[qi];", "const float m_old = local ? m : m_s[qi];")
    edit("if (sub == 0) { l_s[qi]", """if constexpr (local) { sum = sum * corr + psum; m = mn; adjust = corr; }
                        else if (sub == 0) { l_s[qi]""")
    edit("const float cr[2] = {corr_s[qg_pv * 2], corr_s[qg_pv * 2 + 1]};",
         """float cr[2];
                        if constexpr (local) {
                            const float other = xorf(sg, adjust, 8);
                            cr[0] = side ? other : adjust;
                            cr[1] = side ? adjust : other;
                        } else {
                            cr[0] = corr_s[qg_pv * 2];
                            cr[1] = corr_s[qg_pv * 2 + 1];
                        }""")
    edit("if (tid < 32) { pbase[tid * 130]", """if constexpr (local) {
                    if (!slot) { pbase[qrow * 130] = m; pbase[qrow * 130 + 1] = sum; }
                } else if (tid < 32) { pbase[tid * 130]""")
    return ("/*\n" + license_file.read_text() + "\n*/\nnamespace row_tg::attention {\n"
            "using namespace strata::kernels;\n" + helpers + "\n" + quant + signature
            + chunks + first + merge + "\n#undef DF2_SG32\n#undef DF2_SG16\n}\n")


def analyze(output):
    lines = iter(output.splitlines())
    label, n, total = next(lines).split()
    check((label, n) == ("timer", "8192") and int(total) > 0, "timer")
    floor = 1 << 63

    def parity(pos):
        holes = int(pos in (34843, 1048568))
        check(next(lines) == f"equal {pos} {holes} 9 5 549120 16384 512", "oracle")

    for pos in (0, 1, 24, 31, 32, 56, 57, 63, 64, 2047, 2048, 2064, 34843, 1048568):
        parity(pos)
    edges = [(-1, 0)]
    for new in range(1, 8):
        edges.extend([(new ^ bit, new) for bit in (1, 2, 4) if new & bit])
        edges.append((-1, new))
    passing = set(edges)
    for pos in (32769, 1048568):
        ok = f"equal {pos} 0 9 5 549120 16384 512"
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
    check(next(lines, None) is None and 200 * int(total) / 8192 < floor, "coverage / overhead")
    print("passed edges", sorted(passing), "minimum ns", floor)


def trial():
    build, link = inputs()
    environment = env()
    environment.pop("UR_ENABLE_LAYERS")
    environment.pop("UR_LOG_VALIDATION")
    with tempfile.TemporaryDirectory(prefix="strata-row-attention-") as tmp:
        generated = Path(tmp) / "draft_attention.inc"
        generated.write_text(reference())
        print("reference", generated.stat().st_size, digest(generated), flush=True)

        def validate():
            check(inputs() == (build, link) and generated.read_text() == reference(), "recipe")

        validate()
        obj = Path(tmp) / "attention.o"
        target = Path(tmp) / "component"
        compile_line = build + ["-iquote", tmp, "-c", HERE / "draft_attention.cpp", "-o", obj]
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

        out = execute("inspect")
        scans = [l.split() for l in out.splitlines() if l.startswith("scan ")]
        positions = [0, 1, 24, 31, 32, 57, 2047, 2064, 32769, 34843, 1048568]
        order = [(p, f, arm) for f, ps in enumerate((positions, (0, 1, 9, 24)))
                 for p in ps for arm in range(-1, 8)]
        check(len(scans) == len(order) and out.count("witness ") == 9, "phase coverage")
        for line, case in zip(scans, order, strict=True):
            check(len(line) == 20 and tuple(map(int, line[1:4])) == case, "case")
            check(int(line[14]) == case[1] * 640, "basis coverage")
            check(all(float(x) == 0 for x in line[4:14]), "attention mismatch")
            check(int(line[15]) == int(line[14]), "unexpected reduction order")
        analyze(execute())
        print("draft attention checks complete")


if __name__ == "__main__":
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial()
