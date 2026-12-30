"""Exercise both serial DFlash2 top-16 stages with the pinned Niko worker and SG32."""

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

HEADERS = ("draft_rank.py", "draft_rank.hpp", "draft_rank.cpp")


def inputs():
    for name in HEADERS:
        path = HERE / name
        check(path.read_bytes() == git(ROOT, "show", f"{sys.argv[1]}:{path.relative_to(ROOT)}"), name)
    # Validate the original library, tools, source and command line.
    return recipe.inputs()


def reference():
    # Keep the two original submissions byte-for-byte in the substitution
    # fixture. Use the real linked df2_topk as a separate control as well.
    license_file = SOURCE / "LICENSE"
    check(digest(license_file) == "949b9b0aada7476006469e58ee4ffb0e0f68c2d9137e90a356757b61a09d37f0",
          "Niko MIT license")
    src = (SOURCE / "engine/sycl/src/kernels/cuda/dflash2.dp.cpp").read_text()
    marker = "// ---- top-16\n"
    check(src.count(marker) == 1, "top-16")
    code = src.split(marker)[1].split("// ---- the selector's walk:")[0]
    helpers = "\n".join(s for s in src.splitlines() if s.startswith(
        ("#define DF2_SG32 ", "using sycl::nd_item;", "inline float xorf(", "inline int xori(",
         "inline void bar(")))
    check(helpers.count("\n") == 5 and code.count("q->submit(") == 2, "two native kernels")
    code = code.replace("void df2_topk(", "static void split(").replace(
        "void* stream) {", "void* stream, int mode) {").replace(
        "strata::q_of(stream)", "static_cast<sycl::queue*>(stream)")
    begin, first, second = code.split("    q->submit(")

    def stage(final, text):
        return ("    if (mode & " + ("2" if final else "1") + ")\n"
                "        row_tg::top16::stage<" + str(final).lower() + ">("
                "*q, logits, n, rows, idx_map, cval, cidx, val, tok);\n"
                "    else q->submit(" + text)

    return ("/*\n" + license_file.read_text() + "\n*/\nnamespace rank_baseline {\n"
            "using strata::kernels::kDf2TopK;\nusing strata::kernels::kDf2TopBlocks;\n"
            + helpers + "\n" + begin + stage(False, first) + stage(True, second)
            + "\n#undef DF2_SG32\n}\n")


def analyze(output):
    lines = iter(output.splitlines())
    tag, count, duration = next(lines).split()
    check(tag == "timer" and count == "8192" and int(duration) > 0, "clock")
    for shape in ("131 7 1", "248320 7 0", "262144 7 1"):
        check(next(lines) == "checked " + shape, "sort alignment")
    samples = [{m: [] for m in range(-1, 4)} for _ in range(2)]
    floor = 1 << 63
    for rep in range(2):
        for rev in range(2):
            order = range(4, -1, -1) if rev else range(5)
            for r in order:
                for c in order:
                    mode = (r + c) % 5 - 1
                    label, *fields = next(lines).split()
                    check(label == "row" and list(map(int, fields[:5])) == [rep, rev, r, c, mode], "order")
                    ns, user, system, vol, inv = map(int, fields[5:])
                    check(min(user, system, vol, inv) >= 0 and ns > 0, "timer")
                    samples[rev][mode].append(ns / 128000)
                    floor = min(floor, ns)
    check(next(lines) == "recheck 8 16" and next(lines, None) is None, "post-check")
    pair = 2 * int(duration) / 8192
    print("timing", floor, pair, pair / floor)
    check(floor >= 1000000 and pair * 100 < floor, "timing floor")
    for rev, arm in enumerate(samples):
        for old, new in ((-1, 0), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3),
                         (-1, 1), (-1, 2), (-1, 3)):
            delta = [a - b for a, b in zip(arm[old], arm[new], strict=True)]
            check(len(delta) == 10, "paired")
            print("delta us", rev, old, new, median(arm[old]), median(arm[new]),
                  median(delta), sum(d > 0 for d in delta), flush=True)


def trial():
    build, link = inputs()
    environment = env()
    environment.pop("UR_ENABLE_LAYERS")
    environment.pop("UR_LOG_VALIDATION")
    with tempfile.TemporaryDirectory(prefix="strata-row-rank-") as tmp:
        generated = Path(tmp) / "draft_reference.inc"
        generated.write_text(reference())
        print("reference", generated.stat().st_size, digest(generated), flush=True)

        def validate():
            check(inputs() == (build, link) and generated.read_text() == reference(), "recipe")

        validate()
        obj = Path(tmp) / "rank.o"
        target = Path(tmp) / "component"
        compile_line = build + ["-iquote", tmp, "-c", HERE / "draft_rank.cpp", "-o", obj]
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
        start = int(time.time())
        p = subprocess.run(
            [target],
            cwd=tmp,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=480,
        )
        check(len(p.stdout) < 1 << 20, "output limit")
        out = p.stdout.decode()
        print(out, end="", flush=True)
        check(p.returncode == 0 and identity() == record, "component execution")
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
        analyze(out)
        print("draft rank checks complete")


if __name__ == "__main__":
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial()
