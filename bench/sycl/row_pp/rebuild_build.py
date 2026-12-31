"""Build a bounded PP-only history replay in the 1M serial worker."""

import fcntl
from pathlib import Path
import sys
import textwrap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import upmix_build as mix
from upmix_build import LOCK, ROOT, check, edit, pp_link, prior, shift, unit, wide_render

HOST = pp_link.CORE / "dflash2.cpp"
PATCH = HERE / "rebuild.inc"
FILES = mix.FILES + tuple(str(p.resolve().relative_to(ROOT)) for p in (Path(__file__), PATCH))
INPUTS = {
    "src/core/dflash2.cpp": "2d66a37b6727952992fdb2cd996054f083f6279ddbaa4cdec5dfba9cd983d709",
    "include/strata/core/dflash2.hpp": "1b05dd139986b5eb03060875acde396d9329578b26eb027a47e13f79076c4ee5",
    "include/strata/core/qwen4_draft_queue.hpp": "9459e4b1a85ac861fc1777dccfb714d5f37a5c97649048b0ab32ceebb2614f3c",
    "include/strata/kernels/dflash2_prefill.hpp": "92596bebbf73dd5e444d36b47f23cb774d5bd813239d4a539dfaf0bd6187e725",
    "include/dpct/device.hpp": "41b0a63fbfea70d1b0e12708f73998865d6e826606ab4103cafd30c5828286fd",
}
POLICY = r"""
struct Qwen4PPHistory {
    int mode;
    bool audit;
};
Qwen4PPHistory qwen4_pp_history() {
    static const auto config = []() -> Qwen4PPHistory {
        if (!kQwen4Draft) return {};
        auto option = [](const char* name, char maxval) {
            const char* p = std::getenv(name);
            if (!p) return 0;
            if (*p < '0' || *p > maxval || p[1]) throw std::invalid_argument(name);
            return *p - '0';
        };
        const int mode = option("STRATA_ROW_PP_HISTORY", '4');
        const bool audit = option("STRATA_ROW_PP_HISTORY_CHECK", '1') != 0;
        if ((audit && mode != 4) || (mode && (std::getenv("STRATA_DF2_RING_LOG") ||
            std::getenv("STRATA_DF2_NO_PROMPT_CTX") || std::getenv("STRATA_DF2_GEMM4"))))
            throw std::invalid_argument("PP history options");
        return {mode, audit};
    }();
    return config;
}
"""


def bases():
    for name, sha in INPUTS.items():
        check(unit.digest(HOST.parents[2] / name) == sha, name)


def render():
    bases()
    src = HOST.read_text()
    start = src.index("bool Dflash2Drafter::rebuild(")
    a = src.index("    CommonTransfer transfer(*this);", start)
    b = src.index("    for (int32_t p : pos) slot_pos_", a)
    block = src[a:b]
    check(block.count("record_kv(") == 1 and block.endswith("    transfer.complete = true;\n"),
          "original PP replay")
    call = "    auto original = [&]() -> bool {\n" + textwrap.indent(block, "    ")
    src = src[:a] + call + "        return true;\n    };\n" + PATCH.read_text() + src[b:]
    anchor = "constexpr int kMetaInts = 32;"
    src = edit(src, anchor, POLICY + anchor)
    load = "bool Dflash2Drafter::load(const std::string& path, int device, std::string& err, bool checked_prefill) try {"
    src = edit(src, load, load + "\n    (void) qwen4_pp_history();")
    # A trial failure cannot silently resume as a cold drafter.
    fail = "if (!rebuild(lo, hi, &rebuilt, &missing, err)) {"
    src = edit(src, fail, fail + """
            if (qwen4_pp_history().mode) {
                std::fprintf(stderr, "PP history error: %s\\n", err.c_str());
                return false;
            }""")
    return "#include <cmath>\n" + src


def units():
    return ((pp_link.QSA, shift.render), (shift.PREFILL, mix.prefill),
            (wide_render.GEN, mix.late_entry), (prior.ARENA, prior.dispatch),
            (prior.DRAFT, prior.top), (HOST, render))


def validate():
    unit.validate(FILES)
    pp_link.inputs()
    bases()


def identity(work, revision, products, *, render_all):
    check(work != pp_link.CAPACITY, "distinct PP history worker")
    # Each HTTP boundary already runs live.verify and public.verify.
    # Recheck recipe sources, input pins, generated source hashes, each
    # object and the actual executable here. Independently regenerate all
    # six units before and after the complete session.
    bases()
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    items = units()
    check(len(items) == 6 and len(products) == 13 and set(products) ==
          {"strata"} | {p.name for p, _ in items} | {p.with_suffix(".o").name for p, _ in items},
          "PP history products")
    unit.identity(work, revision, products, FILES)
    if render_all:
        validate()
        for p, emit in items:
            check((work / p.name).read_text() == emit(), p.name)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        render()
        pp_link.relink(shift.render, "strata-row-rebuild-", prefill_view=mix.prefill,
                       entry_render=mix.late_entry, decode_units=units()[3:])
        validate()
