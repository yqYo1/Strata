"""Render the private Qwen4 state observer for the regular CMake fixture target."""
from pathlib import Path
import sys

from qwen4_dflash2_check import PYTHON, REPO, admit, digest, git, require

STATE = Path.home() / ".local/state/strata-sycl/qwen4-arc-0178-opt-panel"
EXE = STATE / "build/q4_context_gate"
PROGRAM = Path.home() / "ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel/engine/sycl/src/program"
FIXTURE = "bench/sycl/q4_dflash2/observe.inc"
RECIPE = "tools/sycl/qwen4_tail_probe.py"
OUTPUT = STATE / "q4_context_gate.cpp"


def replace(code, old, new):
    require(code.count(old) == 1, old)
    return code.replace(old, new)


def render():
    # Move the exact native state reader into one local function so the
    # restored state is observed before any further prompt can rewrite it.
    name = PROGRAM / "generate.cpp"
    require(digest(Path(sys.executable)) == PYTHON, "observer generator Python")
    for item in (RECIPE, FIXTURE):
        require(git("hash-object", item) == git("rev-parse", "HEAD:" + item), item)
    require(name.is_file() and not name.is_symlink(), name)
    src = name.read_text()
    begin = src.index("            static const bool state_hash =")
    body = src.index("                // DEBUG: a fingerprint of every part", begin)
    end = src.index("\n            }\n            const int64_t req_hits", body)
    fn = ("        auto observe = [&](bool restoring) -> int {\n"
          "            if (live.empty() || int64_t(live.size()) > ss.max_cells || !live_ok) return 1;\n" +
          src[body:end] + "\n" +
          (REPO / FIXTURE).read_text() + "\n                return 0;\n        };\n")
    src = src[:begin] + """            if (cancelled || !std::getenv("STRATA_STATE_HASH") || observe(false)) return 1;
""" + src[end + len("\n            }\n"):]
    loop = "        for (;;) {\n            if (batch_on() || (piped && pipe_inflight())) {"
    src = replace(src, loop, fn + loop)
    restore = '                    std::printf("RESTORED %zu %zu %.1f\\n", live.size(), bytes, ms());'
    src = replace(src, restore, "                    if (observe(true)) return 1;\n" + restore)
    committed = "                if (use_df2) df2.note_rows(window.data(), a + 1, p);"
    src = replace(src, committed, committed + """
                std::fprintf(stderr, "Q4 verify pos=%lld width=%d commit=%d df2=%d\\n",
                             (long long)p, T, a + 1, int(use_df2 && draft_on && !from_sfx && !chain_n));""")
    return src


def verify_probe():
    admit(STATE)
    require(OUTPUT.read_bytes() == render().encode(), "observer source drift")
    return EXE


if __name__ == "__main__":
    if sys.argv[1:] == ["generate"]:
        # check_source has matched the entire native tree to the committed patches.
        # The generator, observer and rendered material are all build inputs.
        content = render()
        with OUTPUT.open("x") as f:
            f.write(content)
    elif sys.argv[1:] == ["verify"]:
        print(verify_probe())
    else:
        raise ValueError("expected generate or verify")
