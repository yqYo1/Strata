"""Render the private Qwen4 state observer for the regular CMake fixture target."""
from pathlib import Path
import sys

from qwen4_dflash2_check import PYTHON, REPO, admit, digest, git, require

STATE = Path.home() / ".local/state/strata-sycl/qwen4-arc-0178-opt-panel"
EXE = STATE / "build/q4_context_gate"
PROGRAM = Path.home() / "ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-width/engine/sycl/src/program"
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
    # Only the fixture can synthesize an accepted EOS. Feed the EOS to
    # the verifier as an actual input, then force the preceding prediction.
    bound = "                decode_budget.constrain(remaining, T, chain_n, from_sfx);"
    src = replace(src, bound, """
                static const bool force_stop = std::getenv("STRATA_Q4_FORCE_MATCHED_STOP") != nullptr;
                const bool test_stop = force_stop && max_new == 8 && produced_n == 1;
                if (test_stop) { T = 2; chain_n = 0; from_sfx = false; }
""" + bound)
    before = "                for (int i = 0; i < chain_n; ++i) window[(size_t) (T_mtp + i)] = cbuf[(size_t) i];"
    src = replace(src, before, before + """
                if (test_stop) window[1] = int32_t(o.eos_ids.at(0));""")
    accept = "                const auto prefix = decode_budget.prefix(a, outv.data(), o.eos_ids, true);"
    match = ("                int a = 0;\n"
             "                while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;\n")
    src = replace(src, match + accept,
                  "                if (test_stop) outv[0] = window[1];\n" + match +
                  "                const int matches = a;\n" + accept)
    marker = "                const bool skip_next_draft = decode_budget.head_only(max_new - produced_n);"
    src = replace(src, marker, marker + """
                std::fprintf(stderr, "Q4 budget matches=%d accepted=%d left=%lld skip=%d forced=%d lookup=%d chain=%d\\n",
                             matches, prefix.accepted, (long long)remaining, int(skip_next_draft), int(test_stop),
                             int(from_sfx), chain_n);""")
    # Independently stage the verifier's rows through the original
    # synchronous MTP prefill interface, only in a separate reference run.
    call = "                    if (!ver.wait_commit(err) || !mtp.decode_context(a + 1, outv.data(), p, err)) {"
    src = replace(src, call, """
                    static const bool via_prefill = std::getenv("STRATA_Q4_MTP_REFERENCE") != nullptr;
                    bool ok_end = ver.wait_commit(err);
                    if (ok_end && via_prefill) {
                        try {
                            auto update = mtp.begin_decode_update();
                            ok_end = update.finish(mtp.prefill(ver.final_R_all(), outv.data(), a + 1, p, err, true));
                        } catch (const std::exception& failure) {
                            ok_end = false;
                            err = failure.what();
                        }
                    } else if (ok_end) {
                        ok_end = mtp.decode_context(a + 1, outv.data(), p, err);
                    }
                    if (ok_end)
                        std::fprintf(stderr, "Q4 MTP end pos=%lld rows=%d reference=%d next=%d\\n",
                                     (long long)p, a + 1, int(via_prefill), int(outv[size_t(a)]));
                    if (!ok_end) {""")
    # A queue wait can hand async errors to a nonthrowing callback. Arm a
    # dedicated error status on the real main queue in all four probe arms.
    first = '#include "strata/core/dflash2.hpp"'
    src = replace(src, first, first + '\n#include "strata/kernels/qwen4_prefill_dispatch.hpp"')
    main = "    dpct::queue_ptr main_stream = &dpct::get_in_order_queue();"
    src = replace(src, main, main + """
    const bool q4_intervals = std::getenv("STRATA_QWEN4_PREFILL_PROBE") != nullptr;
    auto q4_error = q4_intervals ? std::make_shared<std::atomic<bool>>(false) : nullptr;""")
    queue = "main_stream = dpct::get_current_device().create_queue(true)"
    src = replace(src, queue, """main_stream = !q4_intervals ? dpct::get_current_device().create_queue(true)
                : dpct::get_current_device().create_in_order_queue_with_handler(
                    [q4_error](sycl::exception_list errors) noexcept {
                        if (errors.size() == 0) return;
                        q4_error->store(true);
                        std::fputs("Q4 probe async failure on compute queue\\n", stderr);
                    })""")
    stream = "    void* const main_cs = (void*) main_stream;"
    src = replace(src, stream, stream + """
    if (q4_intervals) strata::prefill::qwen4::PrefillDispatch::observed_queue = main_cs;""")
    observe = "        auto observe = [&](bool restoring) -> int {"
    src = replace(src, observe, observe + """
            if (q4_intervals) {
                main_stream->wait_and_throw();
                if (q4_error->load()) return 1;
                std::fputs("Q4 probe main queue complete\\n", stderr);
            }""")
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
