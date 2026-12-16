"""Render an opt-in decode-only patch against the verified G8 trial sources."""
from pathlib import Path
import difflib
import hashlib
import subprocess
import sys

BASE = "3c18849d1ec6a9d737c05a691b0f339f502da6e5"
SOURCE = "587a88bea891b8c7be154c7d43df4339d6fe525f7be084171f387de290660a6a"


def generate(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)
    if (git("rev-parse","HEAD").strip().decode()!=BASE or git("ls-files","--others") or
        hashlib.sha256(git("diff","--no-ext-diff","--binary","HEAD")).hexdigest()!=SOURCE):
        raise ValueError("expected G8 sources")
    patch = []
    def emit(name, before, after):
        path = "engine/sycl/"+name
        patch.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),
                                         "a/"+path if before else "/dev/null","b/"+path))

    def change(path, edits):
        before = (root/"engine/sycl"/path).read_text()
        after = before
        for old, new in edits:
            if after.count(old)!=1:
                raise ValueError((path,old,after.count(old)))
            after = after.replace(old,new)
        emit(path,before,after)

    emit("include/strata/spec/qwen4_decode_width.hpp", "",
         Path(__file__).with_name("qwen4_decode_width.hpp").read_text())
    change("include/strata/core/dflash2.hpp", [
        ("    void set_max_drafts(int n);", """    void set_max_drafts(int n);
    void enable_decode_widths() { decode_widths_ = true; }
    bool decode_short_head(bool use_short) {
        if (!decode_widths_ || ndraft_ != 7) return false;
        short_head_ = use_short;
        return true;
    }"""),
        ("    int captured_decode_head_[kRows + 1] = {};",
         """    bool decode_widths_ = false;
    bool short_head_ = false;
    int decode_slot(int n) const { return short_head_ ? kRows+n : n; }
    int captured_decode_head_[2*kRows + 1] = {};"""),
        ("command_graph_exec_ptr exec_[kRows + 1]", "command_graph_exec_ptr exec_[2*kRows + 1]")])
    path = "src/core/dflash2.cpp"
    source = (root/"engine/sycl"/path).read_text()
    start = source.index("        const auto route = qwen4_decode_head::select")
    block = source[start:source.index("    } catch (const std::exception& e) {",start)]
    if block.count("ndraft_")!=7:
        raise ValueError("head call sites")
    change(path, [
        (block,"        const int head_rows = short_head_ ? 3 : ndraft_;\n"+block.replace("ndraft_","head_rows")),
        ("if (exec_[n]) return true;", "const int slot = decode_slot(n);\n    if (exec_[slot]) return true;"),
        ("&captured_decode_head_[n]", "&captured_decode_head_[slot]"),
        ("ok, exec_[n], err", "ok, exec_[slot], err"),
        ("    ndraft_ = n;", "    short_head_ = false;\n    decode_widths_ = false;\n    ndraft_ = n;"),
        ("""    for (int n = 1; n <= kRows; ++n)
        if (!capture(n, taps, err)) return false;""", """    if (decode_widths_ && ndraft_ != 7) { err = "unexpected DFlash2 maximum"; return false; }
    for (int bank = 0; bank <= int(decode_widths_); ++bank) {
        short_head_ = bank != 0;
        for (int n = 1; n <= kRows; ++n)
            if (!capture(n, taps, err)) return false;
    }
    short_head_ = false;"""),
        ("if (!exec_[n_new])", "const int slot = decode_slot(n_new);\n    if (!exec_[slot])"),
        ("*exec_[n_new]", "*exec_[slot]"),
        ("const bool made = i < ndraft_;", "const bool made = i < (short_head_ ? 3 : ndraft_);")])

    path = "src/program/generate.cpp"
    change(path, [
        ('#include "strata/spec/qwen4_decode_budget.hpp"',
         '#include "strata/spec/qwen4_decode_budget.hpp"\n#include "strata/spec/qwen4_decode_width.hpp"'),
        ("    strata::qwen4_decode::Budget decode_budget;", r'''    // 1 wide, 2 fixed short verification, 3 adaptive verification,
    // 4 fixed short generation, 5 adaptive generation and verification.
    // Every trial captures the same two sets of graphs at startup.
    const int width_mode = [] {
        const char* v = std::getenv("STRATA_QWEN4_DF2_WIDTH");
        if (!v) return 0;
        return *v >= '0' && *v <= '5' && !v[1] ? *v-'0' : -1;
    }();
    if (width_mode && (width_mode < 0 || !qwen4_draft || !o.serve || o.draft != "dflash2" ||
                       o.spec != 8 || (o.draft_cap && o.draft_cap != 8) || o.mtp_max_t > 0 ||
                       o.pipeline_windows > 0 || o.batch > 0 || multi_gpu ||
                       o.suffix_draft > 0 || o.lookup_chain > 0 || !(o.draft_conf > 0))) {
        std::fprintf(stderr,"strata: unsupported Qwen4 DFlash2 width mode or configuration\n");
        return 2;
    }
    strata::qwen4_decode::Budget decode_budget;'''),
        ("    // THE HEAD BEFORE THE CACHE,", r'''    if (width_mode && !use_df2) {
        std::fprintf(stderr,"strata: width selection requires active DFlash2\n");
        return 2;
    }
    // THE HEAD BEFORE THE CACHE,'''),
        ("            if (!ver.tapping()) why_not", r'''            if (width_mode) {
                df2.enable_decode_widths();
                std::fprintf(stderr,"strata: Qwen4 DFlash2 width mode %d\n",width_mode);
            }
            if (!ver.tapping()) why_not'''),
        ("            bool first_window = true;\n            int64_t produced_n", """            strata::qwen4_decode::CandidateCount width_policy;
            int proposed = 7;
            double proposal_ms = 0;
            int short_rounds = 0, wide_rounds = 0;
            bool first_window = true;
            int64_t produced_n"""),
        ("                if (!df2.draft(ver.tap_dev(), a_ + 1, p, outv[(size_t) a_], dd, pp, err)) return false;", """                Clock::time_point begin_head;
                if (width_mode) {
                    proposed = width_mode == 1 ? 7 : (width_mode == 2 || width_mode == 4 ? 3 : width_policy.next());
                    if (!df2.decode_short_head(width_mode >= 4 && proposed == 3)) {
                        err = "DFlash2 width selection failed";
                        return false;
                    }
                    begin_head = Clock::now();
                }
                if (!df2.draft(ver.tap_dev(), a_ + 1, p, outv[(size_t) a_], dd, pp, err)) return false;
                if (width_mode) proposal_ms = std::chrono::duration<double,std::milli>(Clock::now()-begin_head).count();"""),
        ("                    T = head_only ? 1 : strata::spec::choose_window(wr);",
         """                    if (width_mode) wr.start = wr.cap = std::min(wr.cap, proposed+1);
                    T = head_only ? 1 : strata::spec::choose_window(wr);"""),
        ("                const bool skip_next_draft = decode_budget.head_only(max_new - produced_n);", """                if (width_mode && timed_round && !eos && !head_only && remaining >= 8 && !stop_req.load()) {
                    const double verify_ms = std::chrono::duration<double,std::milli>(Clock::now()-round0).count();
                    if (proposed == 3) ++short_rounds;
                    else ++wide_rounds;
                    if (width_mode == 3 || width_mode == 5)
                        width_policy.observe(proposed, T, a+1, proposal_ms+verify_ms);
                }
                const bool skip_next_draft = decode_budget.head_only(max_new - produced_n);"""),
        ("            decode_trace.finish();\n            // the last commit", r'''            decode_trace.finish();
            if (width_mode) std::fprintf(stderr,"Qwen4 decode widths short=%d wide=%d\n",short_rounds,wide_rounds);
            // the last commit''')])
    return "".join(patch)


if __name__=="__main__":
    sys.stdout.write(generate(Path(sys.argv[1])))
