"""Choose a smaller PP launch threshold while leaving the 2048 chunk preference intact."""

import fcntl
import tempfile
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import capacity_build as capacity
import dual_unit as unit
from dual_unit import check, LOCK, ROOT

FILES = capacity.FILES + (str(Path(__file__).resolve().relative_to(ROOT)),)
GEN = capacity.GEN
DECL = """        // Plan and execute the same PP segment. Do not resize the
        // verifier, the tap ring, long-input subchunks or the TG cache.
        const int short_prefill = [&]() -> int {
            const char* value=std::getenv("STRATA_ROW_PP_SUFFIX");
            if (!value || std::string(value)=="0") return 0;
            if (value[0]<'1' || value[0]>'3' || value[1] || !row_engine::active() ||
                o.prefill_chunk!=2048 || !pf_borrow || multi_gpu || kvg.on ||
                o.batch!=0 || o.ep_device>=0 || o.pipeline_windows>0 ||
                !use_df2 || !qwen4_draft)
                throw std::logic_error("short PP unsupported configuration");
            return value[0]-'0';
        }();
        const int64_t prefill_segment_floor = short_prefill ? 1024 : 0;
"""

# A diagnostics-only branch. A missing, short or malformed follow file used to
# leave the remaining labels to free generation, invalidating aligned scoring.
FOLLOW = r"""            if (const char* forced_file = std::getenv("STRATA_FOLLOW"); forced_file && row_logits_fd) {
                if (max_new!=1 && max_new!=4)
                    throw std::logic_error("unexpected forced label count");
                std::ifstream labels(forced_file, std::ios::binary);
                for (int i=0; i<max_new; ++i) {
                    std::string field;
                    if (!(labels >> field) || field.size()>6 || field.find_first_not_of("0123456789")!=std::string::npos)
                        throw std::logic_error("expected a plain decimal label");
                    const int id=std::stoi(field);
                    if (id<0 || id>=248045)
                        throw std::logic_error("missing or invalid forced label");
                    fol.push_back(id);
                }
                labels>>std::ws;
                if (!labels.eof() || labels.bad() || std::remove(forced_file)!=0)
                    throw std::logic_error("trailing label or unlink error");
                std::fprintf(stderr,"ROWLABELS %zu",fol.size());
                for (auto id: fol) std::fprintf(stderr," %d",int(id));
                std::fputc('\n',stderr);
            } else """


def label_reader_check():
    """Compile the injection itself. No engine flags, assets or device needed."""
    from run import IC

    test = (
        r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
static bool accept(int max_new, const char* row_logits_fd) {
    std::vector<int32_t> fol;
    try {
"""
        + FOLLOW
        + r""" { return false; }
    } catch (const std::logic_error&) {
        return false;
    }
    return fol == (max_new==1 ? std::vector<int32_t>{0} :
                                 std::vector<int32_t>{17,42,0,248044});
}
int main() {
    constexpr const char* path = "labels";
    if (setenv("STRATA_FOLLOW", path, 1) || accept(1, "9")) return 1;
    for (const char* s : {"", "17 42 0", "-1 42 0 1", "1+2 3 4", "17 42 0 248045",
                          "1 ab 0 1", "17 42 0 248044 3", "17 42 0 248044x",
                          "99999999999999 42 0 1"}) {
        std::ofstream(path) << s;
        if (accept(4,"9") || std::remove(path)) return 2;
    }
    std::ofstream(path) << "17 42 0 248044\n";
    if (accept(3,"9") || accept(4,nullptr) || !accept(4,"9") || accept(4,"9")) return 3;
    std::ofstream(path) << "0\n";
    if (!accept(1,"9") || accept(1,"9")) return 4;
    std::puts("reader coverage passed");
}
"""
    )
    with tempfile.TemporaryDirectory(prefix="strata-pp-check-") as folder:
        cpp, exe = (Path(folder) / f for f in ("reader.cpp", "component"))
        cpp.write_text(test)
        child = unit.env()
        flags = [IC + "/bin/icpx", "-std=c++20", "-O2", "-march=znver3"]
        print(unit.command(flags + [cpp, "-o", exe], folder, child, 120))
        record = exe.stat().st_size, unit.digest(exe)
        unit.validate(FILES)
        check(
            cpp.read_text() == test and record == (exe.stat().st_size, unit.digest(exe)),
            "label parser identity",
        )
        result = unit.command([exe], folder, child, 10)
        check(
            "reader coverage passed" in result and record == (exe.stat().st_size, unit.digest(exe)),
            "label parser proof",
        )
        print("label guard", sys.argv[1], record, result, flush=True)


# Both arms still have to qualify for the existing two-chunk route.
# Only the selected segment may request the larger workspace. Its logical
# row count, checkpoint horizon, KV state, taps and TG layout are unchanged.
SLOT_COUNT = "            const int64_t k = cache_slots_for(*p.cache, bytes_out);"
SINGLE = """            if (short_prefill >= 2 && tokens > 1024 && tokens <= 2048) {
                if (W != tokens || T_c != 1024) return false;
                const uint64_t larger = strata::prefill::Prefill::qwen4_layer_major_bytes_needed(
                    g, *p.ses, 2048, W, p.sp->src_present());
                if (larger < bytes_out || larger > max_bytes) return false;
                bytes_out = larger;
                // Mode 3 borrows the same suffix but runs the original two chunks.
                if (short_prefill == 2) T_c = 2048;
            }
"""


def render():
    unit.validate(FILES)
    base = capacity.render()
    anchor = "        auto lm_plan_for = [&](const PfPart& p, int64_t tokens,"
    check(
        base.count(anchor) == base.count(SLOT_COUNT) == 1
        and base.count("tokens <= o.prefill_chunk") == 2
        and base.count("(b0 - a0) > o.prefill_chunk") == 1,
        "segment threshold",
    )
    # Keep the usual chunk when this trial is off. Other configurations can
    # still change it during setup, or as part of an elastic-cache negotiation.
    macro = "(prefill_segment_floor ? prefill_segment_floor : o.prefill_chunk)"
    guard = "        const int64_t input_output_limit = o.max_context - (row_full_context ? 0 : 8);"
    check(base.count(guard) == 1, "serial route identity")
    follow = '            if (const char* fp = std::getenv("STRATA_FOLLOW")) {'
    check(base.count(follow) == 1, "follow reader")
    finish = "            return true;\n        };\n        sp.on_chunk = "
    restore = "            // KV streaming: the drafter's ring may hold cells past `resume`"
    check(base.count(finish) == base.count(restore) == 1, "automatic checkpoint trace")
    saved = r"""            if (std::getenv("STRATA_ROW_CHECK_LOGITS_FD"))
                for (const ConvCheckpoint& k: checks) if ((int64_t)k.ids.size()==L)
                    std::fprintf(stderr,"ROWCP keep %lld\n",(long long)L);
"""
    mounted = r"""            if (std::getenv("STRATA_ROW_CHECK_LOGITS_FD") && resume>0 &&
                !from_live && reread_to<0)
                std::fprintf(stderr,"ROWCP mount %lld\n",(long long)resume);
"""
    before = '                        if (q4_report_plan)\n                            std::fprintf(stderr, "Q4 loan first='
    after = '                    std::fprintf(stderr,"ROWKEPT '
    marker = "            auto refill_issue = [&](PfPart& p, std::string& e) -> bool {"
    check(all(base.count(s) == 1 for s in (before, after, marker)), "owner trace anchors")
    ledger = r"""            auto trace_pp_slots = [&](const PfPart& part, const char* stage) {
                if (!row_check_slots) return;
                const int count=int(part.cache->slots());
                std::vector<int> keys(count,-1);
                for(int key=0;key<10240;++key) {
                    const int slot=host_res[key];
                    if(slot<0) continue;
                    if(slot>=count || keys[slot]!=-1) throw std::runtime_error("PP duplicate slot");
                    keys[slot]=key;
                }
                std::string out;
                for(int key:keys) {
                    if(key<0) throw std::runtime_error("PP missing slot");
                    out+=" "+std::to_string(key);
                }
                std::fprintf(stderr,"ROWKEYS %s%s\n",stage,out.c_str());
            };
"""
    return (
        base.replace(anchor, DECL + anchor)
        .replace(SLOT_COUNT, SINGLE + SLOT_COUNT)
        .replace(marker, ledger + marker)
        .replace(before, '                        trace_pp_slots(p,"lend");\n' + before)
        .replace(after, '                    trace_pp_slots(p,"return");\n' + after)
        .replace(finish, saved + finish)
        .replace(restore, mounted + restore)
        .replace(follow, FOLLOW + follow.lstrip())
        .replace(
            guard,
            """        if (prefill_segment_floor && (!row_full_context || o.prefill_chunk!=2048))
            throw std::logic_error("serial Unbound prefill segment trial only");
"""
            + guard,
        )
        .replace("tokens <= o.prefill_chunk", "tokens <= " + macro)
        .replace("(b0 - a0) > o.prefill_chunk", "(b0 - a0) > " + macro)
    )


def identity(work, revision, products):
    unit.identity(work, revision, products, FILES)
    check((work / GEN.name).read_text() == render(), "short PP binary source")


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        render()
        label_reader_check()
        unit.relink(GEN, render, "strata-row-suffix-")
