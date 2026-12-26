"""Use the full context for serial Qwen4 DF2 when the verifier clips every window."""
import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dual_unit as unit
from dual_unit import ROOT, LOCK, BASE, CORE, check

GEN = CORE.parent / "program/generate.cpp"
FILES = tuple(str(p.relative_to(ROOT)) for p in (Path(__file__).resolve(), Path(unit.__file__)))
READY = r'''        std::printf("READY %lld stop\n", (long long) o.max_context);'''
ADMIT = '''o.max_context < 8 || n < 0 || max_new < 0 || n > o.max_context - 8 || max_new > o.max_context - 8 - n'''
LIMIT = '''                decode_budget.constrain(remaining, T, chain_n, from_sfx);'''

# READY is scoped to the actual worker, including when a server restarts it.
CAPABILITY = r'''        const bool row_full_context =
            row_engine::active() && qwen4_draft && use_df2 && decode_budget.flags() == 3 &&
            !multi_gpu && o.batch == 0 && o.pipeline_windows <= 0 && o.ep_device < 0 &&
            !kvg.on && !o.suffix_draft && !o.lookup_chain && !o.vision && !remote_opt;
        const int64_t input_output_limit = o.max_context - (row_full_context ? 0 : 8);
        std::printf("READY %lld stop%s\n", (long long) o.max_context, row_full_context ? " ctx_reserve=0" : "");'''

# A prompt of n tokens has n-1 committed rows when verification starts.
# The newest emitted token is the next input, not a second committed row.
WINDOW = r'''                // Independently bound both the request remainder and verifier extent.
                // Keep the normal draft width until a limit actually clips it.
                const auto row_room = o.max_context - p;
                if (row_full_context && (p < 0 || row_room <= 0)) {
                    std::puts("ERR invalid decode position");
                    return 1;
                }
                decode_budget.constrain(row_full_context ? std::min<int64_t>(remaining, row_room) : remaining,
                                        T, chain_n, from_sfx);'''

# This affects layer-major PP only. The configured maximum can still
# select the narrow control. The actual read length never changes.
LOAN = "                    if (lm_plan_for(p, tokens, lm_tc, lm_w, lm_first, lm_bytes)) {"
PP_PLAN = '''                    const int64_t pp_cap = row_engine::active() ?
                        row_prefill_limit(begin, tokens, pp_next_check, o.prompt_cache_every) : INT64_MAX;
                    if (lm_plan_for(p, std::min(tokens, pp_cap), lm_tc, lm_w, lm_first, lm_bytes)) {'''
PP_LIMIT = '''
// Retain the shorter cancellation and checkpoint interval at deep positions.
static constexpr int64_t row_prefill_limit(int64_t begin, int64_t count, int64_t next, int64_t every) {
    if (begin + count > 65536) return 8192;
    if (every > 0 && next != INT64_MAX &&
        (next <= begin || (next - begin) % 16384 || every % 16384)) return 8192;
    return 16384;
}
static_assert(row_prefill_limit(0, 65536, 16384, 16384) == 16384);
static_assert(row_prefill_limit(1, 65536, INT64_MAX, 0) == 8192);
static_assert(row_prefill_limit(8192, 32768, 16384, 16384) == 8192);
static_assert(row_prefill_limit(1024, 32768, 17408, 16384) == 16384);
static_assert(row_prefill_limit(0, 32768, 8192, 8192) == 8192);
'''


def render():
    unit.validate(FILES)
    source = unit.sources()[GEN]
    check((BASE / GEN.name).read_text() == source, "base generator")
    for before, after in (
        (READY, CAPABILITY),
        (ADMIT, "o.max_context < 8 || n < 0 || max_new < 0 || n > input_output_limit || max_new > input_output_limit - n"),
        (LIMIT, WINDOW),
        ('#include "strata/spec/qwen4_decode_budget.hpp"',
         '#include "strata/spec/qwen4_decode_budget.hpp"\n' + PP_LIMIT),
        ("auto lend = [&](int64_t tokens,", "auto lend = [&](int64_t begin, int64_t tokens,"),
        ("!lend(to - at, err, win)", "!lend(at, to - at, err, win)"),
        (LOAN, PP_PLAN),
        ("lm_w <= p.sp->lm_window() && lm_tc == p.sp->lm_subchunk()",
         "lm_w <= p.sp->lm_window() && p.sp->lm_window() <= pp_cap && lm_tc == p.sp->lm_subchunk()"),
    ):
        check(source.count(before) == 1, before)
        source = source.replace(before, after)
    return source


def identity(work, revision, products):
    unit.identity(work, revision, products, FILES)
    check(render() == (work / GEN.name).read_text(), "public generator")


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        unit.relink(GEN, render, "strata-row-capacity-")
