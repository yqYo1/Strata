"""Render the serial DF2-only diagnostic. Never select the paired arms for serving."""

import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_pp"))
from dual_unit import ROOT, LOCK, check, relink, validate, digest
import capacity_build

HEADER = HERE / "decode_price.hpp"
GEN = capacity_build.GEN
FILES = capacity_build.FILES + tuple(str(p.relative_to(ROOT)) for p in (HEADER, Path(__file__).resolve()))


def render():
    validate(FILES)
    kernel = GEN.parents[2] / "include/strata/spec/qwen4_decode_budget.hpp"
    common = GEN.parents[3] / "include/strata/spec/window_rule.hpp"
    check(
        digest(kernel) == "b766f65e608303195601e9597fd9c1f334353bb470dc334e150f93e4a5f47be0"
        and digest(common) == "c748f850261bc8f7d07e639bdb9d4b3bff2c00f43dea7a9001e6bd9fb70e296b",
        "verified serial rules",
    )
    source = capacity_build.render()

    def after(line, addition):
        nonlocal source
        if source.count(line) != 1:
            raise ValueError(line)
        source = source.replace(line, line + addition)

    # Never alter the public model or the cold request prefix. Instrument
    # the fixed-capacity serial branch only. Window zero is the anchor.
    after(
        '            const bool probe_prefix=std::getenv("STRATA_ROW_PREFIX_PROBE")!=nullptr;',
        r"""
            row_engine::decode_price::Trace price;
            if (price.mode && (!row_full_context || !row_policy.automatic || row_policy.audit ||
                               probe_prefix || !draft_on || S_mtp!=8 || DS<7 ||
                               o.draft_conf!=0.4 ||
                               !std::getenv("STRATA_DECODE_TIMING")))
                throw std::logic_error("unsupported width observation");
            if (price.paired() && (!fixed_interval || o.adapt_every!=0 || !row_policy.keep ||
                                   !row_policy.keep_first()))
                throw std::logic_error("paired replay needs fixed placement and first proposal");""",
    )
    after(
        capacity_build.WINDOW,
        r"""
                const auto decision = row_engine::decode_price::choose(price.mode,T);
                row_engine::decode_price::Window price_row{};
                DecSnap price_prev{};
                Clock::time_point price_draft_end;
                if (price.mode) {
                    if (from_sfx || chain_n || !fol.empty() || T<1 || T>8 ||
                        remaining<8 || row_room<8 || head_only)
                        throw std::logic_error("unexpected width inputs");
                    price_row.at=p;
                    price_row.natural=T;
                    price_row.width=decision.width;
                    price_row.forced=int(row_extended);
                    price_row.hot=int(row_policy.high);
                    price_row.pending=int64_t(pending.size());
                    price_row.mix(x);
                    if (!first_window && !head_only) {
                        std::copy_n(dprob.data(),7,price_row.probs.begin());
                        for (size_t i=0;i<7;++i) price_row.mix(drafts[i]);
                    }
                    price_prev=dec_snap();
                    T=decision.width;
                }""",
    )
    after(
        "                while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;\n"
        "                ",
        r"""if (price.mode) {
                    price_row.matched=a;
                    // Match every common greedy row, even after a rejection.
                    for (int r=0; r<decision.advance; ++r) price_row.mix(outv[size_t(r)]);
                    if (decision.width==decision.natural) {
                        const auto raw=decode_budget.prefix(a,outv.data(),o.eos_ids,true);
                        const auto& ids=o.eos_ids;
                        const int64_t last=outv[size_t(raw.last)];
                        price_row.full_eos=std::find(ids.begin(),ids.end(),last)!=ids.end() ? raw.last+1 : 0;
                    }
                    a=decision.clamp(a);
                }
                """,
    )
    after(
        "                    const Clock::time_point tw3 = Clock::now();\n"
        "                    auto msd = [](Clock::time_point a0, Clock::time_point b0) { return std::chrono::duration<double, std::milli>(b0 - a0).count(); };",
        r"""
                    if (price.mode) price_draft_end=tw3;""",
    )
    before = "                if (timed_round && !eos && chain_n == 0)"
    check(source.count(before) == 1, "join boundary")
    source = source.replace(
        before,
        r"""                if (price.mode) {
                    const auto end=Clock::now();
                    price_row.accepted=prefix.accepted;
                    price_row.committed=a+1;
                    price_row.eos=int(eos);
                    price_row.limit=row_limit;
                    price.note(price_row,{round0,tw0,tw1,tw2,price_draft_end,end},price_prev,dec_snap());
                }
"""
        + before,
    )
    after("            row_policy.report();", "\n            price.report();")
    return '#include "' + str(HEADER) + '"\n' + source


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        relink(GEN, render, "strata-row-price-")
