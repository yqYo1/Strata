"""Compose the checked ESIMD PP mixer with the existing serial TG worker."""

import fcntl
from pathlib import Path
import sys
import textwrap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import victim_build as prior
from victim_build import LOCK, ROOT, check, fit, pp_link, shift, unit, wide_render

PASS = HERE / "upmix_pass.hpp"
FILES = tuple(dict.fromkeys(prior.FILES + tuple(
    str(p.resolve().relative_to(ROOT)) for p in (Path(__file__), PASS, HERE / "upmix.hpp")
)))


def edit(src, old, new):
    check(src.count(old) == 1, ("PP mix anchor", old[:60], src.count(old)))
    return src.replace(old, new)


def late_entry():
    # Do not read the TG victim selector, or allocate a checker, until after
    # the first PP. Keep the queue, address table and exchange hooks intact.
    gen = "#include <optional>\n" + prior.entry()
    gen = edit(gen, "row_tg::VictimLease tg_victims(*adapt_stream, row_check_slots);",
               "std::optional<row_tg::VictimLease> tg_late;")
    gen = edit(gen, "if (tg_victims.active()) {", "if (tg_late && tg_late->active()) {")
    gen = edit(gen, "tg_victims.save(swaps,", "tg_late->save(swaps,")
    start = "            tg_victims.begin(ss, use_lease);"
    gen = edit(gen, start, """            if (!tg_late) tg_late.emplace(*adapt_stream, row_check_slots);
            auto &tg_victims = *tg_late;
""" + start)
    check(gen.index("const Clock::time_point d0 = Clock::now();") < gen.index("tg_late.emplace(")
          < gen.index("tg_victims.begin(") and gen.count("tg_late.emplace(") == 1, "TG boundary")
    return gen


def prefill():
    src = f'#include "{PASS}"\n' + fit.sources()[1]
    marker = "        auto row_trial = row_prefill_trial::open(*cs, m.row_resident, W_mw, L, N, K, NEr);"
    src = edit(src, marker, marker + """
        ::row_pp::upmix::Pass row_mix(*m.cs, row_trial && cs == m.cs && !copy_events && !kv_prefetch &&
            !probe && L == 40 && K == 8 && NEr == 256 && HC == 4 && D == 8192 && LR == 256 &&
            N == 2048 && T_c == 2048 && !gr_unfused());""")
    lo = "                    if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo)) return false;"
    hi = '                        if (l<4) { trace_rows("mixed",m.mixed_h,N*2); trace_rows("bf",m.mixed_bf,N*2); }'
    original = src[src.index(lo):src.index(hi)]
    check(original.count("bf16_proj(") == 2 and original.count("gr_mix_r(") == 1 and
          original.count("gr_mix(") == 1 and len(original.splitlines()) == 7, "reference")
    replacement = """                    const int mix_mode = row_mix.mode(int(T));
                    if (!mix_mode || row_mix.checking()) {
""" + textwrap.indent(original, "    ") + """                    }
                    if (mix_mode) {
                        if (T != 2048 || row_clock || !wu->data || wu->kind != core::WeightKind::Bf16InF32 ||
                            wu->ne0 != LR || wu->ne1 != D || !wn->data || !m.grs || !m.R || !m.lo16 ||
                            !m.gated || !m.mixed || !m.mixed_bf || !m.mixed_h || m.mixed_bf_lo ||
                            m.lo16_lo || m.xn16_lo || !m.inj || !m.xn16)
                            throw std::logic_error("PP channel use");
                        ::row_pp::upmix::Chunk args{m.lo16, (const uint16_t*)wu->data, m.R, m.grs,
                            (const float*)wn->data, m.gated, m.mixed, m.mixed_bf, m.mixed_h};
                        if (row_mix.checking()) row_mix.save(args, m.inj);
                        auto inject = [&]() {
                            return bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err, 0,
                                             m.xn16_lo, ldx != D ? ldx : 0);
                        };
                        if (mix_mode == 3) {
                            ::row_pp::upmix::project<16, true>(*m.cs, args);
                        } else {
                            ::row_pp::upmix::project<16, false>(*m.cs, args);
                            if (mix_mode == 1 && !inject()) return false;
                            gr_mix_r(m.R, m.grs, args.norm, m.gated, m.mixed, m.mixed_bf, T,
                                     m.cs, m.mixed_h, m.mixed_bf_lo);
                        }
                        if (mix_mode != 1 && !inject()) return false;
                        if (row_mix.checking()) row_mix.compare(args, m.inj, int(l), int(c), half);
                    }
"""
    src = edit(src, original, replacement)
    end = "        if (row_trial) row_prefill_trial::finish(*row_trial);"
    return edit(src, end, end + "\n        row_mix.finish(mw_pos0, W_mw);")


def validate():
    unit.validate(FILES)
    pp_link.inputs()


def identity(work, revision, products):
    validate()
    check(work != pp_link.CAPACITY, "distinct PP worker")
    unit.identity(work, revision, products, FILES)
    units = [(pp_link.QSA, shift.render()), (shift.PREFILL, prefill()),
             (wide_render.GEN, late_entry()), (prior.ARENA, prior.dispatch()), (prior.DRAFT, prior.top())]
    check(set(products) == {"strata"} | {p.name for p, _ in units} |
          {p.with_suffix(".o").name for p, _ in units}, "PP worker products")
    for path, text in units:
        check((work / path.name).read_text() == text, path.name)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        prefill()
        late_entry()
        pp_link.relink(shift.render, "strata-row-mixer-", prefill_view=prefill, entry_render=late_entry,
                       decode_units=((prior.ARENA, prior.dispatch), (prior.DRAFT, prior.top)))
        validate()
