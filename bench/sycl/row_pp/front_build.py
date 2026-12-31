"""Pair the segment policy with the fitted 1M PP worker. No TG replacement."""

import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rebuild_build as base
import suffix_build as suffix
from rebuild_build import LOCK, ROOT, check, edit, pp_link, shift, unit, wide_render

FILES = tuple(dict.fromkeys(base.FILES + suffix.FILES + (str(Path(__file__).resolve().relative_to(ROOT)),)))


def entry():
    src = suffix.adapt(base.mix.late_entry())
    # Separate actual PP segments from API read counts even without per-route
    # auditing. A request may switch between the two PP paths several times.
    marker = 'if (sp_ok && row_engine::active() && std::getenv("STRATA_ROW_MIXED_AUDIT"))'
    src = edit(src, marker, marker.replace('std::getenv("STRATA_ROW_MIXED_AUDIT")',
                                           '(q4_report_plan || std::getenv("STRATA_ROW_MIXED_AUDIT"))'))
    start = "                        wide_ready=wide;"
    src = edit(src, start, """                        if (prefill_segment_floor && tokens <= 2048 &&
                            (wide || pp_cap < tokens || lm_w != tokens || lm_tc != 1024))
                            throw std::logic_error("unexpected short PP loan");
""" + start)
    return src


def prefill():
    src = base.mix.prefill()
    begin = "        ::row_pp::upmix::Pass row_mix("
    src = edit(src, begin, r"""        const bool short_pp = row_trial && T_c == 1024 && n == W_mw &&
                              W_mw > 1024 && W_mw <= 2048;
        const bool trace_short = short_pp && std::getenv("STRATA_ROW_PP_SEGMENT_TRACE");
        uint64_t route_id[40], route_weight[40];
        int short_tails = 0, short_visits = 0;
""" + begin)
    src = edit(src, "N == 2048 && T_c == 2048 && !gr_unfused());",
               "N == 2048 && (T_c == 2048 || short_pp) && !gr_unfused());")
    # Neither short chunk reaches the 2048-row mixer. Count actual calls,
    # particularly at n==2048 where counting n/2048 would claim a full call.
    call = "                    const int mix_mode = row_mix.mode(int(T));"
    src = edit(src, call, call + r"""
                    if (short_pp) {
                        if (mix_mode || row_mix.checking() || T > 1024)
                            throw std::logic_error("short PP mix fallback");
                        ++short_tails;
                    }""")
    take = "            host_trace.take(l, mw_pos0, W_mw, m.lm.ids_host, m.lm.w_host);"
    src = edit(src, take, take + r"""
            if (trace_short) {
                using Trace = strata::prefill::row_bytes::HostTrace;
                if (l != short_visits || l >= 40 || rows != 8 * W_mw)
                    throw std::logic_error("short PP route shape");
                route_id[l] = Trace::fold(Trace::seed, m.lm.ids_host, rows * sizeof(int32_t));
                route_weight[l] = Trace::fold(Trace::seed, m.lm.w_host, rows * sizeof(float));
                ++short_visits;
            }""")
    finish = "        row_mix.finish(mw_pos0, W_mw);"
    return edit(src, finish, r"""        if (short_pp) {
            if (short_tails != 160 || (trace_short && short_visits != 40))
                throw std::logic_error("short PP coverage");
            std::fprintf(stderr, "ROWMIX 0 0 %lld %lld 0 %d 0\n",
                         (long long)mw_pos0, (long long)W_mw, short_tails);
            for (int i = 0; i < short_visits; ++i)
                std::fprintf(stderr, "ROWFRONT %d %016llx %016llx\n", i,
                             (unsigned long long)route_id[i], (unsigned long long)route_weight[i]);
        } else row_mix.finish(mw_pos0, W_mw);""")


def units():
    return ((pp_link.QSA, shift.render), (shift.PREFILL, prefill),
            (wide_render.GEN, entry), *base.units()[3:])


def validate():
    unit.validate(FILES)
    pp_link.inputs()
    base.bases()


def identity(work, revision, products, *, render_all):
    check(work != pp_link.CAPACITY, "distinct PP worker")
    base.bases()
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    items = units()
    check(len(items) == 6 and len(products) == 13 and set(products) ==
          {"strata"} | {p.name for p, _ in items} | {p.with_suffix(".o").name for p, _ in items},
          "front products")
    unit.identity(work, revision, products, FILES)
    if render_all:
        validate()
        for p, emit in items:
            check((work / p.name).read_text() == emit(), p.name)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        entry()
        prefill()
        suffix.label_reader_check()
        pp_link.relink(shift.render, "strata-row-front-", prefill_view=prefill,
                       entry_render=entry, decode_units=units()[3:])
        validate()
