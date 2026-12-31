"""Serial DFlash2 rank and victim experiments on the same fitted PP implementation."""

import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fitted_build as fit
import mirror_build
from fitted_build import LOCK, ROOT, check, pp_link, shift, unit, wide_render
from pp_link import digest

LEASE = HERE / "victim_lease.hpp"
VIEW = HERE / "mirror_view.hpp"
RANK = HERE.parent / "row_tg/draft_rank.hpp"
ARENA = mirror_build.ARENA
DRAFT = pp_link.QSA.with_name("dflash2.dp.cpp")
FILES = tuple(dict.fromkeys(fit.FILES + mirror_build.FILES + tuple(
    str(p.resolve().relative_to(ROOT)) for p in (Path(__file__), LEASE, VIEW, RANK)
)))


def edit(src, mark, value):
    check(src.count(mark) == 1, ("decode trial anchor", mark[:50], src.count(mark)))
    return src.replace(mark, value)


def dispatch():
    return edit(mirror_build.dispatch(), '#include "mirror_view.hpp"', f'#include "{VIEW}"')


def top():
    check(digest(DRAFT) == "9f59e598db612bddfddd304e642232cffe2547a133641e15802ef64b65ac022d",
          "G25 DFlash2")
    src = DRAFT.read_text()
    inc = "#include <sycl/sycl.hpp>"
    src = edit(src, inc, inc + f'\n#include "{RANK}"')
    start = src.index("void df2_topk(")
    end = src.index("// ---- the selector's walk:", start)
    before, one, two = src[start:end].split("    q->submit(")
    cfg = """
    static const int mode = [] {
        const char* p = std::getenv("STRATA_ROW_TG_RANK");
        if (!p || !p[0] || p[1] || p[0]<'0' || p[0]>'3')
            throw std::logic_error("serial draft rank mode");
        return int(*p - '0');
    }();
    if (rows < 1 || rows > 7 || n != 248320 || idx_map)
        throw std::logic_error("serial draft rank extent");
    std::fprintf(stderr, "ROWDF2TOP %d %d %d\\n", mode, n, rows);
"""
    def stage(final, text):
        return ("    if (mode & " + ("2" if final else "1") + ")\n"
                "        row_tg::top16::stage<" + str(final).lower() + ">("
                "*q, logits, n, rows, idx_map, cval, cidx, val, tok);\n"
                "    else q->submit(" + text)
    return src[:start] + before + cfg + stage(False, one) + stage(True, two) + src[end:]


def entry():
    src = f'#include "{LEASE}"\n' + fit.sources()[0]
    marker = "        auto apply_pending = [&](bool wait, DecodeExchange* obs = nullptr) {"
    src = edit(src, marker, """        row_tg::VictimLease tg_victims(*adapt_stream, row_check_slots);
""" + marker)
    marker = "            if (!resident_stage_swaps(src, host_res, g.n_expert, swaps, home_of)) return false;"
    src = edit(src, marker, marker + """
            if (tg_victims.active()) {
                try {
                    tg_victims.save(swaps, xcache, arena_src, strata::kernels::cpu::expert_layout(),
                                    host_res.data(), grouped);
                } catch (const std::exception &e) {
                    std::fprintf(stderr, "TG victim copy failed %s\\n", e.what());
                    return false;
                }
            }""")
    marker = "            const Clock::time_point d0 = Clock::now();"
    src = edit(src, marker, marker + """
            if (!row_full_context || srcp != &arena_src || !row_policy.automatic ||
                piped || o.adapt_async || o.spec_split || kvg.on || drive.d.pcie_num || !d_res ||
                !pending.empty() || xcache.slots()!=2018 || host_res.size()!=10240 ||
                !use_df2 || o.max_context!=1048576 || sycl_mirror_adapt() ||
                std::getenv("STRATA_VERIFY_STEPPED") || std::getenv("STRATA_VERIFY_EAGER") ||
                std::getenv("STRATA_SYCL_NO_GRAPH") || std::getenv("STRATA_ROW_TG_TAIL"))
                throw std::logic_error("unsupported serial TG trial");
            bool use_lease = !cancelled;
#if defined(STRATA_Q4_CONTEXT_GATE)
            use_lease = use_lease && !fill_context;
#endif
            tg_victims.begin(ss, use_lease);""")
    marker = "                if (!ver.run(T, window.data(), p, win_pool_fn, win_pool_user, outv.data(), err) || drive.d.failed) {"
    check(src.count(marker) == 1, "serial TG")
    begin = src.index(marker)
    chunk = src[begin:src.index("                if (row_logits_fd) {", begin)]
    check(chunk.count("ver.run(") == 1 and len(chunk) < 640, "serial dispatch")
    src = edit(src, chunk, """                {
                    if (!pending.empty()) throw std::logic_error("TG publication incomplete");
                    if (tg_victims.active() && !tg_victims.covers(p,T)) {
                        if (tg_victims.populated() && !ver.wait_commit(err))
                            throw std::runtime_error(err);
                        tg_victims.release(host_res.data());
                    }
                    row_tg::MirrorWindow tg_scope(tg_victims.window(host_res.data()), T);
""" + "".join("    " + line for line in chunk.splitlines(keepends=True)) + """                    tg_scope.complete();
                }
""")
    marker = "            const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();"
    return edit(src, marker, """            if (tg_victims.populated() && !ver.wait_commit(err))
                throw std::runtime_error(err);
            tg_victims.finish(host_res.data());
""" + marker)


def validate():
    unit.validate(FILES)
    pp_link.inputs()


def identity(work, revision, products):
    validate()
    check(work != pp_link.CAPACITY, "distinct TG worker")
    unit.identity(work, revision, products, FILES)
    units = [(pp_link.QSA, shift.render()), (shift.PREFILL, fit.sources()[1]),
             (wide_render.GEN, entry()), (ARENA, dispatch()), (DRAFT, top())]
    check(set(products) == {"strata"} | {p.name for p, _ in units} |
          {p.with_suffix(".o").name for p, _ in units}, "TG worker products")
    for path, text in units:
        check((work / path.name).read_text() == text, path.name)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        entry()
        dispatch()
        top()
        pp_link.relink(shift.render, "strata-row-victims-", prefill_view=lambda: fit.sources()[1],
                       entry_render=entry, decode_units=((ARENA, dispatch), (DRAFT, top)))
        validate()
