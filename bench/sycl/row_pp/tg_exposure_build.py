"""Isolate the exposure of CPU service on the fitted 1M worker."""

import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fitted_build as fit
from fitted_build import LOCK, ROOT, check, pp_link, shift, unit, wide_render

HOST = HERE.parent / "row_int/engine_host.cpp"
HEADER, DISPATCH = HERE / "tg_exposure.hpp", HERE / "tg_exposure.inc"
FILES = tuple(dict.fromkeys(fit.FILES + tuple(
    str(p.resolve().relative_to(ROOT)) for p in (Path(__file__), HEADER, DISPATCH, HOST)
)))


def edit(s, key, value):
    check(s.count(key) == 1, ("TG exposure anchor", key[:52], s.count(key)))
    return s.replace(key, value)


def host():
    src = f'#include "{HEADER}"\n' + HOST.read_text()
    marker = "bool serve(cpu::ExpertPool& pool,int layer,cpu::ExpertJobMulti* jobs,int count) {"
    src = edit(src, marker, DISPATCH.read_text() + "\n" + marker)
    marker = "    if(mode==4) {\n        if(count<=3) split_columns(pool,batch,count,audit);"
    return edit(src, marker, """    if(auto* tg=row_tg::exposure::Tape::active) {
        if(mode!=4 || audit || overlay_layout().compact(layer)) return false;
        return tg_service(pool,batch,count,entries,*tg);
    }
""" + marker)


def entry():
    src = f'#include "{HEADER}"\n' + fit.sources()[0]
    mark = "    if (o.serve) {"
    src = edit(src, mark, mark + """
        if (srcp!=&arena_src || g.n_layers!=40 || g.n_expert!=256)
            throw std::logic_error("TG exposure source");
        row_tg::exposure::Tape tg_exposure;
        tg_exposure.open();
        for (int l=0;l<40;++l) {
            const auto* a=arena_src.blob(l,0);
            const auto* b=arena_src.blob(l,255);
            tg_exposure.layer(l,a,b,strata::kernels::cpu::expert_layout().blob_bytes(l));
        }""")
    mark = "            const Clock::time_point d0 = Clock::now();"
    src = edit(src, mark, mark + """
            if (!row_full_context || srcp!=&arena_src || !row_policy.automatic || piped ||
                o.adapt_async || o.spec_split || drive.d.pcie_num || xcache.slots()!=2018 ||
                o.max_context!=1048576 || std::getenv("STRATA_VERIFY_STEPPED") ||
                std::getenv("STRATA_SYCL_NO_GRAPH") || std::getenv("STRATA_VERIFY_EAGER"))
                throw std::logic_error("unsupported TG exposure");""")
    mark = "                if (!ver.run(T, window.data(), p, win_pool_fn, win_pool_user, outv.data(), err) || drive.d.failed) {"
    check(src.count(mark) == 1, "serial TG")
    begin = src.index(mark)
    end = src.index("                if (row_logits_fd) {", begin)
    body = src[begin:end]
    check(body.count("ver.run(") == 1 and len(body) < 640, "verifier scope")
    src = edit(src, body, """                {
                    row_tg::exposure::Window dispatch(tg_exposure);
""" + "".join("    " + line for line in body.splitlines(keepends=True)) + "                }\n")
    mark = "            if (dec_timing && dec_windows > 0) {"
    check(src.index("if (!ver.wait_commit(err))", begin) < src.index(mark, begin), "join")
    return edit(src, mark, "            tg_exposure.finish();\n" + mark)


def validate():
    unit.validate(FILES)
    pp_link.inputs()


def identity(work, revision, products):
    validate()
    check(work != pp_link.CAPACITY, "separate TG worker")
    unit.identity(work, revision, products, FILES)
    for path, text in ((pp_link.QSA, shift.render()), (shift.PREFILL, fit.sources()[1]),
                       (wide_render.GEN, entry()), (HOST, host())):
        check((work / path.name).read_text() == text, path.name)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        entry()
        host()
        pp_link.relink(shift.render, "strata-row-exposure-", prefill_view=lambda: fit.sources()[1],
                       entry_render=entry, host_render=host)
        validate()
