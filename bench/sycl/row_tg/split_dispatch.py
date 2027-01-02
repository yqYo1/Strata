"""Specialize the existing two-phase CPU path in a private host translation unit."""


def render(source):
    def once(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(old)
        source = source.replace(old, new)

    once('#include "engine_host.hpp"', '#include "engine_host.hpp"\n#include "split_projection.hpp"')
    # The host alone reads the selector before it publishes a pool job.
    # Pool threads run the corresponding specialization. They do not read TLS.
    once("template<int N,bool Down>\nstatic void columns", """static thread_local unsigned tg_split=0;
void set_tg_split(unsigned mode) {
    if (mode>7) throw std::invalid_argument("TG split mode");
    tg_split=mode;
}

template<int N,bool Down,unsigned Variant>
static void columns""")
    once("template<bool Down>\nstatic void column_worker",
         "template<bool Down,unsigned Variant>\nstatic void column_worker")
    for n in (1, 2):
        once(f"columns<{n},Down>(", f"columns<{n},Down,Variant>(")
    for name in ("gate", "up"):
        call = f"decode::project_rows<N>({name},w,w.{name},w.a,w.step);"
        once(call, f"if constexpr(Variant) decode::split_trial::gate<N>({name},w,w.{name},w.a,w.step);\n"
                   f"        else {call}")
    call = "decode::project_rows<N>(down,w,result,w.a,w.step);"
    once(call, """if constexpr(Variant) decode::split_trial::down<N,Variant>(down,w,result,w.a,w.step);
        else """ + call)
    once("""    pool.run_range(6,column_worker<false>,&group);
    if(!batch.failed.load()) pool.run_range(6,column_worker<true>,&group);""",
         """    using Run = void(*)(void*,int) noexcept;
    constexpr Run first[]={column_worker<false,0>,column_worker<false,1>};
    constexpr Run last[]={column_worker<true,0>,column_worker<true,1>,
                           column_worker<true,2>,column_worker<true,3>};
    const unsigned mode=tg_split;
    pool.run_range(6,first[mode&1],&group);
    if(!batch.failed.load()) pool.run_range(6,last[mode>>1],&group);""")
    return source
