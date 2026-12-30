"""Fit a single shallow PP window when a complete periodic prefix fits too."""

from pathlib import Path
from mid_render import GEN, PREFILL, MID, render as baseline, sub

# No active trial until exactly one physical layout can hold the entire
# segment. Smaller shared workspaces keep the existing narrow schedule.
PLAN = """                    const bool candidate = can_capture(begin,tokens) &&
                        ::row_engine::prefill_mid::mode()==2 && o.prefill_chunk==2048 &&
                        p.lm_end<0 && p.lent.empty();
                    const bool wide = candidate &&
                        lm_plan_for(p,tokens,lm_tc,lm_w,lm_first,lm_bytes) &&
                        lm_w==tokens && lm_tc==2048;
                    const int64_t pp_cap = wide ? tokens : (row_engine::active() ?
                        row_prefill_limit(begin, tokens, pp_next_check, o.prompt_cache_every) : INT64_MAX);
                    if (wide || lm_plan_for(p, std::min(tokens, pp_cap), lm_tc, lm_w, lm_first, lm_bytes)) {
                        wide_ready=wide;
                        if (candidate)
                            std::fprintf(stderr,"ROWWIDE %lld %d %lld %lld\\n",(long long)tokens,
                                        int(wide),(long long)lm_w,(long long)lm_tc);"""

# At this point all layers have computed the entire segment and no
# recurring state has become visible to a user callback. Cover the
# boundary after the last layer as well as the polls during the loop.
DRAIN = """        if (::row_engine::prefill_mid::active && should_stop) {
            if (std::getenv("STRATA_ROW_PP_DRAIN_INTERRUPT")) {
                std::fputs("MIDPOINT 41\\n",stdout);
                std::fflush(stdout);
                const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
                while(!should_stop()) {
                    if(std::chrono::steady_clock::now()>=deadline)
                        throw std::runtime_error("PP STOP acknowledgement timeout");
                    std::this_thread::yield();
                }
            }
            if (should_stop()) {
                std::fputs("ROWMIDCANCEL 41\\n",stderr);
                err="cancelled";
                return false;
            }
        }
"""


def render(*, prompt_view=None):
    inputs = baseline(prompt_view=prompt_view)
    gen, prompt = inputs[GEN], inputs[PREFILL]
    start = gen.index("                    const bool wide = can_capture(begin,tokens)")
    end = gen.index("\n                        if (const auto* limit=", start)
    gen = sub(gen, gen[start:end], PLAN)
    mark = "            auto can_capture ="
    gen = sub(gen, mark, "            bool wide_ready=false;\n" + mark)
    mark = "            auto lend = [&](int64_t begin, int64_t tokens, std::string& e, bool& use_windows) -> bool {"
    gen = sub(gen, mark, mark + "\n                wide_ready=false;")
    gen = sub(
        gen,
        "qwen4_lm && can_capture(a0,b0-a0),qwen4_lm?",
        """qwen4_lm && can_capture(a0,b0-a0) &&
                            (wide_ready || (::row_engine::prefill_mid::mode()==1 &&
                            sp.lm_window()==16384 && sp.lm_subchunk()==2048)),qwen4_lm?""",
    )
    mark = "        qsa_trial.finish(W_mw);\n        if (ple_next.valid()) ple_next.wait();"
    prompt = sub(prompt, mark, mark + "\n" + DRAIN)
    var = "                    ::row_engine::prefill_mid::Capture midpoint("
    gen = sub(
        gen,
        var,
        """                    if (wide_ready && (!qwen4_lm || !can_capture(a0,b0-a0) ||
                           sp.lm_window()!=b0-a0 || sp.lm_subchunk()!=2048))
                        throw std::logic_error("PP checkpoint plan drift");
                    if (qwen4_lm && row_engine::active() && !wide_ready &&
                        sp.lm_window()>row_prefill_limit(a0,b0-a0,pp_next_check,o.prompt_cache_every))
                        throw std::logic_error("PP window reused beyond cap");
"""
        + var,
    )
    gen = sub(
        gen,
        "                    midpoint.end(ok);",
        "                    midpoint.end(ok);\n                    wide_ready=false;",
    )
    if prompt_view is not None:
        # The fitted-window comparison keeps the original checkpoint
        # copies. No observer, pinned host alternative or extra thread.
        return {GEN: gen, PREFILL: "#include <chrono>\n#include <thread>\n" + prompt}
    gen, prompt = transfer(gen, prompt)
    return {GEN: gen, PREFILL: timing("#include <chrono>\n#include <thread>\n" + prompt)}


CLOCK = Path(__file__).resolve().parent / "prefill_queue.hpp"


def timing(text):
    call = "bool Prefill::run_qwen4_layer_major("
    head, body = text.split(call)
    anchor = "        using RowClock = row_prefill_trial::PromptClock;"
    body = sub(
        body,
        anchor,
        anchor
        + """
        std::unique_ptr<::row_pp::timeline::Window> pp_queue;
        ::row_pp::timeline::RoutePause pause_route(row_trial && !probe && !copy_events &&
            !kv_prefetch && m.cs==cs && L==40 && T_c==2048 && W_mw>=16380 &&
            m.cs->is_in_order() && m.cs->get_backend()==sycl::backend::ext_oneapi_level_zero);
        const char* clock_mode=std::getenv("STRATA_ROW_WINDOW_CLOCK");
        if (clock_mode) {
            if (std::string(clock_mode)!="1" || !row_trial || probe || copy_events ||
                kv_prefetch || cs!=m.cs || L!=40 || T_c!=2048 || (n!=32764 && n!=32765) ||
                (W_mw<16380 || W_mw>32765) || std::getenv("STRATA_ROW_SPANS") ||
                dpct::strata_common_async_failed.load())
                throw std::runtime_error("PP window clock setup");
            pp_queue=std::make_unique<::row_pp::timeline::Window>(*m.cs);
        }""",
    )

    def insert(marker, before, after=""):
        nonlocal body
        body = sub(body, marker, before + "\n" + marker + ("\n" + after if after else ""))

    def host(tag):
        return f"if (pp_queue) pp_queue->thread.end(::row_pp::timeline::{tag});"

    # All conditions are CPU submit predicates. Do not change the in-order queue.
    def tag(name, enabled=None):
        when = f" && {enabled}" if enabled else ""
        return f"if (pp_queue{when}) pp_queue->mark(::row_pp::timeline::{name});"

    gd = "(c&7) == (gdn_index&7)"
    insert(
        "                    if (row_clock) row_clock->mark(RowClock::gd_conv);",
        "                    " + tag("rest", gd),
    )
    insert(
        "                    if (row_clock) row_clock->mark(RowClock::gd_rec);",
        "                    " + tag("recurrence", gd),
    )
    insert(
        "                        const strata::kernels::QsaAttnPools pools = staged ?",
        "                        " + tag("rest"),
    )
    insert(
        "                    if (row_clock) row_clock->mark(RowClock::attention);",
        "                    " + tag("attention"),
    )
    insert("            if (row_clock) row_clock->edge();", "            " + tag("rest"))
    insert("            const int64_t rows = W_mw * K;", "            " + host("outside"))
    anchor = "                !restore.queues.compute_ready()) {"
    body = sub(
        body,
        anchor,
        """                (pp_queue ? pp_queue->thread.end(::row_pp::timeline::download) : void(),
                 pause_route.before_drain(*m.cs), !restore.queues.compute_ready())) {""",
    )
    insert(
        "            // The routing wait also completed all input copies on cs.",
        "            " + host("host_wait"),
    )
    insert(
        "                row_prefill_trial::begin(*row_trial, int(l), m.lm.x_ffn_h);",
        "                " + tag("routes") + "\n                " + host("grouping"),
        "                " + host("begin_layer") + "\n                " + tag("upload_wait"),
    )
    insert(
        "            if (row_clock) row_clock->mark(RowClock::experts);",
        "            " + tag("experts") + "\n            " + host("dispatch"),
    )
    insert("        if (!restore.queues.sweep_ready()) {", "        " + host("outside"))
    anchor = "        if (row_clock) row_clock->finish();"
    body = sub(
        body,
        anchor,
        anchor
        + "\n        if(pp_queue) pp_queue->finish(mw_pos0,W_mw);\n        pause_route.report(mw_pos0);",
    )
    return f'#include "{CLOCK}"\n' + head + call + body


MOVE = Path(__file__).resolve().parent / "prefill_transfer.hpp"


def transfer(gen, prompt):
    # Supply the very same Capture definition to both rebuilt TUs. No
    # observer headers are visible in the 17 unchanged dual inputs.
    include = f'#include "{MID}"'
    header = sub(MID.read_text(), "#pragma once", f'#include "{MOVE}"')
    marker = "    std::optional<sycl::event> pending;"
    header = sub(header, marker, "    Transport transport;\n" + marker)
    header = sub(
        header,
        "        expected = &ss;",
        """        transport.expect(size.gdn+size.ple+10*(size.tail+size.dead+size.block_pos));
        expected = &ss;""",
    )
    header = sub(
        header,
        "pending.emplace(q.memcpy(dst, src, bytes));",
        "pending.emplace(transport.enqueue(q,dst,src,bytes));",
    )
    header = sub(
        header,
        "        pending->wait_and_throw();\n        pending.reset();",
        "        transport.materialize(*pending);\n        pending.reset();",
    )
    return sub(gen, include, header), sub(prompt, include, header)
