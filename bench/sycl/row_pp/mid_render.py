"""Capture every layer exactly at a periodic checkpoint inside a cold PP window."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_link as pp
from pp_link import CAPACITY, BASE, public, check, sources, CORE

PREFILL = CORE.parent / "prefill/prefill.cpp"
GEN = public.build.GEN
MID = HERE / "prefill_mid.hpp"


def sub(s, old, new):
    check(s.count(old) == 1, ("PP midpoint input", old))
    return s.replace(old, new)


def render(*, prompt_view=None):
    pp.inputs()
    include = f'#include "{MID}"'
    gen = public.build.render()
    check((CAPACITY / GEN.name).read_text() == gen, "capacity generator")
    gen = sub(
        gen,
        '#include "strata/spec/qwen4_decode_budget.hpp"',
        '#include "strata/spec/qwen4_decode_budget.hpp"\n' + include,
    )
    gen = sub(
        gen,
        "            auto lend = [&](int64_t begin, int64_t tokens,",
        """            auto can_capture = [&](int64_t start,int64_t count) {
                return ::row_engine::prefill_mid::eligible(row_full_context && !use_mtp &&
                       req_ckpt && o.prompt_cache>=2 && checks.empty() && !piped &&
                       req_imgs.empty(),start,count,pp_next_check,o.prompt_cache_every);
            };
            auto lend = [&](int64_t begin, int64_t tokens,""",
    )
    plan = public.build.PP_PLAN
    replacement = """                    const bool wide = can_capture(begin,tokens) &&
                        ::row_engine::prefill_mid::mode()==2;
                    const int64_t pp_cap = wide ? tokens : (row_engine::active() ?
                        row_prefill_limit(begin, tokens, pp_next_check, o.prompt_cache_every) : INT64_MAX);
                    if (lm_plan_for(p, std::min(tokens, pp_cap), lm_tc, lm_w, lm_first, lm_bytes)) {
                        if (wide && (lm_w!=tokens || lm_tc!=2048)) {
                            e="ineligible PP midpoint geometry";
                            return false;
                        }"""
    gen = sub(gen, plan, replacement)
    marker = "                    const bool ok = qwen4_lm\n"
    gen = sub(
        gen,
        marker,
        """                    ::row_engine::prefill_mid::Capture midpoint(
                        qwen4_lm && can_capture(a0,b0-a0),qwen4_lm?sp.lm_window():0,b0-a0,
                        qwen4_lm?sp.lm_subchunk():0,ss,g);
"""
        + marker,
    )
    marker = '                    if (used_window) q4_plan.route = "expert";'
    gen = sub(
        gen,
        marker,
        """                    midpoint.end(ok);
"""
        + marker,
    )
    # Keep layer_major_mid() unchanged for MTP, tail saves and other callbacks.
    gen = sub(
        gen,
        "            const bool periodic_checkpoint = o.prompt_cache_every > 0 && done >= pp_next_check && !sp.layer_major_mid();",
        """            auto* captured=done==::row_engine::prefill_mid::split ? ::row_engine::prefill_mid::active : nullptr;
            const bool periodic_checkpoint = o.prompt_cache_every > 0 && done >= pp_next_check &&
                (!sp.layer_major_mid() || captured);
            if(captured && (!periodic_checkpoint || multi_gpu || use_mtp))
                throw std::logic_error("invalid PP midpoint callback");""",
    )
    gen = sub(
        gen,
        """                    saved = checkpoint_at(done, nullptr, tail_checkpoint && !periodic_checkpoint);""",
        """                    auto* part=captured ? captured->consume(sp.layer_major_mid()) : nullptr;
                    saved = checkpoint_at(done, part, tail_checkpoint && !periodic_checkpoint);
                    if(captured && saved) captured->audit(checks);""",
    )

    prompt = sources()[PREFILL]
    check((BASE / PREFILL.name).read_text() == prompt, "original PP generator")
    if prompt_view is not None:
        prompt = prompt_view()
    # The embedded QSA header includes sycl_queue as well.
    marker = '#include "strata/sycl_queue.hpp"\n#include "strata/kprof.hpp"'
    prompt = sub(prompt, marker, marker.replace("\n", "\n" + include + "\n"))
    call = "bool Prefill::run_qwen4_layer_major("
    head, body = prompt.split(call)
    marker = "        for (int64_t l = 0; l <= L; ++l) {"
    body = sub(
        body,
        marker,
        marker
        + """
            if (auto* mid=::row_engine::prefill_mid::active; mid && should_stop) {
                mid->cancel_probe(l);
                if (should_stop()) {
                    std::fprintf(stderr,"ROWMIDCANCEL %lld\\n", (long long)l);
                    err = "cancelled";
                    return false;
                }
            }
""",
    )
    marker = """            }
            if (row_clock) row_clock->edge();"""
    body = sub(
        body,
        marker,
        """                if (auto* save=::row_engine::prefill_mid::active;
                    save && p0+T==::row_engine::prefill_mid::split)
                    save->at_split(*m.cs,ss,int(l),core::is_qsa_layer(g,l),int(gdn_index),
                                   int(qsa_index),gdn_floats,ple_on);
"""
        + marker,
    )
    return {GEN: gen, PREFILL: head + call + body}
