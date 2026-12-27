"""Observe selected PP rows at the GQA sparse-selection boundary."""

from pathlib import Path
import suffix_build as short
from pp_link import BASE, public, check, sources, CORE

PREFILL = CORE.parent / "prefill/prefill.cpp"
GEN = public.build.GEN
MID = Path(__file__).resolve().parent / "seam_capture.hpp"


def render(base):
    unmodified = sources()[PREFILL]
    check((BASE / PREFILL.name).read_text() == unmodified, "PP baseline")
    front, body = unmodified.split("bool Prefill::run_qwen4_layer_major(")

    def insert(marker, new):
        nonlocal body
        check(body.count(marker) == 1, ("PP capture anchor", marker))
        body = body.replace(marker, new + "\n" + marker)

    insert(
        "        for (int64_t l = 0; l <= L; ++l) {",
        """        ::row_pp::seam::Capture boundary(*m.cs,W_mw,T_c,mw_pos0,L,
                    row_trial && !r_bf16 && nc==2 && !probe && !ledger);""",
    )
    insert(
        "                if (l == L) {\n                    if (r_bf16)",
        "                boundary.add(l,c,0,T,m.R,D*4);",
    )
    insert(
        '                        if (l<4) { trace_rows("mixed",',
        "                    boundary.add(l,c,1+half,T,m.mixed_h,N*2);",
    )
    insert(
        "                            if (qsa_trial.weighted()) {",
        "                            boundary.scores(l,c,q0,nb,p0,m.sel_scores,m.max_blocks);",
    )
    insert(
        "                            qsa_trial.attend(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.attn, T);",
        """                            boundary.selected(l,c,T,p0,m.cap,m.sel_ids,steps_c,
                                               strata::kernels::kStepCount,strata::kernels::kStepWidth);""",
    )
    insert(
        "                        if (!gated_tla) gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs, ld_a);",
        "                        boundary.add(l,c,3,T,m.attn,kQW*4);",
    )
    insert(
        '                        if (l<4) { trace_rows("router",',
        "                        boundary.add(l,c,4,T,m.logits,NE*4);",
    )
    insert(
        "            if (ledger) ledger->after(int(l), m.lm.moe_acc);",
        """            if (nc==2) for(int ci=0;ci<2;++ci)
                boundary.add(l,ci,5,T_c,m.lm.moe_acc+ci*T_c*N,N*4);""",
    )
    insert("        if (ledger) ledger->report();", "        boundary.finish();")
    return {
        GEN: short.annotate(base),
        PREFILL: f'#include "{MID}"\n' + front + "bool Prefill::run_qwen4_layer_major(" + body,
    }
