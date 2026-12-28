"""Private diagnostic boundary marks for the two prompt windows."""

from pathlib import Path

EDGE = Path(__file__).with_name("edge.inc")


def inject(src, once):
    start = "    strata::prefill::row_bytes::Pass row_bytes_pass(*m.cs);"
    src = once(src, start, start + "\n    strata::prefill::row_edge::Pass row_edge_pass(*m.cs);")
    at = "            if (ledger) ledger->routes(int(l), m.lm.ids_host, m.lm.w_host, NEr);"
    src = once(
        src, at, "            row_edge_pass.routes(l,mw_pos0,W_mw,T_c,K,m.lm.ids_host,m.lm.w_host);\n" + at
    )
    for anchor, stages in (
        ('trace_rows("R",m.R,D*4);', (("r0:r1", "m.R", "T*D"),)),
        ('if (l<4) { trace_rows("lo",m.lo,LR*4);', (("lo0:lo1", "m.lo", "T*LR"),)),
        (
            'if (l<4) { trace_rows("gated",m.gated,D*4);',
            (("up0:up1", "m.gated", "T*D"), ("inj0:inj1", "m.inj", "T*HC")),
        ),
        (
            'if (l<4) { trace_rows("mixed",m.mixed_h,N*2);',
            (("h0:h1", "m.mixed_h", "T*N/2"), ("bf0:bf1", "m.mixed_bf", "T*N/2")),
        ),
        ('if (l<4) { trace_rows("conv",m.hbuf,C*4);', (("conv", "m.hbuf", "T*C"),)),
        ('if (l<4) { trace_rows("yh",m.y_h,ZV*2,', (("state", "state", "gdn_floats"),)),
        ("row_bytes_pass.attend(qsa_trial,", (("query", "m.q", "T*kQW"),)),
        ('if (l<4) { trace_rows("bo",m.bo,N*4);', (("bo", "m.bo", "T*N"),)),
        (
            'if (l<4) { trace_rows("router",m.logits,NE*4);',
            (
                ("router", "m.logits", "T*NE"),
                ("ids", "m.lm.ids_bank+t0*K", "T*K"),
                ("weights", "m.lm.w_bank+t0*K", "T*K"),
            ),
        ),
        ('if (l<4) { trace_rows("sg",m.sg,4);', (("shared", "acc", "T*N"),)),
    ):
        code = ""
        for stage, ptr, words in stages:
            name = '"' + stage.replace(":", '" : "') + '"'
            if ":" in stage:
                name = "half==0 ? " + name
            code += f"row_edge_pass.take({name},l,p0,T,{ptr},{words});\n                        "
        src = once(src, anchor, code + anchor)

    at = "m.stage.k_q, m.stage.v_q);\n                            route = Route::batch;"
    src = once(
        src, at, at + '\n                            row_edge_pass.take("attn",l,p0,T,m.attn,T*kQW);'
    )

    at = "            if (ledger) ledger->after(int(l), m.lm.moe_acc);"
    src = once(
        src,
        at,
        at
        + """
            for(int64_t i=0;i<W_mw;i+=T_c) {
                const int64_t count=std::min(T_c,W_mw-i);
                row_edge_pass.take("moe",l,mw_pos0+i,count,m.lm.moe_acc+i*N,count*N);
            }""",
    )
    at = '    stats_.ms_total += ms_since(t_start);\n    strata::kprof::window_end("prompt");\n    if (std::getenv("STRATA_STATE_HASH_GDN")'
    return once(src, at, "    row_edge_pass.report();\n" + at)
