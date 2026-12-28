"""Characterize the packed PP weight copy, A8 bank and sorted expert groups."""

import fcntl
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import suffix_build as entry
import dual_unit as unit
import pp_link
from dual_unit import LOCK, ROOT, check
from engine import PREFILL

HEADER = HERE / "short_slab.inc"
EDGE = HERE / "short_edge.inc"
FILES = tuple(dict.fromkeys(pp_link.FILES + entry.FILES)) + tuple(
    str(p.resolve().relative_to(ROOT))
    for p in (Path(__file__), HEADER, EDGE, HERE / "bridge.inc", HERE / "spans.hpp")
)


def once(text, key, change):
    check(text.count(key) == 1, f"short probe anchor {key!r}")
    return text.replace(key, change)


def generator():
    src = entry.render()
    check(
        sha256(src.encode()).hexdigest()
        == "fa3035cab8d3eab64fa530c7a20ce87c9d4d2a27080373afe43c3471ec596501",
        "13c8a67447 segment gate",
    )
    return src


def render():
    src = (unit.BASE / "sweep.cpp").read_text()
    check(
        sha256(src.encode()).hexdigest()
        == "1333c50c16891935c8e4562ce90c654d5f9737143c724eb8a63cf387e9ed1d82",
        "validated sweep",
    )
    src = once(src, "struct Sweep {", '#include "late_prefill.hpp"\nstruct Sweep {\n    SlabProbe probe;')
    src = once(
        src,
        "        if(mode==3 || planes==8)",
        "        probe.init(*this);\n        if(mode==3 || planes==8)",
    )
    at = "    if(s.check_copy && !s.cache.empty())"
    src = once(src, at, "    s.probe.check_weights(s,0);\n" + at)
    at = "x+size_t(r)*2048,s.device_signs,s.bank+r);"
    src = once(src, at, at + "\n    s.probe.tokens(s);")
    src = once(
        src,
        'throw std::runtime_error("row input");',
        """{
            std::fprintf(stderr,"ROWSLABINVALID %d %d %d %a\\n",s.layer,first+i,tok[i],double(weight[i]));
            throw std::runtime_error("row input");
        }""",
    )
    at = "    pp::accumulate<4>(q,rows,s.links,dw,y,acc);"
    src = once(
        src,
        at,
        "    s.probe.product(s,first,rows,count,dt,dw,y);\n"
        + at
        + "\n    if(s.offset==s.hits)s.probe.check_weights(s,1);",
    )
    at = "    s.q.memcpy(&bad,s.bad,4).wait_and_throw();"
    return once(src, at, at + "\n    if(s.layer==39 && s.offset==s.hits)s.probe.report(s);")


def caller():
    src = (unit.BASE / PREFILL.name).read_text()
    check(
        sha256(src.encode()).hexdigest()
        == "23387609f0a694151fc602861fb4c53c10decafeba12410015063ec126be4a1f",
        "pinned prefill caller",
    )
    at = '#include "qwen4_qsa_trial.hpp"'
    src = once(src, at, at + "\n" + EDGE.read_text())
    start = "    qwen4::QsaTrial qsa_trial(*m.cs, s, m.cap, m.max_blocks, m.sel_batch, T_c, bool(probe));"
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
        (
            'if (l<4) { trace_rows("qkv",m.qkv,C*4);',
            (
                ("qkv", "m.qkv", "T*C"),
                ("z", "m.z", "T*ZV"),
                ("ab", "m.ab", "2*T*HV"),
                ("gate", "m.gate", "T*HV"),
                ("beta", "m.beta", "T*HV"),
            ),
        ),
        ('if (l<4) { trace_rows("conv",m.hbuf,C*4);', (("conv", "m.hbuf", "T*C"),)),
        ('if (l<4) { trace_rows("yh",m.y_h,ZV*2,', (("state", "state", "gdn_floats"),)),
        ("qsa_trial.attend(m.q, pools,", (("query", "m.q", "T*kQW"),)),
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

    at = "m.steps_dev, m.cap, s, m.attn, T);\n                            route = Route::batch;"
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


def validate():
    unit.validate(FILES)
    pp_link.inputs()
    check((unit.BASE / pp_link.QSA.name).read_text() == unit.sources()[pp_link.QSA], "pinned attention")


def identity(work, revision, products):
    validate()
    check(work != pp_link.CAPACITY, "independent observer")
    unit.identity(work, revision, products, FILES)
    check(
        (work / "sweep.cpp").read_text() == render()
        and (work / "late_prefill.hpp").read_text() == HEADER.read_text()
        and (work / PREFILL.name).read_text() == caller()
        and (work / entry.GEN.name).read_text() == generator(),
        "marked PP pair",
    )


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        entry.label_reader_check()
        caller()
        generator()
        pp_link.relink(
            render, "strata-row-seek-", sweep_header=HEADER.read_text, prefill_view=caller, entry_render=generator
        )
        validate()
