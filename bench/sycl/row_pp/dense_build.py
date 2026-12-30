"""Re-use layer-local Unbound projection weights on the PP queue."""

import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fitted_build as fitted
from bytes_build import once
from fitted_build import LOCK, ROOT, check, pp_link, shift, unit, wide_render

DENSE = HERE / "prefill_dense.inc"
FILES = fitted.FILES + tuple(str(Path(p).resolve().relative_to(ROOT)) for p in (Path(__file__), DENSE))


def sources():
    generator, src = fitted.sources()
    # Check the loan before binding it. The PP scratch address remains
    # unchanged for unselected projections and the PLE key.
    bind = """    if (ok) m.gemm.rebind(gs, GEMM_SCRATCH, ws, GEMM_WS);
    if (!ok || !carve_lm((size_t) T_c, (size_t) W, &o)) {"""
    src = once(src, bind, """    m.lm.active = false;
    m.row_loan = nullptr;
    static_assert(GEMM_SCRATCH * sizeof(uint16_t) == (64u << 20));
    static_assert(GEMM_WS == (32u << 20));
    if (ok && (gs != borrow || (uint8_t*)ws != (uint8_t*)borrow + (64u << 20) + 256 ||
               borrow_bytes < (96u << 20) + 512))
        throw std::runtime_error("PP projection arena");
""" + bind)
    include = '#include "strata/prefill/gemm.hpp"'
    src = once(src, include, include + '\n#include "strata/kernels/dequant_bf16.hpp"')
    anchor = "bool bf16_proj(Gemm& gm,"
    src = once(src, anchor, DENSE.read_text() + "\n" + anchor)
    # No pointer arithmetic on an absent allocation. The pre-existing PP
    # borrow check proves room for both aligned ranges including the gaps.
    layer = "        for (int64_t l = 0; l <= L; ++l) {"
    start = src.index("auto row_trial = row_prefill_trial::open(")
    prefix, body = src[:start], src[start:]
    body = once(body, layer, """        const char *cache_code = std::getenv("STRATA_ROW_PP_DENSE");
        const char *stage = std::getenv("STRATA_SYCL_GEMM_STAGE");
        static_assert(kEmbd == 2048 && kFF == 512 && kFF2 == 1024);
        if (!cache_code || !*cache_code || cache_code[1] || *cache_code<'0' || *cache_code>'7' ||
            !m.lm.active || !m.borrowed || copy_events || kv_prefetch || projections ||
            cs != m.cs || !cs->is_in_order() || T_c != 2048 || W_cap > 32768 ||
            std::getenv("STRATA_ROW_PP_BANKS") || m.f16_io || g.n_qsa_layers() != 10 ||
            !row_trial || !m.row_loan || L != 40 || !m.dq_gu[0] || !m.dq_d[0] || nc < 1 || nc > 16 ||
            pf_pad() || (stage && *stage == '1') || strata::kprof::enabled() ||
            strata::intel_gpu_gen(cs->get_device()) != strata::IntelGpuGen::Battlemage)
            throw std::runtime_error("PP projection mode or layout");
        auto upper = static_cast<uint16_t*>(m.row_loan) + (16u << 20);
        auto aux = static_cast<uint16_t*>(m.row_loan) + (32u << 20) + 128;
        uint64_t proj_counts[4]{};
        const unsigned proj_mode = nc > 1 ? unsigned(*cache_code - '0') : 0u;
""" + layer + """
            PrefillLayerWeights scoped(upper, aux, m.dq_gu[0], m.dq_d[0], cs, proj_mode, nc);""")
    key = "                                m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);"
    body = once(body, key, """                                if (HD != 8192 || N != 2048 || !pw.key_native_data)
                                    throw std::runtime_error("PP PLE key shape");
""" + key)
    for name, role in (("attn_qkv", "GdnQkv"), ("attn_gate", "GdnGate"), ("ssm_out", "GdnOut"),
                       ("attn_k", "Key"), ("attn_v", "Value"), ("attn_q", "Query"),
                       ("attn_output", "AttentionOut"), ("ffn_gate_shexp", "SharedGate"),
                       ("ffn_up_shexp", "SharedUp"), ("ffn_down_shexp", "SharedDown")):
        line, = [s for s in body.splitlines() if 'native_proj(m.gemm,' in s and f'v.name("{name}.weight")' in s]
        body = once(body, line, line.replace('native_proj(m.gemm,',
                    f'scoped.project(PrefillLayerWeights::{role}, c, m.gemm,'))
    check("native_proj(m.gemm," not in body and body.count("m.gemm.native(") == 1, "all PP projections")
    end = "            if (!lm_experts(l)) return false;"
    body = once(body, end, """            scoped.finish(core::is_qsa_layer(g, l), proj_counts);
""" + end)
    report = "        if (row_trial) row_prefill_trial::finish(*row_trial);"
    body = once(body, report, report + r"""
        std::fprintf(stderr,"ROWPPDENSE %u %lld %lld %llu %llu %llu %llu\n",
            proj_mode, (long long)W_mw, (long long)nc,
            (unsigned long long)proj_counts[0], (unsigned long long)proj_counts[1],
            (unsigned long long)proj_counts[2], (unsigned long long)proj_counts[3]);""")
    return generator, prefix + body


def validate():
    unit.validate(FILES)
    pp_link.inputs()


def identity(work, revision, products):
    validate()
    check(work != pp_link.CAPACITY, "separate PP projection worker")
    unit.identity(work, revision, products, FILES)
    generator, prompt = sources()
    for path, text in ((pp_link.QSA, shift.render()), (shift.PREFILL, prompt), (wide_render.GEN, generator)):
        check((work / path.name).read_text() == text, path.name)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        # Exercise all source anchors before creating the build directory.
        sources()
        pp_link.relink(shift.render, "strata-row-dense-", prefill_view=lambda: sources()[1],
                       entry_render=lambda: sources()[0])
        validate()
