"""Build a private G25 verifier with row-v1 weights in both phases."""
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import inputs as panel_inputs, BUILD, HERE, LOCK, PREFILL, SOURCE, check, command, digest, env, sweep_source

CORE=SOURCE/"engine/sycl/src/core"
CPU=SOURCE/"engine/src/kernels/cpu"


def inputs():
    from prefill_overlap import inputs as copy_inputs
    copy_inputs()
    panel_inputs()


def patch(path,header,changes):
    text=path.read_text()
    if header=="window_policy.hpp":
        text='#include "'+str(HERE/"engine_host.hpp")+'"\n'+text
    for old,new in changes:
        check(text.count(old)==(2 if old.startswith('const std::string path = pack_dir') else 1),old)
        text=text.replace(old,new)
    return '#include "'+str(HERE/header)+'"\n'+text


def process_cpu(text):
    # The published prompt clock includes the final refill. Keep the original
    # clocks intact and bracket both sides of the transition into generation.
    for anchor,before,after in (
        ("const Clock::time_point r0 = Clock::now();","row_trial::ProcessCpu cpu_usage; cpu_usage.mark();",""),
        ("if (!refill(err)) {","cpu_usage.mark();",""),
        ("const double prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();",
         "","cpu_usage.mark();"),
        ("const Clock::time_point d0 = Clock::now();","cpu_usage.mark();",""),
        ("const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();",
         "","cpu_usage.mark(); cpu_usage.report();"),
    ):
        indent="            "
        line=indent+anchor+"\n"
        check(text.count(line)==1,anchor)
        text=text.replace(line,"".join(indent+s+"\n" for s in (before,anchor,after) if s))
    return '#include "'+str(HERE/"process_cpu.hpp")+'"\n'+text


def timed_prefill(text):
    import re
    anchor="        if (probe) probe->begin();"
    check(text.count(anchor)==1,"clock entry")
    text=text.replace(anchor,anchor+"""
        using RowClock = row_prefill_trial::PromptClock;
        std::unique_ptr<RowClock> row_clock;
        if (std::getenv("STRATA_ROW_SPANS")) {
            if (!row_trial || probe || copy_events || kv_prefetch || cs!=m.cs ||
                dpct::strata_common_async_failed.load() || n!=32768 || W_mw!=n || L!=40 || T_c!=2048)
                throw std::runtime_error("row clock setup");
            row_clock=std::make_unique<RowClock>(*cs);
        }""")
    before,text=text.split(anchor)
    out=[]
    for line in text.splitlines():
        stripped=line.strip()
        match=re.search(r'probe->mark\(int\(l\), Probe::(\w+)',stripped)
        stage=None
        if match:
            stage=match[1]
            # The GDN and selection stamps are inside native observer
            # blocks. Time those operations outside the observer instead.
            if not stripped.startswith("if (probe)"):
                stage=None
        if stripped.startswith('core::progress_at("reading the prompt (qwen4 layer-major): layer"'):
            out.append("                if (row_clock) row_clock->sample(l,c);")
        if stripped=="if (probe) probe->mark(int(l), Probe::other, true);":
            out.append("            if (row_clock) row_clock->edge();")
        if stripped.startswith("if (probe) probe->report("):
            out.append("        if (row_clock) row_clock->finish();")
        if stripped.startswith("if (!bf16_proj(m.gemm, wd, m.xn16, m.lo,"):
            out.append("                    if (row_clock) row_clock->mark(RowClock::norm);")
        if stripped.startswith("if (!bf16_proj(m.gemm, wu, m.lo16, m.gated,"):
            out.append("                    if (row_clock) row_clock->mark(RowClock::down);")
            stage="up"
        if stripped.startswith("if (!bf16_proj(m.gemm, wi, m.xn16, m.inj,"):
            stage="inject"
        if stripped.startswith("qwen4::prefill_gdn(prefill_gdn_mode,"):
            stage="gd_rec"
        if stripped=="if (qsa_trial.weighted()) {":
            out.append("                            if (row_clock) row_clock->mark(RowClock::score);")
        out.append(line)
        if stage:
            out.append(line[:len(line)-len(line.lstrip())]+"if (row_clock) row_clock->mark(RowClock::"+stage+");")
    text="\n".join(out)+"\n"
    end="                                probe->selected(int(l), nb);\n                            }"
    check(text.count(end)==1,"select mark")
    text=text.replace(end,end+"\n                            if (row_clock) row_clock->mark(RowClock::select);")
    check(text.count("row_clock->sample(")==text.count("row_clock->edge()")==1 and
          text.count("row_clock->mark(")==23 and text.count("row_clock->finish()")==1,"clock locations")
    return '#include "'+str(HERE/"prompt_clock.hpp")+'"\n'+before+anchor+text


def cached_prefill():
    text=sweep_source()
    for anchor,replacement in (
        ("T_c != 2048 || ledger", "(T_c != 2048 && T_c != 4096) || ledger"),
        ("    row_prefill_trial::Resident row_resident;",
         "    row_prefill_trial::Resident row_resident;\n    void* row_loan=nullptr;"),
        ("    m.lm.T_c = T_c;", "    m.row_loan=borrow;\n    m.lm.T_c = T_c;")):
        check(text.count(anchor)==1,anchor)
        text=text.replace(anchor,replacement)
    anchor="auto row_trial = row_prefill_trial::open(*cs, m.row_resident, n, L, N, K, NEr);"
    check(text.count(anchor)==1,"prefill cache boundary")
    return text.replace(anchor,anchor+"""
    if (std::getenv("STRATA_ROW_PREFILL_CACHE")) {
        if (!row_trial || !m.cache || !m.host_res || !m.row_loan)
            throw std::runtime_error("row cache geometry");
        // host_res excludes the active tail loan. Check the inverse mapping
        // independently before handing immutable pointers to the prompt.
        int first=0;
        const auto slots=m.cache->slots();
        while (first<slots && first<=1425 && m.cache->device_slot(first)!=m.row_loan) ++first;
        if (first<128 || first>1425 || first>=slots) throw std::runtime_error("row loan boundary");
        bool seen[1425]{};
        const bool mixed_audit=std::getenv("STRATA_ROW_MIXED_AUDIT")!=nullptr;
        int changed=0;
        const uint8_t* kept[40*256]{};
        for (int i=0;i<40*256;++i) {
            int slot=m.host_res[i];
            if (slot<0) continue;
            if (slot>=first || seen[slot] || !row_engine::SlotOwners::matches(m.cache,slot,i) ||
                m.cache->slot_room(slot)<size_t(i/256<5?1677312:1939456))
                throw std::runtime_error("row slot identity or extent");
            if(mixed_audit && m.cache->slot_of(i/256,i%256)!=slot) ++changed;
            seen[slot]=true;
            kept[i]=m.cache->device_slot(slot);
        }
        for(int i=0;i<first;++i)
            if(!seen[i]) throw std::runtime_error("missing kept slot");
        if(mixed_audit) std::fprintf(stderr,"ROWOWNERS %d %d\\n",first,changed);
        row_prefill_trial::bind_cache(*row_trial,kept,first);
    }""")



def trace_chunks(text):
    anchor='core::progress_at("reading the prompt (qwen4 layer-major): layer"'
    check(text.count(anchor)==1,"layer trace entry")
    prefix,body=text.split(anchor)
    def insert(start,code,before=False):
        nonlocal body
        hits=[line for line in body.splitlines() if line.strip().startswith(start)]
        check(len(hits)==1,start)
        line,=hits
        body=body.replace(line,(code+"\n"+line) if before else (line+"\n"+code))
    insert("bool normed = false;",r"""
                    int trace_half=0;
                    std::vector<uint32_t> key_trace,value_trace;
                    auto trace_rows = [&](const char* label, const void* data, int64_t width, int64_t stride=0,int64_t rows=0,int64_t offset=0,std::vector<uint32_t>* parts=nullptr) {
                        if (!std::getenv("STRATA_ROW_TRACE_CHUNKS")) return;
                        if (!rows) rows=T;
                        if (!data || !m.cs->is_in_order() || (!parts && (rows%2048 || offset%2048)) || offset+rows>T || t0%2048 || width%4 || width<=0 ||
                            (stride && (stride<width || stride%4))) throw std::runtime_error("trace rows");
                        const auto* src=static_cast<const unsigned char*>(data);
                        if (!stride) stride=width;
                        constexpr size_t lanes=16;
                        const size_t words=rows*lanes;
                        std::vector<uint32_t> host(words);
                        auto* hashes=sycl::malloc_device<uint32_t>(words,*m.cs);
                        if (!hashes) throw std::bad_alloc();
                        m.cs->parallel_for(sycl::range<1>(words),[=](sycl::id<1> idx) {
                            const auto* row=src+(idx[0]/lanes)*stride;
                            uint32_t h=2166136261u;
                            for (int64_t j=(idx[0]%lanes)*4;j<width;j+=4*lanes) {
                                uint32_t v;
                                __builtin_memcpy(&v,row+j,4);
                                h=(h^v)*16777619u;
                            }
                            hashes[idx[0]]=h;
                        });
                        m.cs->memcpy(host.data(),hashes,words*4).wait_and_throw();
                        sycl::free(hashes,*m.cs);
                        if (parts) {
                            if (parts->size()!=size_t(offset)*lanes)
                                throw std::runtime_error("trace order");
                            parts->insert(parts->end(),host.begin(),host.end());
                            if (offset+rows<T) return;
                            host.swap(*parts);
                            offset=0;
                            rows=T;
                        }
                        for (int64_t r=0;r<rows;r+=2048)
                            std::fprintf(stderr,"ROWTRACE %d %d %s %d %016llx\n",int(l),trace_half,label,int(t0+offset+r),
                                (unsigned long long)pf_hash_fnv(host.data()+r*lanes,2048*lanes*4));
                    };
                    """)
    insert("for (int half = 0; half < 2; ++half) {",r"""
                    trace_half=half;
                    trace_rows("R",m.R,D*4);""")
    for start,items,before in [
        ("if (!bf16_proj(m.gemm, wd,",['"xn",m.xn16,D*2,ldx*2'],True),
        ("gr_silu(m.lo,",['"lo",m.lo,LR*4','"lo16",m.lo16,LR*2'],False),
        ("if (!bf16_proj(m.gemm, wi,",['"gated",m.gated,D*4','"inj",m.inj,HC*4'],False),
        ("else gr_mix_r(m.R,",['"mixed",m.mixed_h,N*2','"bf",m.mixed_bf,N*2'],False),
        ("gdn_gates(m.ab,",['"qkv",m.qkv,C*4','"z",m.z,ZV*4','"ab",m.ab,HV*8','"gate",m.gate,HV*4','"beta",m.beta,HV*4'],False),
        ("gdn_conv(conv,",['"conv",m.hbuf,C*4'],False),
        ("if (!native_proj(m.gemm, wo, m.y_h,",['"yh",m.y_h,ZV*2,(ld_y?ld_y:ZV)*2'],True),
        ("const core::WeightRef* wnn = nullptr;",['"bo",m.bo,N*4'],True),
        ("route(m.logits,",['"router",m.logits,NE*4','"ids",m.lm.ids_bank+t0*K,K*4'],False),
        ("moe_shared_init(m.shared,",['"sg",m.sg,4','"shared",acc,N*4'],False)
    ]:
        insert(start,'                        if (l<4) { '+''.join('trace_rows('+x+'); ' for x in items)+'}',before)
    insert("const bool steered_prev =",r"""
                    if (l==1) {
                        trace_rows("previous",m.R,D*4);
                        trace_rows("combined",acc,N*4);
                        trace_rows("inject",m.inj,HC*4);
                    }""",True)
    insert("if (!ple_land_lm(c, T))",r"""
                    trace_rows("residual",m.R,D*4);
                    trace_rows("emb",m.ple_emb,N*4);""")
    insert("if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16",r"""
                            trace_rows("key",key,HD*4,0,nb,s0,&key_trace);
                            trace_rows("value",val,N*4,0,nb,s0,&value_trace);""")
    def replace_line(start,replacement):
        nonlocal body
        line,=[x for x in body.splitlines() if x.strip().startswith(start)]
        body=body.replace(line,replacement)
    replace_line("if (!bf16_proj(m.gemm, wd,",r"""
                    if (std::getenv("STRATA_ROW_MATCH_GEMM")) {
                        if (T!=4096 || m.xn16_lo || wd->ne0!=D || wd->ne1!=LR)
                            throw std::runtime_error("HC shape");
                        for (int r : {0,2048})
                            if (!bf16_proj(m.gemm,wd,m.xn16+r*ldx,m.lo+r*LR,2048,sd,err,0,nullptr,ldx!=D?ldx:0))
                                return false;
                    } else if (!bf16_proj(m.gemm,wd,m.xn16,m.lo,T,sd,err,0,m.xn16_lo,ldx!=D?ldx:0)) return false;""")
    replace_line("if (!bf16_proj(m.gemm, wr,",r"""
                        if (std::getenv("STRATA_ROW_MATCH_GEMM")) {
                            if (T!=4096 || m.mixed_bf_lo || wr->ne0!=N || wr->ne1!=NE)
                                throw std::runtime_error("router shape");
                            for (int r : {0,2048})
                                if (!bf16_proj(m.gemm,wr,m.mixed_bf+r*N,m.logits+r*NE,2048,
                                               v.name("ffn_gate_inp.weight"),err)) return false;
                        } else if (!bf16_proj(m.gemm,wr,m.mixed_bf,m.logits,T,v.name("ffn_gate_inp.weight"),err,0,m.mixed_bf_lo)) return false;""")
    replace_line("const int64_t SB = std::min<int64_t>(T,",r"""
                        const int64_t SB=std::min<int64_t>(T,m.region_bytes/per_token);
                        const bool match_ple=std::getenv("STRATA_ROW_MATCH_PLE")!=nullptr;
                        if (match_ple && (T!=4096 || SB<1910)) throw std::runtime_error("PLE capacity");""")
    replace_line("for (int64_t s0 = 0; s0 < T; s0 += SB)",r"""
                        for (int64_t s0=0,step=0;s0<T;s0+=step) {""")
    replace_line("const int64_t nb = std::min(SB, T - s0);",r"""
                            const int64_t nb=match_ple?std::min<int64_t>(1910,2048-s0%2048):std::min(SB,T-s0);
                            step=nb;
                            if (std::getenv("STRATA_ROW_TRACE_CHUNKS"))
                                std::fprintf(stderr,"ROWSB %lld %lld %lld\n",(long long)(t0+s0),(long long)nb,(long long)SB);""")
    return prefix+anchor+body



def gate_scratch(text):
    # Only the private 4096-row layer-major trial reaches this layout.
    anchor="bool Prefill::carve_lm("
    left,right=text.split(anchor)
    helper=r"""
static int row_prefill_gate_mode() {
    static const int result=[] {
        const char* v=std::getenv("STRATA_ROW_GATE");
        if (!v) return 0;
        if (v[0]<'0' || v[0]>'2' || v[1]) throw std::runtime_error("row gate mode");
        return int(v[0]-'0');
    }();
    return result;
}
"""
    text=left+helper+anchor+right
    for k,v in (
        ("    m.gated = o.take<float>(T * D, ok);",r"""
    const int gate_mode=row_prefill_gate_mode();
    if (gate_mode && (T!=4096 || W!=32768 || D!=8192 || !o.base || !m.cs->is_in_order()))
        return false;
    m.gated=gate_mode ? nullptr : o.take<float>(T * D, ok);"""),
        ("        m.ple_original_region_bytes = 0;",r"""
        m.ple_original_region_bytes = 0;
        if (gate_mode) {
            if (!ok || !base || region<T*D*sizeof(float) || uintptr_t(base)%64) return false;
            // PLE finishes first. The HC mix consumes gated before the
            // queue starts the next GDN, QSA or router projection.
            m.gated=reinterpret_cast<float*>(base);
        }"""),
        ("    o.take<uint16_t>(T * LR, ok);\n    f(T * D);\n    f(T * HC);",r"""    o.take<uint16_t>(T * LR, ok);
    // Mode 1 deliberately retains the old reservation to isolate layout.
    if (row_prefill_gate_mode()!=2) f(T * D);
    f(T * HC);"""),
        ("    const size_t want_rows = (size_t) W * (size_t) K;",r"""
    if (std::getenv("STRATA_ROW_GATE"))
        std::fprintf(stderr,"ROWGATE %d %llu %llu %llu\n",row_prefill_gate_mode(),
                     (unsigned long long)o.used,(unsigned long long)borrow_bytes,(unsigned long long)m.region_bytes);
    const size_t want_rows = (size_t) W * (size_t) K;"""),
        ("    if (std::getenv(\"STRATA_ROW_PREFILL_CACHE\")) {",r"""
    if (row_prefill_gate_mode() && (!row_trial || !std::getenv("STRATA_ROW_PREFILL_CACHE") ||
        n!=32768 || W_cap!=32768 || T_c!=4096 || cs!=m.cs || copy_events || kv_prefetch ||
        !m.cs->is_in_order() || m.gated!=reinterpret_cast<float*>(m.region) ||
        dpct::strata_common_async_failed.load()))
        throw std::runtime_error("row gate lifetime");
    if (std::getenv("STRATA_ROW_PREFILL_CACHE")) {""")):
        check(text.count(k)==1,k)
        text=text.replace(k,v)
    return text

def decode_ring_source(path):
    # Specialize the two G25 resident publisher paths locally. Preserve
    # the original entry point for the control and every other caller.
    text=path.read_text()
    def extract(start,end):
        check(text.count(start)==text.count(end)==1,start)
        return text[text.index(start):text.index(end,text.index(start))]
    kernel=extract("__dpct_inline__ void doorbell_publish_res_kernel(", "// #649 (HIP,")
    wrapper=extract("void doorbell_publish_res(", "bool doorbell_payload_ready(")
    load="const uint32_t next = strata::sys_load(seq) + 1u;"
    check(kernel.count(load)==2 and kernel.count("bool pair) {")==1,"sequence loads")
    kernel=kernel.replace(load,"const uint32_t next = ordinal;").replace(
        "bool pair) {","bool pair, uint32_t ordinal) {")
    check(wrapper.count("void* stream) {")==wrapper.count("fl, plain, pair);")==1,"resident publisher")
    wrapper=wrapper.replace("void* stream) {","uint32_t ordinal, void* stream) {").replace(
        "fl, plain, pair);","fl, plain, pair, ordinal);")
    variant=(kernel+wrapper).replace("doorbell_publish_res","decode_publish_ordinal")
    return text.replace("bool doorbell_payload_ready(",variant+"bool doorbell_payload_ready(")


def handoff_source(text):
    anchor="                return refill_issue(p, e) && refill_wait(p, e);"
    check(text.count(anchor)==1,"serial refill")
    body=r"""
                if (std::getenv("STRATA_ROW_REFILL_CONTROL")) {
                    const char* mode=std::getenv("STRATA_ROW_REFILL_CONTROL");
                    if (!row_engine::active() || srcp!=&arena_src || multi_gpu || o.batch ||
                        n_stages!=1 || p.lent.size()!=1206 || refill_blocking() ||
                        mode[0]<'0' || mode[0]>'2' || mode[1] || row_trial::handoff ||
                        dpct::strata_common_async_failed.load())
                        throw std::logic_error("serial arena refill only");
                    const strata::core::OnDevice on(p.dev);
                    auto& queue=dpct::get_in_order_queue();
                    if (!queue.is_in_order()) throw std::logic_error("unordered refill");
                    queue.wait_and_throw();
                    if (dpct::strata_common_async_failed.load()) return false;
                    const auto setup=Clock::now();
                    namespace nc=row_trial::copy;
                    std::unique_ptr<nc::NativeCopyList> direct;
                    if (*mode!='0') {
                        auto config=nc::copy_config(queue,*mode-'1');
                        config.flags|=ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY;
                        direct=std::make_unique<nc::NativeCopyList>(
                            sycl::get_native<nc::backend>(queue.get_context()),
                            sycl::get_native<nc::backend>(queue.get_device()),config);
                    }
                    for (const auto& [i,slot]:p.lent) {
                        const auto* source=srcp->blob(i/g.n_expert,i%g.n_expert);
                        auto* dest=p.cache->device_slot(slot);
                        if (!source || !dest) throw std::logic_error("missing refill endpoint");
                        if (direct) direct->validate_endpoints(queue,dest,source);
                        else if (sycl::get_pointer_type(source,queue.get_context())!=sycl::usm::alloc::host ||
                                 sycl::get_pointer_type(dest,queue.get_context())!=sycl::usm::alloc::device)
                            throw std::logic_error("refill requires host to device USM");
                    }
                    row_trial::Handoff state{direct.get()};
                    row_trial::handoff=&state;
                    const auto submit=Clock::now();
                    bool issued=false;
                    try {
                        issued=refill_issue(p,e);
                    } catch (...) {
                        row_trial::handoff=nullptr;
                        state.drain(queue);
                        throw;
                    }
                    row_trial::handoff=nullptr;
                    // Finish before publishing placement or releasing the loan.
                    state.drain(queue);
                    const auto complete=Clock::now();
                    if (!issued || dpct::strata_common_async_failed.load() ||
                        state.copies!=p.lent.size()) {
                        e="incomplete row refill"; return false;
                    }
                    size_t checked=0;
                    if (std::getenv("STRATA_QWEN4_RES_CHECK")) {
                        for (const auto& [i,slot]:p.lent) {
                            const auto layer=i/g.n_expert;
                            const auto* src_blob=srcp->blob(layer,i%g.n_expert);
                            const auto bytes=strata::kernels::cpu::expert_layout().blob_bytes(layer);
                            if (!src_blob || !p.cache->verify_slot(slot,src_blob,e,bytes)) return false;
                            ++checked;
                        }
                        queue.wait_and_throw();
                        if (dpct::strata_common_async_failed.load()) { e="refill readback"; return false; }
                    }
                    auto ns=[](auto dt) {return (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count();};
                    std::fprintf(stderr,"ROWREFILL %s %u %zu %zu %lld %lld %lld\n",mode,
                        state.copies,checked,state.bytes,ns(submit-setup),
                        ns(complete-submit)-state.drain_ns,state.drain_ns);
                    return refill_wait(p,e);
                }
"""
    sync="if (!refill_blocking() && ++queued % 256 == 0 && !p.cache->sync_queued(e)) return false;"
    check(text.count(sync)==1,"refill drain")
    text=text.replace(sync,"""if (!refill_blocking() && ++queued % 256 == 0) {
                        if (row_trial::handoff) row_trial::handoff->drain(dpct::get_in_order_queue());
                        else if (!p.cache->sync_queued(e)) return false;
                    }""")
    return '#include "'+str(HERE/"refill.hpp")+'"\n'+text.replace(anchor,body+anchor)


def sources():
    import pv_heads
    attention=CORE.parent/"kernels/cuda/qsa_prompt_attn_esimd.dp.cpp"
    layout=CPU/"expert_layout.cpp"
    arena=CORE/"expert_source.cpp"
    verify=CORE/"verify.cpp"
    load="    g_layout = L;\n    return true;\n#endif"
    path='const std::string path = pack_dir + "/experts.bin";'
    single="if (d.failed) return;   // a previous layer already failed"
    dispatch="d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], d.jobs_multi.data(), njobs);"
    plan="    const bool native = lay.native;"
    group="int64_t gy, float* dst_buf) {"
    wait="    if (wait_failed(pos0, T, G, false, err)) return false;"
    elementwise=attention.with_name("elementwise.dp.cpp")
    rendered={
        elementwise:decode_ring_source(elementwise),
        attention:pv_heads.render(attention),
        PREFILL:gate_scratch(trace_chunks(timed_prefill(cached_prefill()))),
        CORE.parent/"program/generate.cpp":patch(CORE.parent/"program/generate.cpp","window_policy.hpp",[
            ("drive.d.pcie_num = std::max(0, std::min(256, (int) (req_pcie_frac * 256.0 + 0.5)));",
             """if (std::getenv("STRATA_ROW_EMPTY") &&
                (req_pcie_frac != 0.0 || o.pcie_frac != 0.0 || o.pcie_frac_auto ||
                 o.batch != 0 || n_stages != 1 || pipe))
                throw std::logic_error("row empty requires fixed zero PCIe share");
            drive.d.pcie_num = std::max(0, std::min(256, (int) (req_pcie_frac * 256.0 + 0.5)));"""),
            ("                        int32_t lm_end = (int32_t)p.cache->slots();",
             """                        if (const auto* limit=std::getenv("STRATA_ROW_MATCH_LOAN")) {
                            if (!std::getenv("STRATA_ROW_PREFILL_CACHE") || std::string(limit)!="1" ||
                                lm_tc!=4096 || lm_w!=32768 || tokens!=32768)
                                throw std::runtime_error("row matched plan");
                            // Keep the 4096 loan and restore the smaller compute chunk.
                            lm_tc=2048;
                        }
                        int32_t lm_end = (int32_t)p.cache->slots();"""),
            ("auto adapt = [&](const std::vector<float>& usage_snap) -> bool {\n            if (!pending.empty()) return true;",
             "auto adapt = [&](const std::vector<float>& usage_snap, int limit = -1) -> bool {"
             " if (limit < 0) limit = o.adapt_swaps;\n            if (!pending.empty()) return true;"),
            ("if ((int) swaps.size() > o.adapt_swaps) swaps.resize((size_t) o.adapt_swaps);\n            static const bool decode_swaps",
             "if ((int) swaps.size() > limit) swaps.resize((size_t) limit);\n            static const bool decode_swaps"),
            ("    Options o;", "    Options o; bool fixed_interval=false, fixed_cap=false, fixed_decay=false;"),
            ('o.adapt_decay = strata::program::adapt_decay_checked(std::atof(next("--adapt-decay")));',
             '{ fixed_decay=true; o.adapt_decay = strata::program::adapt_decay_checked(std::atof(next("--adapt-decay"))); }'),
            ("auto snapshot_usage = [&]() -> std::vector<float> {",
             "auto snapshot_usage = [&](float decay) -> std::vector<float> {"),
            ("for (float& v : drive.d.usage) v *= o.adapt_decay;\n            return snap;",
             "for (float& v : drive.d.usage) v *= decay;\n            return snap;"),
            ("auto usnap = snapshot_usage();\n                        pl_adapt_done",
             "auto usnap = snapshot_usage(o.adapt_decay);\n                        pl_adapt_done"),
            ('o.adapt_every = std::atoi(next("--adapt-every"));',
             '{ fixed_interval=true; o.adapt_every = std::atoi(next("--adapt-every")); }'),
            ('o.adapt_swaps = std::atoi(next("--adapt-swaps"));',
             '{ fixed_cap=true; o.adapt_swaps = std::atoi(next("--adapt-swaps")); }'),
            ("int64_t draft_offered = 0, draft_accepted = 0;",
             """row_engine::WindowPolicy row_policy(row_engine::active() && use_df2 && !remote_opt &&
                 !o.adapt_async && !o.suffix_draft && !o.lookup_chain && !o.batch && o.pipeline_windows<=0);
             const bool probe_prefix=std::getenv("STRATA_ROW_PREFIX_PROBE")!=nullptr;
             if(probe_prefix && (!row_policy.automatic || !std::getenv("STRATA_ROW_ROUTE_FILE")))
                 throw std::logic_error("prefix probe requires serial row routes");
             std::vector<float> probe_logits;
             int probe_chosen=-1,probe_width=0,probe_row=-1;
             int64_t draft_offered = 0, draft_accepted = 0;"""),
            ("""if (!drive.d.usage.empty() && !ajob && pending.empty() && ((rounds + 1) % o.adapt_every) == 0) {
                    auto usnap = snapshot_usage();
                    if (sycl_mirror_adapt()) adapt_ok = adapt(usnap);
                    else adapt_thr = std::thread([&, u = std::move(usnap)] {""",
             """const bool ready_row = !drive.d.usage.empty() && !ajob && pending.empty();
                if(probe_prefix && produced_n<=99 && produced_n+a>=99) {
                    probe_row=int(99-produced_n);
                    probe_width=int(T);
                    probe_chosen=outv[probe_row];
                    row_engine::freeze_decode_routes();
                    probe_logits.resize(ver.vocab());
                    if(!ver.copy_logits(probe_row,probe_logits.data()))
                        throw std::runtime_error("prefix logits");
                }
                // Observe before drafting the next window overwrites drafts[].
                if (row_policy.audit && row_policy.automatic && T >= 2 &&
                    S_mtp >= 3 && remaining >= 3 && p + 3 <= o.max_context) {
                    if (!use_df2 || !draft_on || first_window || head_only || from_sfx ||
                        chain_n || !fol.empty() || drafts.size() < 2 || drafts[0] != window[1])
                        std::abort();
                    // The second greedy output is on the committed prefix only
                    // after a first hit. Exclude truncated prefixes at EOS.
                    if (prefix.accepted == 0 || a >= 1) {
                        const bool second = prefix.accepted >= 1 && drafts[1] == outv[1];
                        std::fprintf(stderr,"ROWSECOND %d %d %d %d %d\\n",
                            row_policy.windows+1, int(T), int(prefix.accepted),
                            int(row_extended), int(second));
                    }
                }
                const int row_limit = row_policy.setting ?
                    row_policy.decide(prefix.accepted, T-1, ready_row && use_df2 && !remote_opt &&
                                      o.adapt_every == 1 && o.adapt_swaps == 96) :
                    row_policy.automatic ?
                    row_policy.update(prefix.accepted,T-1,o.adapt_every,o.adapt_swaps,
                                      fixed_interval,fixed_cap,ready_row) :
                    (ready_row && o.adapt_every>0 && ((rounds + 1) % o.adapt_every) == 0 ? o.adapt_swaps : 0);
                if (row_limit) {
                    const float decay=row_policy.decode_decay(o.adapt_decay,fixed_decay);
                    if(row_policy.audit) std::fprintf(stderr,"ROWDECAY %d %.6f\\n",row_policy.windows,double(decay));
                    auto usnap = snapshot_usage(decay);
                    if (sycl_mirror_adapt()) adapt_ok = adapt(usnap, row_limit);
                    else adapt_thr = std::thread([&, row_limit, u = std::move(usnap)] {"""),
            ("                        adapt_ok = adapt(u);","                        adapt_ok = adapt(u, row_limit);"),
            ("                if (first_window || head_only) T = 1;", """                bool row_extended = false;
                if (row_policy.keep_first() && T == 1 && !first_window && !head_only &&
                    remaining >= 2 && p + 2 <= o.max_context && use_df2 && draft_on &&
                    S_mtp >= 2 && !dfr_lookup && !o.suffix_draft && !o.lookup_chain) {
                    T = 2;
                    row_extended = true;
                }
                if (first_window || head_only) T = 1;"""),
            ("++dec_windows; dec_T += T;", """++dec_windows; dec_T += T;
                    if (row_extended) {
                        if (T != 2 || from_sfx || chain_n || prefix.accepted > 1) std::abort();
                        ++row_policy.extended;
                        row_policy.extra_hits += prefix.accepted;
                    }"""),
            ("            std::fflush(stdout);\n            if (q4_report_plan)",
             r"""            std::fflush(stdout);
            row_engine::finish_decode_routes();
            if(!probe_logits.empty()) {
                int best=-1,next=-1;
                for(int i=0;i<int(probe_logits.size());++i) {
                    if(!std::isfinite(probe_logits[i])) throw std::runtime_error("prefix nonfinite");
                    if(best<0 || probe_logits[i]>probe_logits[best]) {
                        next=best;
                        best=i;
                    } else if(next<0 || probe_logits[i]>probe_logits[next]) next=i;
                }
                if(next<0) throw std::runtime_error("prefix vocab");
                std::fprintf(stderr,"ROWPREFIX %d %d %d %d %a %d %a\n",
                    probe_width,probe_row,probe_chosen,best,double(probe_logits[best]),
                    next,double(probe_logits[next]));
            }
            if (q4_report_plan)"""),
            ("// DONE <generated> <prompt> <prompt ms>", "row_policy.report();\n            // DONE <generated> <prompt> <prompt ms>")]),
        layout:patch(layout,"engine_host.hpp",[
            (load,"    if (row_engine::active()) row_engine::configure(L);\n"+load)]),
        arena:patch(arena,"engine_host.hpp",[
            (path,'const std::string path = (row_engine::active() ? row_engine::root() : pack_dir) + "/experts.bin";'),
            ("P.counts[2] = fetches;", """if (row_engine::active() && (d.pcie_num || fetches) &&
            std::getenv("STRATA_ROW_EMPTY")) std::abort();
        if (row_engine::active() && d.n_expert==256) row_engine::decode_routes(d.layers,n,ids,kind,d.host_res);
        P.counts[2] = fetches;"""),
            (single,'if (row_engine::active()) { d.failed=true; d.fail="row single dispatch"; return; }\n    '+single),
            (plan+"\n    if (native && d.nact_multi",plan+"""
    float row_copy[8*2048];
    if (row_engine::active()) {
        if (!native || H!=2048 || n_tok>8 || k!=8 || d.peer || d.remote_count || !d.plan || !x_f) {
            d.failed=true; d.fail="row dispatch"; return;
        }
        std::memcpy(row_copy,x_f,n_tok*2048*sizeof(float));
    }
    if (native && d.nact_multi"""),
            ("if (any_cpu) {\n","if (any_cpu && !row_engine::active()) {\n"),
            ("jb.nact[jb.nt] = native ?", "jb.nact[jb.nt] = row_engine::active() ? static_cast<const void*>(row_copy+t*2048) : native ?"),
            (dispatch,"""if (row_engine::active()) {
                if (!row_engine::serve(*d.pool,d.layers,d.jobs_multi.data(),njobs)) {
                    d.failed=true; d.fail="row CPU expert"; return;
                }
            } else """+dispatch)]),
        verify:patch(verify,"engine_device.hpp",[
            ("                doorbell_publish_res(xm,",r"""                static const bool direct=[] {
                    auto v=std::getenv("STRATA_ROW_ORDINAL");
                    if (!v) return false;
                    if (!row_engine::active() || (*v!='0' && *v!='1') || v[1])
                        throw std::logic_error("row ordinal mode");
                    return *v=='1';
                }();
                if (direct) {
                    if (lb_!=0 || l<0 || l>=40 || G<1 || G>2 || grp<0 || grp>=G ||
                        batch_rec_ || ar_on() || ep_on() || device_plan_ || remote_opt_)
                        throw std::logic_error("unsupported row ordinal path");
                    if (l==0 && grp==0) std::fprintf(stderr,"ROWORDINAL %d %d\n",int(T),int(G));
                    strata::kernels::decode_publish_ordinal(xm, ids_ + tb*K, layer_res,
                        int(g.n_expert), n*N, n*K, m_x_ + tb*N, m_ids_ + tb*K, m_seq_,
                        uint32_t((l-lb_)*G+grp+1), cs);
                } else doorbell_publish_res(xm,"""),
            ("if (device_plan_) { if (!lean) wait_flag_ge_or(m_flagB_",r"""int empty_mask=0;
            if (row_engine::active()) {
                if (const char* value=std::getenv("STRATA_ROW_EMPTY")) {
                    if (*value<'0' || *value>'7' || value[1] || lean || device_plan_ ||
                        remote_opt_ || batch_rec_ || sink_.pcie_mode!=2)
                        throw std::logic_error("unsupported empty-group path");
                    empty_mask=*value-'0';
                    if (!l) std::fprintf(stderr,"ROWEMPTY %d %d\n",int(T),empty_mask);
                }
            }
            if (device_plan_) { if (!lean) wait_flag_ge_or(m_flagB_"""),
            ("else wait_flag_ge(m_flagB_, ring, cs, m_wrec_, kWaitPcie);",
             "else if (!(empty_mask&1)) wait_flag_ge(m_flagB_, ring, cs, m_wrec_, kWaitPcie);"),
            ("if (!lean && sink_.pcie_mode == 2)", "if (!lean && !(empty_mask&2) && sink_.pcie_mode == 2)"),
            ("if (!lean) grouped(p_ptr2,", "if (!lean && !(empty_mask&4)) grouped(p_ptr2,"),
            ("} else if (!qdedup && !q8_ffn) {",r"""} else if (!qdedup && !q8_ffn) {
                const bool omit = row_engine::active() && std::getenv("STRATA_ROW_SKIP_Q8");
                if (omit && (ep_on() || ar_on() || batch_rec_ || decode_rows_ ||
                             device_plan_ || remote_opt_ || b60_layout_requested()))
                    throw std::logic_error("unsupported row decode input");
                if (row_engine::active() && l == 0 && grp == 0)
                    std::fprintf(stderr,"ROWPATH %d %d %d\n",T,int(omit),int(sh_fork));
                if (!omit)"""),
            ("hit_scratch_ = b.take<uint8_t>(","hit_scratch_ = b.take<uint8_t>(row_engine::active() ? row_engine::scratch_bytes() : "),
            ("    if (ep_on() && !ep_init(err))","    if (row_engine::active()) row_engine::init(*cs_,hit_scratch_);\n    if (ep_on() && !ep_init(err))"),
            (group,group+"""
            if (row_engine::active()) {
                if (!lay.native || K!=8 || N!=2048 || ep_on() || ar_on() || remote_opt_ ||
                    batch_rec_ || decode_rows_ || device_plan_ || b60_layout_requested())
                    throw std::logic_error("row trial unsupported verifier");
                row_engine::grouped(*cs,l,n,gp,gs,gn,p_dst,p_tok,gy!=0,mixed_+tb*N,hit_scratch_,dst_buf);
                return;
            }"""),
            (wait,wait+"""
    if (row_engine::active() && !row_engine::verify(*cs_,hit_scratch_)) {
        err="row GPU validity"; return false;
    }
""")])}

    import decode_groups
    program=CORE.parent/"program/generate.cpp"
    rendered[program]=decode_groups.render(rendered[program])
    rendered[program]=process_cpu(rendered[program])
    rendered[program]=handoff_source(rendered[program])
    cache=CORE/"expert_cache.cpp"
    src=cache.read_text()
    start=src.index("bool ExpertCache::fill_slot_queued(")
    end=src.index("bool ExpertCache::sync_queued(",start)
    original="DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(dst, host_blob, n).wait());"
    check(src[start:end].count(original)==1,"queued fill")
    copy="""DPCT_CHECK_ERROR(([&] {
            if (auto* state=row_trial::handoff) {
                if (state->list) state->list->append(dst,host_blob,n);
                else dpct::get_in_order_queue().memcpy(dst,host_blob,n);
                ++state->copies;
                state->bytes+=n;
            } else dpct::get_in_order_queue().memcpy(dst,host_blob,n).wait();
        })());"""
    rendered[cache]=('#include "'+str(HERE/"refill.hpp")+'"\n'+src[:start]+
                     src[start:end].replace(original,copy)+src[end:])
    for path in (program,PREFILL):
        rendered[path]='#include "'+str(HERE/"slot_owners.hpp")+'"\n'+rendered[path]
    return rendered


def manifest(work):
    return {p.name:[p.stat().st_size,digest(p)] for p in sorted(work.iterdir())}


def build():
    inputs()
    rendered=sources()
    work=Path(tempfile.mkdtemp(prefix="strata-row-engine-"))
    print(work,flush=True)
    lines=subprocess.check_output(["/usr/bin/ninja","-t","commands","strata"],cwd=BUILD,text=True).splitlines()

    def flags(path):
        line,=[shlex.split(s) for s in lines if s.endswith(" -c "+str(path))]
        return line[:line.index("-MD")]

    environment=env()
    objects=[]
    def compile_one(src,args):
        obj=work/(src.stem+".o")
        command([*args,"-o",obj,"-c",src],BUILD,environment,900)
        objects.append(obj)
        print("compiled",obj.name,flush=True)

    cpu=flags(CPU/"pool.cpp")
    command([cpu[0],"-O3","-std=c++20","-march=znver3","-fp-model=precise",
             "-ffp-contract=off",HERE/"usage_replay.cpp","-o",work/"usage_replay"],
            BUILD,environment,120)
    compile_one(HERE/"engine_host.cpp",[cpu[0],*[f for f in cpu if f.startswith(("-I","-D"))],
        "-O3","-std=c++20","-march=znver3","-fp-model=precise","-ffp-contract=off","-pthread"])
    for stem in ("engine_device","sweep"):
        extra=["-idirafter",str(HERE.parents[2]/"include")] if stem=="sweep" else []
        compile_one(HERE/(stem+".cpp"),flags(PREFILL)+["-ffp-contract=off"]+extra)
    for path,text in rendered.items():
        src=work/path.name
        src.write_text(text)
        extra=["-idirafter",str(HERE.parents[2]/"include")] if path.name in ("generate.cpp","expert_cache.cpp") else []
        compile_one(src,flags(path)+["-iquote",path.parent]+extra)
    link=shlex.split(lines[-1])[2:-2]
    check(link[link.index("-o")+1]=="strata","link")
    link[link.index("-o")+1]=work/"strata"
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    at=link.index("libstrata_engine.a")
    command(link[:at]+objects+link[at:],BUILD,environment,900)
    inputs()
    for path,text in sources().items():
        check((work/path.name).read_text()==text,path)
    print(json.dumps(manifest(work)),flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        build()
