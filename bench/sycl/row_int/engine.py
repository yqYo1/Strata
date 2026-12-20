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
    for old,new in changes:
        check(text.count(old)==(2 if old.startswith('const std::string path = pack_dir') else 1),old)
        text=text.replace(old,new)
    return '#include "'+str(HERE/header)+'"\n'+text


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
        if (!row_trial || !m.cache || !m.host_res || m.cache->slots()!=2488)
            throw std::runtime_error("row cache geometry");
        // host_res excludes the active tail loan. Check the inverse mapping
        // independently before handing immutable pointers to the prompt.
        int first=0;
        while (first<2488 && m.cache->device_slot(first)!=m.row_loan) ++first;
        if (first<128 || first>1425) throw std::runtime_error("row loan boundary");
        bool seen[1425]{};
        const uint8_t* kept[40*256]{};
        for (int i=0;i<40*256;++i) {
            int slot=m.host_res[i];
            if (slot<0) continue;
            if (slot>=first || seen[slot] || m.cache->slot_of(i/256,i%256)!=slot ||
                m.cache->slot_room(slot)<size_t(i/256<5?1677312:1939456))
                throw std::runtime_error("row slot identity or extent");
            seen[slot]=true;
            kept[i]=m.cache->device_slot(slot);
        }
        for(int i=0;i<first;++i)
            if(!seen[i]) throw std::runtime_error("missing kept slot");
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

def decode_vocab(path):
    # Two contiguous tile-aligned ranges in the existing output matrix.
    return patch(path,"window_policy.hpp",[
        ("namespace strata::core {",r"""
#include <cmath>
namespace strata::kernels {
void b60_mtp_q8_multi_soa_probe(const void*,const void*,float*,int,int,int,void*);
}
namespace strata::core {
static int decode_vocab_mode() {
    static const int width=[] {
        auto v=std::getenv("STRATA_ROW_VOCAB");
        if (!v) return 0;
        if (*v<'0' || *v>'3' || v[1]) throw std::invalid_argument("draft vocabulary mode");
        return *v-'0';
    }();
    return width;
}
static constexpr int decode_vocab_tail=512;
// Private one-request trial. Reject reuse or another drafter on this thread.
struct DecodeCoverage {
    const Dflash2Drafter* owner=nullptr;
    int64_t last=-1, outside[4]={-1,-1,-1,-1};
    bool full=false;
    bool observe(const Dflash2Drafter* d,int64_t pos,int32_t anchor) {
        if ((owner && owner!=d) || pos<=last || anchor<0 || anchor>=248320)
            throw std::logic_error("draft coverage input");
        owner=d;
        last=pos;
        if (full || anchor<98304 || anchor>=248320-decode_vocab_tail) return false;
        const int64_t oldest=outside[decode_vocab_mode()==2 ? 3 : 0];
        full=oldest>=0 && pos-oldest<=32;
        for (int i=0;i<3;++i) outside[i]=outside[i+1];
        outside[3]=pos;
        return full;
    }
};
static thread_local DecodeCoverage decode_coverage;
static int decode_vocab_prefix() {
    return decode_vocab_mode() && !decode_coverage.full ? 98304 : 0;
}
"""),
        ("    if (!exec_[n_new]) {",r"""    if (decode_vocab_mode()>=2) {
        const int64_t pos=pos0+n_new-1;
        const bool change=decode_coverage.observe(this,pos,anchor);
        if (change) {
            cs_->wait_and_throw();
            for (auto& e : exec_) { delete e; e=nullptr; }
            std::fprintf(stderr,"ROWFULL %lld\n",(long long)pos);
        }
        if (std::getenv("STRATA_ROW_CHECK_VOCAB"))
            std::fprintf(stderr,"ROWANCHOR %lld %d %d\n",(long long)pos,anchor,decode_vocab_prefix());
    }
    if (!exec_[n_new]) {"""),
        ("        qwen4_decode_head::project(route,",r"""        const int prefix=decode_vocab_prefix(), full=int(n_dvocab_);
        constexpr int tail=decode_vocab_tail;
        const int count=prefix+tail;
        if (prefix) {
            if (!kQwen4Draft || head_type_!=8 || N_!=2048 || full!=248320 || dvocab_ ||
                ndraft_!=7 || count*2>full || route!=qwen4_decode_head::Route::native ||
                !cs_->is_in_order() || b60_cached_mtp_q8_weight(head_w_,full,N_,ndraft_,device_)!=head_w_)
                throw std::invalid_argument("draft vocabulary layout");
            auto* suffix=static_cast<const uint8_t*>(head_w_)+size_t(full-tail)*2176;
            b60_mtp_q8_multi_soa_probe(head_w_,xq_,logits_,N_,prefix,ndraft_,cs_);
            b60_mtp_q8_multi_soa_probe(suffix,xq_,logits_+7*prefix,N_,tail,ndraft_,cs_);
            auto* src=logits_;
            auto* dst=src+7*count;
            cs_->parallel_for(sycl::range<1>(7*count),[=](sycl::id<1> idx) {
                int r=idx[0]/count,c=idx[0]%count;
                dst[idx[0]]=src[c<prefix ? r*prefix+c : 7*prefix+r*tail+(c-prefix)];
            });
        } else qwen4_decode_head::project(route,"""),
        ("        df2_topk(logits_,",r"""        if (std::getenv("STRATA_ROW_VOCAB"))
            std::fprintf(stderr,"ROWVOCAB %d %d %d %d\n",prefix,full,ndraft_,int(route));
        if (prefix) {
            df2_topk(logits_+7*count,count,nullptr,ndraft_,topscratch_,topval_,toptok_,cs_);
            auto* ids=toptok_;
            cs_->parallel_for(sycl::range<1>(7*kDf2TopK),[=](sycl::id<1> idx) {
                if (ids[idx[0]]>=prefix) ids[idx[0]]+=full-count;
            });
        } else df2_topk(logits_,"""),
        ("    transfer.complete = true;\n    for (int i = 0; i < kDrafts; ++i)",r"""    transfer.complete = true;
    if (decode_vocab_prefix() && std::getenv("STRATA_ROW_CHECK_VOCAB")) {
        using namespace kernels;
        const int prefix=decode_vocab_prefix(), full=int(n_dvocab_), count=prefix+decode_vocab_tail;
        std::vector<float> sub(7*count), ref(7*full);
        int ids[7*kDf2TopK];
        float values[7*kDf2TopK];
        cs_->memcpy(sub.data(),logits_+7*count,sub.size()*4).wait_and_throw();
        cs_->memcpy(ids,toptok_,sizeof(ids)).wait_and_throw();
        cs_->memcpy(values,topval_,sizeof(values)).wait_and_throw();
        qwen4_decode_head::project(qwen4_decode_head::Route::native,head_type_,head_w_,xq_,
                                   logits_,N_,full,ndraft_,cs_);
        cs_->memcpy(ref.data(),logits_,ref.size()*4).wait_and_throw();
        for (int r=0;r<7;++r) {
            auto* a=sub.data()+r*count;
            auto* b=ref.data()+r*full;
            if (std::memcmp(a,b,4*prefix) ||
                std::memcmp(a+prefix,b+full-decode_vocab_tail,4*decode_vocab_tail))
                throw std::runtime_error("draft vocabulary logits");
            int better=0;
            const int last=(r+1)*kDf2TopK-1;
            for (int j=r*kDf2TopK;j<=last;++j) {
                int id=ids[j];
                if (id<0 || id>=full || (id>=prefix && id<full-decode_vocab_tail) ||
                    values[j]!=b[id] || (j%kDf2TopK && (values[j]>values[j-1] ||
                    (values[j]==values[j-1] && id<=ids[j-1]))))
                    throw std::runtime_error("draft vocabulary mapping");
            }
            for(int i=0;i<count;++i) {
                if (!std::isfinite(a[i])) throw std::runtime_error("draft vocabulary nonfinite");
                int id=i<prefix ? i : i+full-count;
                better+=a[i]>values[last] || (a[i]==values[last] && id<ids[last]);
            }
            if (better!=kDf2TopK-1) throw std::runtime_error("draft vocabulary top-k");
        }
        std::fprintf(stderr,"ROWVOCABCHECK %d\n",count);
    }
    for (int i = 0; i < kDrafts; ++i)""")])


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
    return {
        CORE/"dflash2.cpp":decode_vocab(CORE/"dflash2.cpp"),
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
            ("int64_t draft_offered = 0, draft_accepted = 0;",
             "row_engine::WindowPolicy row_policy; int64_t draft_offered = 0, draft_accepted = 0;"),
            ("""if (!drive.d.usage.empty() && !ajob && pending.empty() && ((rounds + 1) % o.adapt_every) == 0) {
                    auto usnap = snapshot_usage();
                    if (sycl_mirror_adapt()) adapt_ok = adapt(usnap);
                    else adapt_thr = std::thread([&, u = std::move(usnap)] {""",
             """const bool ready_row = !drive.d.usage.empty() && !ajob && pending.empty();
                const int row_limit = row_policy.setting ?
                    row_policy.decide(prefix.accepted, T-1, ready_row && use_df2 && !remote_opt &&
                                      o.adapt_every == 1 && o.adapt_swaps == 96) :
                    (ready_row && ((rounds + 1) % o.adapt_every) == 0 ? o.adapt_swaps : 0);
                if (row_limit) {
                    auto usnap = snapshot_usage();
                    if (sycl_mirror_adapt()) adapt_ok = adapt(usnap, row_limit);
                    else adapt_thr = std::thread([&, row_limit, u = std::move(usnap)] {"""),
            ("                        adapt_ok = adapt(u);","                        adapt_ok = adapt(u, row_limit);"),
            ("                if (first_window || head_only) T = 1;", """                bool row_extended = false;
                if (row_policy.keep_first && T == 1 && !first_window && !head_only &&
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
            ("// DONE <generated> <prompt> <prompt ms>", "row_policy.report();\n            // DONE <generated> <prompt> <prompt ms>")]),
        layout:patch(layout,"engine_host.hpp",[
            (load,"    if (row_engine::active()) row_engine::configure(L);\n"+load)]),
        arena:patch(arena,"engine_host.hpp",[
            (path,'const std::string path = (row_engine::active() ? row_engine::root() : pack_dir) + "/experts.bin";'),
            ("P.counts[2] = fetches;", """if (row_engine::active() && (d.pcie_num || fetches) &&
            std::getenv("STRATA_ROW_EMPTY")) std::abort();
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
    compile_one(HERE/"engine_host.cpp",[cpu[0],*[f for f in cpu if f.startswith(("-I","-D"))],
        "-O3","-std=c++20","-march=znver3","-fp-model=precise","-ffp-contract=off","-pthread"])
    for stem in ("engine_device","sweep"):
        extra=["-idirafter",str(HERE.parents[2]/"include")] if stem=="sweep" else []
        compile_one(HERE/(stem+".cpp"),flags(PREFILL)+["-ffp-contract=off"]+extra)
    for path,text in rendered.items():
        src=work/path.name
        src.write_text(text)
        compile_one(src,flags(path)+["-iquote",path.parent])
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
