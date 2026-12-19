"""Build a private G25 verifier with row-v1 weights in both phases."""
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from capture import BUILD, HERE, LOCK, PREFILL, SOURCE, check, command, digest, env, inputs, sweep_source

CORE=SOURCE/"engine/sycl/src/core"
CPU=SOURCE/"engine/src/kernels/cpu"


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
    insert("for (int half = 0; half < 2; ++half) {",r"""
                    auto trace_rows = [&](const char* label, const void* data, int64_t width, int64_t stride=0) {
                        if (!std::getenv("STRATA_ROW_TRACE_CHUNKS")) return;
                        if (!data || !m.cs->is_in_order() || T%2048 || t0%2048 || width%4 || width<=0 ||
                            (stride && (stride<width || stride%4))) throw std::runtime_error("trace rows");
                        const auto* src=static_cast<const unsigned char*>(data);
                        if (!stride) stride=width;
                        constexpr size_t lanes=16;
                        const size_t words=T*lanes;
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
                        for (int64_t r=0;r<T;r+=2048)
                            std::fprintf(stderr,"ROWTRACE %d %d %s %d %016llx\n",int(l),half,label,int(t0+r),
                                (unsigned long long)pf_hash_fnv(host.data()+r*lanes,2048*lanes*4));
                    };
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
    insert("gr_silu(m.lo,",r"""
                    if (std::getenv("STRATA_ROW_HC_REPLAY")) {
                        if (T!=4096 || !m.cs->is_in_order() || m.xn16_lo || wd->ne0!=D || wd->ne1!=LR)
                            throw std::runtime_error("HC shape");
                        const bool sample=l==0 && half==0 && t0==0;
                        std::vector<float> full;
                        if (sample) {
                            full.resize(T*LR);
                            m.cs->memcpy(full.data(),m.lo,T*LR*4).wait_and_throw();
                        }
                        for (int r : {0,2048})
                            if (!bf16_proj(m.gemm,wd,m.xn16+r*ldx,m.lo+r*LR,2048,sd,err,0,nullptr,ldx!=D?ldx:0))
                                return false;
                        if (sample) {
                            std::vector<float> split(T*LR);
                            std::vector<uint16_t> x(D),w(LR*D);
                            m.cs->memcpy(split.data(),m.lo,T*LR*4).wait_and_throw();
                            m.cs->memcpy(w.data(),wd->data,LR*D*2).wait_and_throw();
                            auto bf=[](uint16_t a) {
                                uint32_t bits=uint32_t(a)<<16;
                                float f;
                                std::memcpy(&f,&bits,4);
                                return double(f);
                            };
                            size_t diff=0;
                            double gap=0;
                            for (size_t i=0;i<split.size();++i) {
                                diff+=std::memcmp(&full[i],&split[i],4)!=0;
                                if (!std::isfinite(full[i]) || !std::isfinite(split[i]))
                                    throw std::runtime_error("HC nonfinite");
                                gap=std::max(gap,std::abs(double(full[i])-split[i]));
                            }
                            double peak[2]={},relative[2]={},sum[2]={};
                            for (int r : {0,1,2047,2048,2049,4095}) {
                                m.cs->memcpy(x.data(),m.xn16+r*ldx,D*2).wait_and_throw();
                                for (int j=0;j<LR;++j) {
                                    double ref=0,norm=0;
                                    for (int k=0;k<D;++k) {
                                        double term=bf(x[k])*bf(w[j*D+k]);
                                        ref+=term;
                                        norm+=std::abs(term);
                                    }
                                    for (int s=0;s<2;++s) {
                                        double delta=std::abs((s?split:full)[r*LR+j]-ref);
                                        if (!std::isfinite(delta) || !std::isfinite(norm))
                                            throw std::runtime_error("HC reference");
                                        peak[s]=std::max(peak[s],delta);
                                        sum[s]+=delta;
                                        relative[s]=std::max(relative[s],delta/std::max(norm,1e-30));
                                    }
                                }
                            }
                            std::fprintf(stderr,"ROWORACLE %lld %lld %lld %zu %.12g %.12g %.12g %.12g %.12g %.12g %.12g\n",
                                (long long)D,(long long)ldx,(long long)LR,diff,gap,peak[0],peak[1],sum[0]/(6*LR),sum[1]/(6*LR),relative[0],relative[1]);
                            if (relative[0]>1e-6 || relative[1]>1e-6) throw std::runtime_error("HC reference error");
                        }
                    }""",True)
    insert("route(m.logits,",r"""
                        if (std::getenv("STRATA_ROW_HC_REPLAY")) {
                            if (T!=4096 || m.mixed_bf_lo || wr->ne0!=N || wr->ne1!=NE)
                                throw std::runtime_error("router shape");
                            auto* selected=m.lm.ids_bank+t0*K;
                            std::vector<float> full;
                            std::vector<int32_t> old;
                            if (l==0) {
                                full.resize(T*NE);
                                old.resize(T*K);
                                m.cs->memcpy(full.data(),m.logits,T*NE*4).wait_and_throw();
                                m.cs->memcpy(old.data(),selected,T*K*4).wait_and_throw();
                            }
                            for (int r : {0,2048})
                                if (!bf16_proj(m.gemm,wr,m.mixed_bf+r*N,m.logits+r*NE,2048,
                                               v.name("ffn_gate_inp.weight"),err)) return false;
                            route(m.logits,selected,m.lm.w_bank+t0*K,T,m.g->n_expert,m.cs);
                            if (l==0) {
                                std::vector<float> split(T*NE);
                                std::vector<int32_t> cur(T*K);
                                std::vector<uint16_t> x(N),w(NE*N);
                                m.cs->memcpy(split.data(),m.logits,T*NE*4).wait_and_throw();
                                m.cs->memcpy(cur.data(),selected,T*K*4).wait_and_throw();
                                m.cs->memcpy(w.data(),wr->data,NE*N*2).wait_and_throw();
                                auto bf=[](uint16_t a) {
                                    uint32_t bits=uint32_t(a)<<16;
                                    float f;
                                    std::memcpy(&f,&bits,4);
                                    return double(f);
                                };
                                int order=0,sets=0,checked=0,mask=0;
                                int wrong[2]={},rank[2]={};
                                double gap=0,peak[2]={},rel[2]={};
                                for (int r=0;r<T;++r) {
                                    auto* a=old.data()+r*K;
                                    auto* b=cur.data()+r*K;
                                    for (int j=0;j<NE;++j) {
                                        const int i=r*NE+j;
                                        if (!std::isfinite(full[i]) || !std::isfinite(split[i]))
                                            throw std::runtime_error("router finite");
                                        gap=std::max(gap,std::abs(double(full[i])-split[i]));
                                    }
                                    const bool changed=!std::equal(a,a+K,b);
                                    if (!changed && r!=0 && r!=2047 && r!=2048 && r!=4095) continue;
                                    ++checked;
                                    if (changed) {
                                        mask|=1<<(r/2048);
                                        if (std::is_permutation(a,a+K,b)) ++order;
                                        else ++sets;
                                    }
                                    m.cs->memcpy(x.data(),m.mixed_bf+r*N,N*2).wait_and_throw();
                                    double ref[NE];
                                    int ids[NE];
                                    for (int j=0;j<NE;++j) {
                                        ids[j]=j;
                                        ref[j]=0;
                                        double norm=0;
                                        for (int k=0;k<N;++k) {
                                            const double p=bf(x[k])*bf(w[j*N+k]);
                                            ref[j]+=p;
                                            norm+=std::abs(p);
                                        }
                                        if (!std::isfinite(norm)) throw std::runtime_error("router norm");
                                        for (int s=0;s<2;++s) {
                                            const double d=std::abs((s?split:full)[r*NE+j]-ref[j]);
                                            peak[s]=std::max(peak[s],d);
                                            rel[s]=std::max(rel[s],d/std::max(norm,1e-30));
                                        }
                                    }
                                    std::partial_sort(ids,ids+K,ids+NE,[&](int i,int j){
                                        return ref[i]==ref[j]?i<j:ref[i]>ref[j];
                                    });
                                    for (int s=0;s<2;++s) {
                                        auto* got=s?b:a;
                                        if (!std::equal(ids,ids+K,got)) ++rank[s];
                                        if (!std::is_permutation(ids,ids+K,got)) ++wrong[s];
                                    }
                                }
                                std::fprintf(stderr,"ROWROUTE %d %d %d %d %d %d %d %d %d %.12g %.12g %.12g %.12g %.12g\n",
                                    int(t0),mask,order,sets,checked,rank[0],rank[1],wrong[0],wrong[1],
                                    gap,peak[0],peak[1],rel[0],rel[1]);
                                if (rel[0]>1e-6 || rel[1]>1e-6) throw std::runtime_error("router error");
                            }
                        }""")
    return prefix+anchor+body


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
        attention:pv_heads.render(attention),
        PREFILL:trace_chunks(timed_prefill(cached_prefill())),
        CORE.parent/"program/generate.cpp":patch(CORE.parent/"program/generate.cpp","window_policy.hpp",[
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
            ("// DONE <generated> <prompt> <prompt ms>", "row_policy.report();\n            // DONE <generated> <prompt> <prompt ms>")]),
        layout:patch(layout,"engine_host.hpp",[
            (load,"    if (row_engine::active()) row_engine::configure(L);\n"+load)]),
        arena:patch(arena,"engine_host.hpp",[
            (path,'const std::string path = (row_engine::active() ? row_engine::root() : pack_dir) + "/experts.bin";'),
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
        compile_one(HERE/(stem+".cpp"),flags(PREFILL)+["-ffp-contract=off"])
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
