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
    anchor="auto row_trial = row_prefill_trial::open(*cs, m.row_resident, n, L, N, K, NEr);"
    check(text.count(anchor)==1,"prefill cache boundary")
    return text.replace(anchor,anchor+"""
    if (std::getenv("STRATA_ROW_PREFILL_CACHE")) {
        if (!row_trial || !m.cache || !m.host_res || m.cache->slots()!=2488)
            throw std::runtime_error("row cache geometry");
        // host_res excludes the active tail loan. Check the inverse mapping
        // independently before handing immutable pointers to the prompt.
        const uint8_t* kept[40*256]{};
        for (int i=0;i<40*256;++i) {
            int slot=m.host_res[i];
            if (slot<0) continue;
            if (slot>=2488-1063 || m.cache->slot_of(i/256,i%256)!=slot ||
                m.cache->slot_room(slot)<size_t(i/256<5?1677312:1939456))
                throw std::runtime_error("row slot identity or extent");
            kept[i]=m.cache->device_slot(slot);
        }
        row_prefill_trial::bind_cache(*row_trial,kept);
    }""")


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
        PREFILL:timed_prefill(cached_prefill()),
        CORE.parent/"program/generate.cpp":patch(CORE.parent/"program/generate.cpp","window_policy.hpp",[
            ("const DecSnap ds0 = dec_snap();", """const DecSnap ds0 = dec_snap();
            struct RowWindow {
                int width;
                int64_t emitted;
                double elapsed, verify, commit, draft;
                DecSnap counters;
            };
            const bool row_windows = dec_timing && std::getenv("STRATA_ROW_WINDOWS");
            std::vector<RowWindow> row_samples;
            if (row_windows) row_samples.reserve(4096);"""),
            ('                if (eos) { finish = "stop"; break; }\n                if (stop_req.load())',
             """                if (row_windows) {
                    row_samples.push_back({int(T), produced_n,
                        std::chrono::duration<double,std::milli>(Clock::now()-d0).count(),
                        dt_run,dt_commit,dt_draft,dec_snap()});
                }
                if (eos) { finish = "stop"; break; }
                if (stop_req.load())"""),
            ("if (dec_timing && dec_windows > 0) {",r"""if (row_windows) {
                if (row_samples.size()!=size_t(dec_windows) || dec_windows>4096)
                    throw std::runtime_error("unexpected decode samples");
                for (const auto& w:row_samples) {
                    const auto& v=w.counters;
                    std::fprintf(stderr,"ROWWIN %d %lld %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %lld %lld %lld\n",
                        w.width,(long long)w.emitted,w.elapsed,w.verify,w.commit,w.draft,
                        v.wait-ds0.wait,v.pool-ds0.pool,v.host-ds0.host,v.run-ds0.run,
                        (long long)(v.misses-ds0.misses),(long long)(v.entries-ds0.entries),
                        (long long)(v.hits-ds0.hits));
                }
            }
            if (dec_timing && dec_windows > 0) {"""),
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
