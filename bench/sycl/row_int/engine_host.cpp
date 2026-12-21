#include "engine_host.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "../../../include/strata/sycl/qwen4_row_decode.hpp"
#include <atomic>
#include <chrono>
#include <immintrin.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>

namespace row_engine {
using namespace strata::sycl_backend::qwen4_row;
bool active() {
    static const bool enabled=[] {
        auto mode=std::getenv("STRATA_ROW_SWEEP");
        if(!mode || (std::string(mode)!="0" && std::string(mode)!="5"))
            throw std::runtime_error("row trial mode");
        return *mode=='5';
    }();
    return enabled;
}

// One serial verifier on this private path. Only store while the host
// owns the plan. Defer file I/O until after DONE has been flushed.
static constexpr size_t route_capacity=1u<<21;
static uint32_t routes[route_capacity];
static size_t used=0;
static const char* route_path() {
    static const char* path=std::getenv("STRATA_ROW_ROUTE_FILE");
    return path;
}

void decode_routes(int layer,int n,const int32_t* ids,const int32_t* kind,const int32_t* slots) {
    if(!route_path()) return;
    if(!slots || n<8 || n>64 || n%8 || layer<0 || layer>=40) std::abort();
    if(!used) {
        if(layer) std::abort();
        std::memcpy(routes,slots,40*256*sizeof(int32_t));
        used=40*256;
    }
    if(used+1+n>route_capacity) std::abort();
    routes[used++]=layer*256+n;
    for(int i=0;i<n;++i) {
        if(unsigned(ids[i])>=256 || (kind[i]!=0 && kind[i]!=-1)) std::abort();
        const auto slot=slots[layer*256+ids[i]];
        if(slot>=65535 || (slot>=0)!=(kind[i]==0)) std::abort();
        routes[used++]=unsigned(ids[i]) | (slot>=0 ? (unsigned(slot)+1)<<8 : 0);
    }
}

void finish_decode_routes() {
    if(!route_path()) return;
    auto f=std::fopen(route_path(),"wbx");
    if(!f || !used || std::fwrite(routes,sizeof(uint32_t),used,f)!=used || std::fclose(f))
        std::abort();
    used=0;
}

std::string root() {
    auto path=std::getenv("STRATA_ROW_OVERLAY");
    if(!path || !*path) throw std::runtime_error("row trial path");
    return path;
}

static std::array<float,Layout::sign_count> rotations;
const float* signs() { return rotations.data(); }

void configure(cpu::ExpertLayout& lay) {
    if(!lay.native || lay.n_layers!=40 || lay.n_expert!=256 || lay.fmt.size()!=40 ||
       lay.bytes.size()!=40 || lay.offset.size()!=40)
        throw std::runtime_error("row trial layout");
    std::ifstream header(root()+"/native_experts.txt"), s(root()+"/row-signs.bin",std::ios::binary);
    if(!s.read(reinterpret_cast<char*>(rotations.data()),sizeof(rotations)) || s.peek()!=EOF)
        throw std::runtime_error("row trial signs");
    Layout::validate(header,std::filesystem::file_size(root()+"/experts.bin"),rotations);
    lay.gguf_off.clear();
    lay.gguf_file.clear();
    lay.total=Layout::total_bytes;
    lay.max_blob=Layout::stride(39);
    for(int l=0;l<40;++l) {
        auto& f=lay.fmt[l];
        if(f.n_embd!=2048 || f.n_ff!=512 || f.had_gu || f.had_d)
            throw std::runtime_error("row trial expert shape");
        lay.bytes[l]=f.bytes=Layout::stride(l);
        lay.offset[l]=Layout::offset(l);
    }
}

struct Task {
    int job, first, end;
    int length() const { return end-first; }
};
struct Batch {
    int layer;
    cpu::ExpertJobMulti* jobs;
    std::atomic<bool> failed{false};
    Task tasks[64];
};

static void rows(Batch& b,Task task) noexcept {
    auto& j=b.jobs[task.job];
    try {
        decode::Workspace w;
        std::span<const uint8_t> blob(j.blob,Layout::stride(b.layer));
        int i=task.first;
        for(;i+1<task.end;i+=2) {
            float x[4096], y[4096];
            for(int t=0;t<2;++t) std::memcpy(x+t*2048,j.nact[i+t],2048*sizeof(float));
            decode::Input<2> input;
            decode::prepare(input,b.layer,rotations,x,w);
            decode::prepared_expert(blob,b.layer,rotations,input,y,w);
            for(int t=0;t<2;++t) std::memcpy(j.out[i+t],y+t*2048,2048*sizeof(float));
        }
        if(i<task.end) decode::expert<1>(blob,b.layer,rotations,
            {static_cast<const float*>(j.nact[i]),2048},{j.out[i],2048},w);
    } catch(...) { b.failed.store(true); }
}

static void whole(void* data,int i) noexcept {
    auto& b=*static_cast<Batch*>(data);
    rows(b,{i,0,b.jobs[i].nt});
}

static void scheduled(void* data,int i) noexcept {
    auto& b=*static_cast<Batch*>(data);
    rows(b,b.tasks[i]);
}

// Each projection stores complete 16-output tiles. Keep the original K
// order and both rows of a token pair together in every tile.
struct Columns {
    Batch& batch;
    int slices;
    alignas(64) float hidden[3][8][512];
    Columns(Batch& b,int n):batch(b),slices(n) {}
};

static Projection slice(Projection p,int index,int slices,int& first) {
    const int tiles=p.n/16;
    const int start=tiles*index/slices;
    const int blocks=start*(p.k/32);
    first=start*16;
    p.n=16*(tiles*(index+1)/slices-start);
    p.low+=64*blocks;
    if(p.high) p.high+=32*blocks;
    p.tags+=16*blocks;
    p.unit+=first;
    return p;
}

template<int N,bool Down>
static void columns(Columns& group,int job,int index,int t,decode::Workspace& w) {
    const int layer=group.batch.layer;
    auto& j=group.batch.jobs[job];
    const std::span<const uint8_t> blob(j.blob,Layout::stride(layer));
    const float* sign=rotations.data()+layer*(2048+512);
    int first;
    if constexpr(!Down) {
        auto gate=slice(Layout::projection(blob,layer,0),index,group.slices,first);
        auto up=slice(Layout::projection(blob,layer,1),index,group.slices,first);
        for(int r=0;r<N;++r)
            decode::decode_prepare(2048,static_cast<const float*>(j.nact[t+r]),sign,
                float(1./std::sqrt(2048.)),w.rotated,w.a+r*2048,&w.step[r]);
        decode::project_rows<N>(gate,w,w.gate,w.a,w.step);
        decode::project_rows<N>(up,w,w.up,w.a,w.step);
        for(int i=0;i<N*gate.n;++i)
            if(!std::isfinite(w.gate[i])) throw std::range_error("row column gate");
        for(int r=0;r<N;++r)
            decode::decode_handoff(gate.n,w.gate+r*gate.n,w.up+r*gate.n,group.hidden[job][t+r]+first);
    } else {
        auto down=slice(Layout::projection(blob,layer,2),index,group.slices,first);
        for(int r=0;r<N;++r)
            decode::decode_prepare(512,group.hidden[job][t+r],sign+2048,
                float(1./std::sqrt(512.)),w.rotated,w.a+r*512,&w.step[r]);
        float result[N*2048];
        decode::project_rows<N>(down,w,result,w.a,w.step);
        for(int r=0;r<N;++r)
            std::memcpy(j.out[t+r]+first,result+r*down.n,down.n*sizeof(float));
    }
}

template<bool Down>
static void column_worker(void* data,int i) noexcept {
    auto& g=*static_cast<Columns*>(data);
    const int job=i/g.slices, index=i%g.slices;
    try {
        decode::Workspace w;
        const int n=g.batch.jobs[job].nt;
        int t=0;
        for(;t+1<n;t+=2) columns<2,Down>(g,job,index,t,w);
        if(t<n) columns<1,Down>(g,job,index,t,w);
    } catch(...) { g.batch.failed.store(true); }
}

struct DecodeStages {
    Columns& group;
    std::atomic<int> completed[3]{};
    std::atomic<int> order[3]{};
};

template<bool ByCompletion>
static void decode_stage(void* data,int task) noexcept {
    auto& stages=*static_cast<DecodeStages*>(data);
    auto& g=stages.group;
    const int i=task%6;
    auto& ready=stages.completed[i/g.slices];
    if(task<6) {
        column_worker<false>(&g,i);
        // Chain every hidden slice and failure flag through the last RMW.
        const int finished=ready.fetch_add(1,std::memory_order_acq_rel)+1;
        if constexpr(ByCompletion) {
            if(finished==g.slices) {
                // Only the last producer publishes. Claim and publish in
                // one operation so a descheduled thread leaves no hole.
                for(auto& slot:stages.order) {
                    int empty=0;
                    if(slot.compare_exchange_strong(empty,1+i/g.slices,
                            std::memory_order_release,std::memory_order_relaxed)) return;
                }
                g.batch.failed.store(true);
            }
        }
        return;
    }
    // The pool claims tasks in increasing order. All producers have been
    // claimed before any consumer waits, even with a single drainer.
    unsigned spins=0;
    using Clock=std::chrono::steady_clock;
    Clock::time_point start{};
    int target=i;
    for(;;) {
        if constexpr(ByCompletion) {
            const int entry=stages.order[i/g.slices].load(std::memory_order_acquire);
            if(entry) {
                target=(entry-1)*g.slices+i%g.slices;
                break;
            }
        } else if(ready.load(std::memory_order_acquire)==g.slices) break;
        _mm_pause();
        if(++spins%1024) continue;
        if(g.batch.failed.load()) return;
        if(spins==1024) start=Clock::now();
        else if(Clock::now()-start>std::chrono::seconds(2)) {
            g.batch.failed.store(true);
            return;
        }
    }
    if(!g.batch.failed.load()) column_worker<true>(&g,target);
}

static void split_columns(cpu::ExpertPool& pool,Batch& batch,int count,bool audit) {
    // Both stages must finish before the doorbell advances.
    Columns group{batch,6/count};
    if(audit) {
        std::memset(group.hidden,255,sizeof(group.hidden));
        for(int i=0;i<count;++i)
            for(int t=0;t<batch.jobs[i].nt;++t)
                std::memset(batch.jobs[i].out[t],255,2048*sizeof(float));
    }
    static const char* staged=std::getenv("STRATA_ROW_STAGED");
    if(staged) {
        DecodeStages stages{group};
        if((staged[0]!='1' && staged[0]!='2') || staged[1]) { batch.failed.store(true); return; }
        if(count>1 && staged[0]=='2') pool.run_range(12,decode_stage<true>,&stages);
        else pool.run_range(12,decode_stage<false>,&stages);
        if(audit && count>1 && staged[0]=='2') {
            unsigned seen=0;
            bool changed=false;
            for(int i=0;i<count;++i) {
                const int entry=stages.order[i].load();
                if(entry<1 || entry>count) { batch.failed.store(true); return; }
                seen|=1u<<(entry-1);
                changed|=entry!=i+1;
            }
            if(seen!=(1u<<count)-1) batch.failed.store(true);
            std::fprintf(stderr,"ROWORDER %d %d\n",count,int(changed));
        }
        return;
    }
    pool.run_range(6,column_worker<false>,&group);
    if(!batch.failed.load()) pool.run_range(6,column_worker<true>,&group);
}

static bool compare(cpu::ExpertPool& pool,Batch& b,int count,int tasks) {
    // Replay before the doorbell publishes this layer. The reference uses
    // disjoint storage and the same input and blob pointers as the workers.
    struct Replay {
        cpu::ExpertJobMulti jobs[64];
        alignas(64) float out[64][2048];
    };
    static thread_local auto storage=std::make_unique<Replay>();
    auto& ref=*storage;
    int n=0;
    unsigned covered[64]={};
    for(int i=0;i<tasks;++i) {
        auto t=b.tasks[i];
        if(t.job<0 || t.job>=count || t.first<0 || t.first%2 ||
           t.first>=t.end || t.end>b.jobs[t.job].nt) return false;
        unsigned mask=((1u<<t.length())-1)<<t.first;
        if(covered[t.job]&mask) return false;
        covered[t.job]|=mask;
    }
    for(int i=0;i<count;++i) {
        const auto& j=b.jobs[i];
        if(covered[i]!=(1u<<j.nt)-1) return false;
        auto& r=ref.jobs[i];
        r.nt=j.nt;
        r.blob=j.blob;
        for(int t=0;t<j.nt;++t) {
            r.nact[t]=j.nact[t];
            r.out[t]=ref.out[n++];
        }
    }
    Batch reference{b.layer,ref.jobs};
    pool.run_range(count,whole,&reference);
    if(reference.failed.load()) return false;
    for(int i=0;i<count;++i)
        for(int t=0;t<b.jobs[i].nt;++t)
            if(std::memcmp(b.jobs[i].out[t],ref.jobs[i].out[t],2048*sizeof(float))) return false;
    std::fprintf(stderr,"ROWPOOL %d %d %d\n",count,tasks,n);
    return true;
}

bool serve(cpu::ExpertPool& pool,int layer,cpu::ExpertJobMulti* jobs,int count) {
    if(layer<0 || layer>=40 || count<1 || count>64) return false;
    static const int mode=[] {
        const char* v=std::getenv("STRATA_ROW_POOL");
        if(!v) return 0;
        return (*v>='0' && *v<='4' && !v[1]) ? *v-'0' : -1;
    }();
    static const bool audit=std::getenv("STRATA_ROW_POOL_CHECK")!=nullptr;
    if(mode<0 || (!mode && audit)) return false;
    int entries=0;
    for(int i=0;i<count;++i) {
        const auto& j=jobs[i];
        if(!j.blob || j.nt<1 || j.nt>8) return false;
        entries+=j.nt;
        if(entries>64) return false;
        for(int t=0;t<j.nt;++t) if(!j.nact[t] || !j.out[t]) return false;
    }
    Batch batch;
    batch.layer=layer;
    batch.jobs=jobs;
    if(mode==4) {
        if(count<=3) split_columns(pool,batch,count,audit);
        else pool.run_range(count,whole,&batch);
        if(audit && !batch.failed.load()) {
            for(int i=0;i<count;++i) batch.tasks[i]={i,0,jobs[i].nt};
            if(!compare(pool,batch,count,count)) return false;
        }
    } else if(!mode) pool.run_range(count,whole,&batch);
    else {
        int tasks=0;
        for(int i=0;i<count;++i) {
            const int n=jobs[i].nt, step=(mode&1)?2:n;
            for(int first=0;first<n;first+=step) {
                Task t{i,first,first+step<n?first+step:n};
                int at=tasks++;
                if(mode&2) {
                    while(at && batch.tasks[at-1].length()<t.length()) {
                        batch.tasks[at]=batch.tasks[at-1];
                        --at;
                    }
                }
                batch.tasks[at]=t;
            }
        }
        pool.run_range(tasks,scheduled,&batch);
        if(audit && !batch.failed.load() && !compare(pool,batch,count,tasks)) return false;
    }
    static std::atomic<bool> seen{false};
    if(!seen.exchange(true)) std::fprintf(stderr,"ROWCPU layer=%d jobs=%d\n",layer,count);
    return !batch.failed.load();
}
}
