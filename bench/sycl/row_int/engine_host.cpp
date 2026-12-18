#include "engine_host.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "../../../include/strata/sycl/qwen4_row_decode.hpp"
#include <atomic>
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
        return (*v>='0' && *v<='3' && !v[1]) ? *v-'0' : -1;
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
    if(!mode) pool.run_range(count,whole,&batch);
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
