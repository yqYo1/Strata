#include "engine_host.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "../../../include/strata/sycl/qwen4_row_decode.hpp"
#include "arm1.hpp"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>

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

struct Batch {
    int layer;
    cpu::ExpertJobMulti* jobs;
    bool adjacent;
    std::atomic<bool> failed{false};
};

static void compute(void* data,int index) noexcept {
    auto& b=*static_cast<Batch*>(data);
    auto& j=b.jobs[index];
    try {
        decode::Workspace w;
        std::span<const uint8_t> blob(j.blob,Layout::stride(b.layer));
        int i=0;
        for(;i+1<j.nt;i+=2) {
            float x[4096], y[4096];
            for(int t=0;t<2;++t) std::memcpy(x+t*2048,j.nact[i+t],2048*sizeof(float));
            if(b.adjacent && b.layer>=5) {
                arm1::Workspace paired;
                arm1::Input<2> input;
                arm1::prepare(input,b.layer,rotations,x,paired);
                arm1::prepared_expert(blob,b.layer,rotations,input,y,paired);
            } else {
                decode::Input<2> input;
                decode::prepare(input,b.layer,rotations,x,w);
                decode::prepared_expert(blob,b.layer,rotations,input,y,w);
            }
            for(int t=0;t<2;++t) std::memcpy(j.out[i+t],y+t*2048,2048*sizeof(float));
        }
        if(i<j.nt) decode::expert<1>(blob,b.layer,rotations,
            {static_cast<const float*>(j.nact[i]),2048},{j.out[i],2048},w);
    } catch(...) { b.failed.store(true); }
}

bool serve(cpu::ExpertPool& pool,int layer,cpu::ExpertJobMulti* jobs,int count) {
    if(layer<0 || layer>=40 || count<1 || count>64) return false;
    for(int i=0;i<count;++i) {
        const auto& j=jobs[i];
        if(!j.blob || j.nt<1 || j.nt>8) return false;
        for(int t=0;t<j.nt;++t) if(!j.nact[t] || !j.out[t]) return false;
    }
    static const bool adjacent=[] {
        auto mode=std::getenv("STRATA_ROW_ADJACENT");
        return mode && std::string(mode)=="1";
    }();
    Batch batch{layer,jobs,adjacent};
    static std::atomic<bool> paired{false};
    if(layer>=5 && !paired.load()) {
        for(int i=0;i<count;++i) if(jobs[i].nt>=2 && !paired.exchange(true))
            std::fprintf(stderr,"ROWPAIR adjacent=%d layer=%d\n",int(adjacent),layer);
    }
    pool.run_range(count,compute,&batch);
    static std::atomic<bool> seen{false};
    if(!seen.exchange(true)) std::fprintf(stderr,"ROWCPU layer=%d jobs=%d\n",layer,count);
    return !batch.failed.load();
}
}
