#include <algorithm>
// CPU component only. Compare the retained G25 AVX2 pool and the row-v1
// scheduler on the same captured host misses, including activation prep.
#include "strata/kernels/cpu/pool.hpp"
#include <memory>
#include <sstream>

namespace native = strata::kernels::cpu;
constexpr int width=2048;

struct NativeLayer {
    native::NativeFmt fmt;
    std::array<std::vector<uint8_t>,256> data;
};

template<class Frame>
static std::vector<NativeLayer> native_weights(fs::path root,const std::vector<Frame>& frames) {
    std::ifstream index(root/"pack/native_experts.txt");
    std::ifstream trunk(root/"trunk40.gguf",std::ios::binary);
    std::string line;
    std::getline(index,line);
    std::vector<NativeLayer> layers(40);
    for(int l=0;l<40;++l) {
        check(bool(std::getline(index,line)));
        std::istringstream row(line);
        int id,gu,down;
        size_t cache,stride,offsets[3];
        check(bool(row>>id>>gu>>down>>cache>>stride>>offsets[0]>>offsets[1]>>offsets[2]));
        auto& layer=layers[l];
        auto& fmt=layer.fmt;
        std::string err;
        check(id==l && native::native_fmt(gu,down,width,512,fmt,err));
        fmt.layer=l;
        check(fmt.bytes==stride && fmt.act_bytes<=native::kNativeActBytes &&
                fmt.h_bytes<=native::kNativeHBytes && fmt.down_off==2*fmt.up_off);
        for(auto& f:frames) if(f.layer==l)
            for(int j=0;j<f.batch*8;++j) {
                int e=f.ids[j];
                layer.data[e].resize(stride);
            }
        // Materialize only selected records in the native contiguous layout.
        for(int p=0;p<3;++p) {
            size_t bytes=p==2 ? stride-fmt.down_off : fmt.up_off;
            for(int e=0;e<256;++e) if(!layer.data[e].empty()) {
                trunk.seekg(offsets[p]+e*bytes);
                auto dst=layer.data[e].data()+p*fmt.up_off;
                check(trunk.read(reinterpret_cast<char*>(dst),bytes).good());
            }
        }
    }
    return layers;
}

template<class Frame>
static void native_frame(const NativeLayer& layer, Frame& f, float* output, native::ExpertPool* pool) {
    alignas(64) uint8_t act[8][native::kNativeActBytes];
    const auto& fmt=layer.fmt;
    for(int t=0;t<f.batch;++t) native::native_quant_act(fmt,f.input.data()+t*width,act[t]);
    native::ExpertJobMulti jobs[64];
    int map[256]{},count=0;
    for(int j=0;j<f.batch*8;++j) {
        int e=f.ids[j];
        if(f.res[e]>=0) continue;
        if(!map[e]) map[e]=++count;
        auto& job=jobs[map[e]-1];
        job.blob=layer.data[e].data();
        job.nact[job.nt]=act[j/8];
        job.out[job.nt++]=output+j*width;
    }
    if(pool) {
        pool->run_split_multi_native(fmt,jobs,count);
        return;
    }
    // Same grouped arithmetic without the pool or row partitioning.
    for(int i=0;i<count;++i) {
        auto& j=jobs[i];
        alignas(64) float gate[8][512];
        alignas(64) uint8_t quant[8][native::kNativeHBytes];
        float* ff[8];
        const void* h[8];
        for(int t=0;t<j.nt;++t) {
            ff[t]=gate[t];
            h[t]=quant[t];
        }
        native::native_gu_rows(fmt,j.blob,j.nact,j.nt,ff,0,512);
        for(int t=0;t<j.nt;++t) native::native_quant_h(fmt,ff[t],quant[t]);
        native::native_down_rows(fmt,j.blob,h,j.nt,j.out,0,width);
    }
}

void native_upload(int,int,int,int,size_t,const uint8_t* const*,int,int);
void reset_results();
float* select_results(int);
void native_submit(int,int,bool=false);
void native_finish(int,int);
void native_read(float*);

static double process_ms() {
    timespec ts;
    check(clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&ts)==0);
    return ts.tv_sec*1000.+ts.tv_nsec*1.e-6;
}
