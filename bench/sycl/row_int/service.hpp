// CPU component only. Compare the retained G25 AVX2 pool and the row-v1
// scheduler on the same captured host misses, including activation prep.
#include "strata/kernels/cpu/pool.hpp"
#include <memory>
#include <sstream>

namespace native = strata::kernels::cpu;
using Clock=std::chrono::steady_clock;

struct NativeLayer {
    native::NativeFmt fmt;
    std::array<std::vector<uint8_t>,256> data;
};

static std::vector<NativeLayer> native_weights(fs::path root,const std::vector<Frame>& frames) {
    std::ifstream index(root/"pack/native_experts.txt");
    std::ifstream trunk(root/"trunk40.gguf",std::ios::binary);
    std::string line;
    std::getline(index,line);
    std::vector<NativeLayer> layers(40);
    for(int l=0;l<40;++l) {
        require(bool(std::getline(index,line)));
        std::istringstream row(line);
        int id,gu,down;
        size_t cache,stride,offsets[3];
        require(bool(row>>id>>gu>>down>>cache>>stride>>offsets[0]>>offsets[1]>>offsets[2]));
        auto& layer=layers[l];
        auto& fmt=layer.fmt;
        std::string err;
        require(id==l && native::native_fmt(gu,down,width,512,fmt,err));
        fmt.layer=l;
        require(fmt.bytes==stride && fmt.act_bytes<=native::kNativeActBytes &&
                fmt.h_bytes<=native::kNativeHBytes && fmt.down_off==2*fmt.up_off);
        for(auto& f:frames) if(f.layer==l)
            for(int j=0;j<f.batch*8;++j) {
                int e=f.ids[j];
                if(f.res[e]<0) layer.data[e].resize(stride);
            }
        // Materialize only selected records in the native contiguous layout.
        for(int p=0;p<3;++p) {
            size_t bytes=p==2 ? stride-fmt.down_off : fmt.up_off;
            for(int e=0;e<256;++e) if(!layer.data[e].empty()) {
                trunk.seekg(offsets[p]+e*bytes);
                auto dst=layer.data[e].data()+p*fmt.up_off;
                require(trunk.read(reinterpret_cast<char*>(dst),bytes).good());
            }
        }
    }
    return layers;
}

static void native_frame(const NativeLayer& layer, Frame& f, native::ExpertPool* pool) {
    alignas(64) uint8_t act[8][native::kNativeActBytes];
    const auto& fmt=layer.fmt;
    for(int t=0;t<f.batch;++t) native::native_quant_act(fmt,f.x.data()+t*width,act[t]);
    native::ExpertJobMulti jobs[64];
    int map[256]{},count=0;
    for(int j=0;j<f.batch*8;++j) {
        int e=f.ids[j];
        if(f.res[e]>=0) continue;
        if(!map[e]) map[e]=++count;
        auto& job=jobs[map[e]-1];
        job.blob=layer.data[e].data();
        job.nact[job.nt]=act[j/8];
        job.out[job.nt++]=f.actual.data()+j*width;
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

static void pin(int id) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(id,&mask);
    require(!pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask));
}

// Slice only complete 16-output tiles. Each stripe retains the full K
// reduction, so neither the arithmetic order nor rounding points change.
template<int rows>
static void stripe(Bytes record,Floats signs,Frame& f,const Job& job,decode::Workspace& w,
                   float* hidden,bool down,int first,int n) {
    auto slice=[&](int part) {
        auto p=Layout::projection(record,f.layer,part);
        require(first%16==0 && n%16==0 && first+n<=p.n);
        p.low+=first*p.k/8;
        if(p.high) p.high+=first*p.k/16;
        p.tags+=first*p.k/32;
        p.unit+=first;
        p.n=n;
        return p;
    };
    int k=down?512:width;
    auto sign=signs.data()+f.layer*(width+512)+(down?width:0);
    for(int r=0;r<rows;++r) {
        int slot=job.slot[r];
        auto x=down?hidden+slot*512:f.x.data()+slot/8*width;
        decode::decode_prepare(k,x,sign,float(1./std::sqrt(double(k))),w.rotated,w.a+r*k,w.step+r);
    }
    if(down) {
        alignas(64) float output[rows*width];
        decode::project_rows<rows>(slice(2),w,output,w.a,w.step);
        for(int r=0;r<rows;++r)
            std::memcpy(f.actual.data()+job.slot[r]*width+first,output+r*n,n*sizeof(float));
    } else {
        decode::project_rows<rows>(slice(0),w,w.gate,w.a,w.step);
        decode::project_rows<rows>(slice(1),w,w.up,w.a,w.step);
        for(float g:std::span(w.gate,rows*n)) require(std::abs(g)<80.f);
        for(int r=0;r<rows;++r)
            decode::decode_handoff(n,w.gate+r*n,w.up+r*n,hidden+job.slot[r]*512+first);
    }
}

// Six fixed participants, no dropping. The last arrival acquires
// all prior publishes via the RMW chain and releases the next epoch.
// No participant can finish the next round until all six re-enter.
struct SpinBarrier {
    alignas(64) std::atomic<unsigned> arrived{0};
    alignas(64) std::atomic<unsigned> epoch{0};
    void arrive_and_wait() {
        unsigned before=epoch.load(std::memory_order_relaxed);
        if(arrived.fetch_add(1,std::memory_order_acq_rel)==5) {
            arrived.store(0,std::memory_order_relaxed);
            epoch.store(before+1,std::memory_order_release);
        } else {
            while(epoch.load(std::memory_order_acquire)==before) _mm_pause();
        }
    }
};

static double row_sweep(Bytes file,Floats signs,std::vector<Frame>& frames,int mode) {
    alignas(64) float hidden[64*512];
    std::barrier sync(6);
    SpinBarrier spin;
    auto wait=[&] {
        if(mode>2) spin.arrive_and_wait();
        else sync.arrive_and_wait();
    };
    std::vector<std::thread> workers;
    std::atomic<int> cursor;
    Job jobs[64];
    int length=0;
    auto drain=[&](Frame& f,decode::Workspace& work,int id) {
        if(mode==2 || mode==4) {
            for(bool down:{false,true}) {
                if(down) wait(); // all hidden slices now readable
                int tiles=(down?width:512)/16;
                for(int j=0;j<length;++j) {
                    const auto& job=jobs[j];
                    auto cut=[&](int worker) {
                        int pos=length*tiles*worker/6-j*tiles;
                        return std::clamp(pos,0,tiles);
                    };
                    int first=cut(id),last=cut(id+1);
                    if(first==last) continue;
                    auto record=Layout::expert(file,f.layer,job.expert);
                    auto fn=job.count==2 ? stripe<2> : stripe<1>;
                    fn(record,signs,f,job,work,hidden,down,16*first,16*(last-first));
                }
            }
            return;
        }
        for(;;) {
            int j=cursor.fetch_add(1,std::memory_order_relaxed);
            if(j>=length) break;
            const auto& job=jobs[j];
            auto record=Layout::expert(file,f.layer,job.expert);
            if(job.count==2) serve<2>(record,signs,f,job,work);
            else decode::expert<1>(record,f.layer,signs,
                std::span(f.x).subspan(job.slot[0]/8*width,width),
                std::span(f.actual).subspan(job.slot[0]*width,width),work);
        }
    };
    for(int id=1;id<=5;++id) workers.emplace_back([&,id] {
        pin(id);
        decode::Workspace work;
        for(auto& f:frames) {
            wait();
            drain(f,work,id);
            wait();
        }
    });
    pin(0);
    decode::Workspace work;
    int count=0;
    auto begin=Clock::now();
    for(auto& f:frames) {
        length=schedule(f,1,jobs);
        count+=length;
        cursor.store(0,std::memory_order_relaxed);
        wait();
        drain(f,work,0);
        wait();
    }
    double ms=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
    for(auto& t:workers) t.join();
    require(count==5210);
    return ms;
}

static void compare_service(Bytes file,Floats signs,std::vector<Frame>& frames,fs::path root,bool reverse) {
    auto layers=native_weights(root,frames);
    std::vector<std::vector<float>> reference;
    for(auto& f:frames) {
        std::fill(f.actual.begin(),f.actual.end(),-12345.f);
        native_frame(layers[f.layer],f,nullptr);
        for(int j=0;j<f.batch*8;++j) for(int i=0;i<width;++i) {
            float v=f.actual[j*width+i];
            require(std::isfinite(v) && ((v==-12345.f)==(f.res[f.ids[j]]>=0)));
        }
        reference.push_back(f.actual);
    }
    cpu_set_t allowed;
    require(!pthread_getaffinity_np(pthread_self(),sizeof(allowed),&allowed));
    for(int s=0;s<25;++s) {
        int mode=std::min(s%10,9-s%10);
        if(reverse) mode=4-mode;
        for(auto& f:frames) std::fill(f.actual.begin(),f.actual.end(),-12345.f);
        double ms;
        if(mode) ms=row_sweep(file,signs,frames,mode);
        else {
            auto pool=std::make_unique<native::ExpertPool>(5,true,true);
            require(pool->workers()==5 && pool->host_works() && pool->worker_cores().size()>=5);
            auto cpus=pool->worker_cores();
            std::sort(cpus.begin(),cpus.begin()+5);
            for(int i=0;i<5;++i) require(cpus[i]==i+1);
            pin(0);
            auto begin=Clock::now();
            for(auto& f:frames) native_frame(layers[f.layer],f,pool.get());
            ms=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        }
        require(!pthread_setaffinity_np(pthread_self(),sizeof(allowed),&allowed));
        for(size_t i=0;i<frames.size();++i) {
            auto& f=frames[i];
            auto& ref=mode?f.expected:reference[i];
            if(std::memcmp(f.actual.data(),ref.data(),ref.size()*sizeof(float))) {
                for(size_t j=0;j<ref.size();++j) if(std::memcmp(&f.actual[j],&ref[j],4)) {
                    std::fprintf(stderr,"arm %d frame %zu index %zu %a vs %a\n",mode,i,j,f.actual[j],ref[j]);
                    std::abort();
                }
            }
        }
        if(s>=5) std::printf("service %d %.5f\n",mode,ms);
    }
}
