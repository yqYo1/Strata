#include "../../../include/strata/sycl/qwen4_row_device.hpp"
#include <cstring>
#include <vector>
#include <cstdio>
#include <chrono>
using namespace strata::sycl_backend::qwen4_row;

struct Device {
    sycl::queue q;
    std::vector<void*> buffers;
    uint8_t* records;
    float *signs,*input,*output;
    decode::Scratch mem;
    unsigned long long* ptr;
    int *start,*counts,*dst,*tok;

    template<class T> T* allocate(int count) {
        auto p=sycl::aligned_alloc_device<T>(64,count,q);
        if(!p) throw std::bad_alloc();
        buffers.push_back(p);
        return p;
    }
    Device():q(sycl::gpu_selector_v,[](sycl::exception_list list) {
        for(auto& e:list) std::rethrow_exception(e);
    },sycl::property::queue::in_order{}) {
        if(q.get_backend()!=sycl::backend::ext_oneapi_level_zero ||
           q.get_device().get_info<sycl::info::device::name>().find("B570")==std::string::npos)
            throw std::runtime_error("unexpected device");
        records=allocate<uint8_t>(128*Layout::stride(5));
        signs=allocate<float>(Layout::sign_count);
        input=allocate<float>(8*2048);
        output=allocate<float>(66*2048);
        mem={allocate<decode::Packed<2048>>(8),allocate<decode::Hidden>(64)};
        ptr=allocate<unsigned long long>(64);
        start=allocate<int>(65); counts=allocate<int>(2);
        dst=allocate<int>(64); tok=allocate<int>(64);
    }
    ~Device() {
        q.wait();
        for(auto p:buffers) sycl::free(p,q);
    }
};

void validate_gpu(int layer,int batch,int groups,int split,const uint8_t* const* records,
                  const int* start,const int* tok,const int* dst,const float* signs,
                  const float* input,const float* expected,const int8_t* codes,const float* steps,int order) {
    static Device d;
    auto& q=d.q;
    int count[]={split,groups-split};
    unsigned long long ptr[64]{};
    int hits=start[groups];
    for(int e=0;e<groups;++e)
        ptr[e]=reinterpret_cast<unsigned long long>(d.records+(127-2*e)*Layout::stride(5));
    q.memcpy(d.ptr,ptr,sizeof(ptr));
    q.memcpy(d.counts,count,sizeof(count));
    q.memcpy(d.start,start,(groups+1)*sizeof(int));
    if(hits) {
        q.memcpy(d.tok,tok,hits*sizeof(int));
        q.memcpy(d.dst,dst,hits*sizeof(int));
    }
    q.memcpy(d.input,input,batch*2048*sizeof(float));
    q.memcpy(d.signs,signs,Layout::sign_count*sizeof(float));
    q.fill(d.output,-12345.f,66*2048);
    q.memset(d.mem.hit,255,64*sizeof(decode::Hidden));
    q.memset(d.mem.x,255,8*sizeof(decode::Packed<2048>));
    if(order>=0) {
        // Same record pointers, tok and dst. The control repeats each pointer
        // once per hit, without copying or duplicating the underlying bytes.
        unsigned long long repeated[64]{};
        int singles[65]{};
        for(int e=0;e<groups;++e) {
            q.memcpy(reinterpret_cast<void*>(ptr[e]),records[e],Layout::stride(layer));
            for(int i=start[e];i<start[e+1];++i) {
                repeated[i]=ptr[e];
                singles[i+1]=i+1;
            }
        }
        std::vector<float> result(66*2048);
        std::printf("us %d %d %d",layer,groups,hits);
        for(int run=-2;run<8;++run) {
            bool grouped=(run&1)^(order&1);
            int n=grouped?groups:hits;
            q.memcpy(d.ptr,grouped?ptr:repeated,sizeof(ptr));
            q.memcpy(d.start,grouped?start:singles,(n+1)*sizeof(int));
            q.memcpy(d.counts,&n,sizeof(n));
            q.fill(d.output,-12345.f,66*2048);
            q.wait_and_throw();
            auto begin=std::chrono::steady_clock::now();
            for(int rep=0;rep<16;++rep)
                decode::grouped(q,layer,batch,{d.ptr,d.start,d.counts,d.dst,d.tok},
                                false,d.signs,d.input,d.mem,d.output+2048);
            q.wait_and_throw();
            auto elapsed=std::chrono::steady_clock::now()-begin;
            if(run>=0) std::printf(" %.4f",std::chrono::duration<double,std::micro>(elapsed).count()/16);
            q.memcpy(result.data(),d.output,result.size()*sizeof(float)).wait_and_throw();
            if(std::memcmp(result.data()+2048,expected,64*2048*sizeof(float)))
                throw std::runtime_error("timed result");
        }
        std::puts("");
    } else for(int stage=0;stage<2;++stage) {
        int offset=stage?split:0;
        for(int e=offset;e<offset+count[stage];++e)
            q.memcpy(reinterpret_cast<void*>(ptr[e]),records[e],Layout::stride(layer));
        decode::Plan plan{d.ptr+offset,d.start+offset,d.counts+stage,d.dst,d.tok};
        decode::grouped(q,layer,batch,plan,stage,d.signs,d.input,d.mem,d.output+2048);
        if(!stage) q.memset(d.input,255,batch*2048*sizeof(float));
    }
    std::vector<decode::Hidden> host(64);
    decode::Packed<2048> x[8];
    std::vector<float> actual(66*2048);
    q.memcpy(host.data(),d.mem.hit,64*sizeof(decode::Hidden));
    q.memcpy(x,d.mem.x,sizeof(x));
    q.memcpy(actual.data(),d.output,actual.size()*sizeof(float)).wait_and_throw();
    for(int i=0;i<batch;++i)
        if(x[i].invalid) throw std::runtime_error("invalid input");
    for(int m=0;m<hits;++m) {
        auto& mid=host[m].mid;
        if(mid.invalid || std::memcmp(steps+m,&mid.step,4) ||
           std::memcmp(codes+512*m,mid.a,512))
            throw std::runtime_error("down activation");
    }
    for(int i=0;i<66*2048;++i) {
        float ref=i>=2048 && i<65*2048?expected[i-2048]:-12345.f;
        if(std::memcmp(&actual[i],&ref,4)) {
            std::fprintf(stderr,"output L%d groups %d split %d index %d %a %a\n",
                         layer,groups,split,i,ref,actual[i]);
            throw std::runtime_error("output");
        }
    }
}
