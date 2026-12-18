#include "../../../include/strata/sycl/qwen4_row_device.hpp"
#include <cstring>
#include <vector>
#include <cstdio>
#include <chrono>
using namespace strata::sycl_backend::qwen4_row;

struct Device {
    sycl::queue q;
    std::vector<void*> buffers;
    uint8_t *records,*mask;
    float *mapped,*weights,*shared,*parts,*merged;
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
        mask=allocate<uint8_t>(8);
        weights=allocate<float>(64);
        shared=allocate<float>(8*2048);
        parts=allocate<float>(64*2048);
        merged=allocate<float>(10*2048);
        mapped=sycl::malloc_host<float>(64*2048,q);
        if(!mapped) throw std::bad_alloc();
        buffers.push_back(mapped);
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

static Device& device() {
    static Device d;
    return d;
}

void validate_gpu(int layer,int batch,int groups,int split,const uint8_t* const* records,
                  const int* start,const int* tok,const int* dst,const float* signs,
                  const float* input,const float* expected,const int8_t* codes,const float* steps,int order) {
    auto& d=device();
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
        for(int e=0;e<groups;++e)
            q.memcpy(reinterpret_cast<void*>(ptr[e]),records[e],Layout::stride(layer));
        decode::Plan plan{d.ptr,d.start,d.counts,d.dst,d.tok};
        std::vector<float> result(66*2048);
        std::printf("us %d %d %d",layer,groups,hits);
        for(int run=-2;run<8;++run) {
            bool wide=(run&1)^(order&1);
            q.fill(d.output,-12345.f,66*2048);
            q.wait_and_throw();
            auto begin=std::chrono::steady_clock::now();
            for(int rep=0;rep<16;++rep) {
                if(wide) decode::grouped<true>(q,layer,batch,plan,false,d.signs,d.input,d.mem,d.output+2048);
                else decode::grouped<false>(q,layer,batch,plan,false,d.signs,d.input,d.mem,d.output+2048);
            }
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
        decode::grouped<true>(q,layer,batch,plan,stage,d.signs,d.input,d.mem,d.output+2048);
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

// validate_gpu has finished checking every device row and both borders.
// Preserve its sparse output, including the holes occupied by CPU rows.
void check_combine(int layer,int batch,int cpu,int order,const uint8_t* mask,
                   const float* host,const float* weights,const float* shared,const float* ref) {
    auto& d=device();
    auto& q=d.q;
    constexpr int n=2048;
    const int rows=batch*8, size=batch*n;
    std::memcpy(d.mapped,host,rows*n*sizeof(float));
    q.memcpy(d.mask,mask,batch);
    q.memcpy(d.weights,weights,rows*sizeof(float));
    q.memcpy(d.shared,shared,size*sizeof(float));
    std::vector<float> actual((batch+2)*n);
    if(order>=0) std::printf("mix %d %d",batch,cpu);
    for(int s=-2;s<(order<0?0:8);++s) {
        bool vectorized=((s+2)%4==0 || (s+2)%4==3)^(order==1);
        q.memcpy(d.parts,d.output+n,rows*n*sizeof(float));
        q.fill(d.merged,-12345.f,(batch+2)*n);
        q.wait_and_throw();
        auto start=std::chrono::steady_clock::now();
        int reps=order<0?1:64;
        for(int r=0;r<reps;++r) {
            if(vectorized) decode::combine<4>(q,batch,d.mask,d.mapped,d.parts,d.weights,d.shared,d.merged+n);
            else decode::combine<1>(q,batch,d.mask,d.mapped,d.parts,d.weights,d.shared,d.merged+n);
        }
        q.wait_and_throw();
        auto elapsed=std::chrono::steady_clock::now()-start;
        if(s>=0) std::printf(" %.4f",std::chrono::duration<double,std::micro>(elapsed).count()/reps);
        q.memcpy(actual.data(),d.merged,actual.size()*sizeof(float)).wait_and_throw();
        for(int i=0;i<(batch+2)*n;++i) {
            float expected=i>=n && i<n+size ? ref[i-n] : -12345.f;
            if(std::memcmp(&actual[i],&expected,4)) {
                std::fprintf(stderr,"merge L%d batch %d cpu %d vectorized %d index %d %a %a\n",
                             layer,batch,cpu,int(vectorized),i,expected,actual[i]);
                throw std::runtime_error("weighted sum");
            }
        }
    }
    if(order>=0) std::puts("");
}

float* concurrent_host() { return device().mapped; }

void concurrent_setup(int batch) {
    auto& d=device();
    d.q.fill(d.output,-12345.f,66*2048);
    d.q.fill(d.merged,-12345.f,(batch+2)*2048);
    d.q.wait_and_throw();
}

void concurrent_submit(int layer,int batch) {
    auto& d=device();
    decode::Plan plan{d.ptr,d.start,d.counts,d.dst,d.tok};
    decode::grouped<true>(d.q,layer,batch,plan,false,d.signs,d.input,d.mem,d.output+2048);
}

void concurrent_finish(int batch) {
    auto& d=device();
    decode::combine<4>(d.q,batch,d.mask,d.mapped,d.output+2048,d.weights,d.shared,d.merged+2048);
    d.q.wait_and_throw();
}

void concurrent_validate(int batch,const float* gpu,const float* ref) {
    auto& d=device();
    std::vector<float> slots(66*2048),merged((batch+2)*2048);
    d.q.memcpy(slots.data(),d.output,slots.size()*sizeof(float));
    d.q.memcpy(merged.data(),d.merged,merged.size()*sizeof(float)).wait_and_throw();
    if(std::memcmp(slots.data()+2048,gpu,64*2048*sizeof(float)) ||
       std::memcmp(merged.data()+2048,ref,batch*2048*sizeof(float)))
        throw std::runtime_error("concurrent decode result");
    for(int i=0;i<2048;++i)
        if(slots[i]!=-12345.f || slots[65*2048+i]!=-12345.f ||
           merged[i]!=-12345.f || merged[(batch+1)*2048+i]!=-12345.f)
            throw std::runtime_error("concurrent decode guard");
}

// Retain only records reached by the fixed placement. Upload metadata
// once as well, so the per-frame service starts from device inputs.
#include <unordered_map>
struct ResidentFrame {
    unsigned long long* ptr;
    int *start,*groups,*dst,*tok;
    float *input,*weights,*shared;
    uint8_t* mask;
};
static ResidentFrame resident[480];

void retain_frame(int frame,int layer,int batch,int groups,const uint8_t* const* records,
                  const int* start,const int* tok,const int* dst,const float* input,
                  const float* weights,const float* shared,const uint8_t* mask) {
    static std::unordered_map<const uint8_t*,uint8_t*> slots;
    auto& d=device();
    auto& q=d.q;
    auto& f=resident[frame];
    unsigned long long ptr[64]{};
    for(int i=0;i<groups;++i) {
        auto& p=slots[records[i]];
        if(!p) {
            if(slots.size()>1139) throw std::runtime_error("record count");
            p=d.allocate<uint8_t>(Layout::stride(layer));
            q.memcpy(p,records[i],Layout::stride(layer));
        }
        ptr[i]=reinterpret_cast<unsigned long long>(p);
    }
    f={d.allocate<unsigned long long>(64),d.allocate<int>(65),d.allocate<int>(1),
       d.allocate<int>(64),d.allocate<int>(64),d.allocate<float>(batch*2048),
       d.allocate<float>(batch*8),d.allocate<float>(batch*2048),d.allocate<uint8_t>(batch)};
    q.memcpy(f.ptr,ptr,sizeof(ptr));
    q.memcpy(f.start,start,(groups+1)*sizeof(int));
    q.memcpy(f.groups,&groups,sizeof(int));
    if(start[groups]) {
        q.memcpy(f.dst,dst,start[groups]*sizeof(int));
        q.memcpy(f.tok,tok,start[groups]*sizeof(int));
    }
    q.memcpy(f.input,input,batch*2048*sizeof(float));
    q.memcpy(f.weights,weights,batch*8*sizeof(float));
    q.memcpy(f.shared,shared,batch*2048*sizeof(float));
    q.memcpy(f.mask,mask,batch);
    q.wait_and_throw();
    if(frame==479) std::printf("resident %zu\n",slots.size());
}

void select_frame(int frame) {
    auto& f=resident[frame];
    auto& d=device();
    d.ptr=f.ptr;
    d.start=f.start;
    d.counts=f.groups;
    d.dst=f.dst;
    d.tok=f.tok;
    d.input=f.input;
    d.weights=f.weights;
    d.shared=f.shared;
    d.mask=f.mask;
}

#ifdef ROW_NATIVE
#include "strata/kernels/iq_kernels.hpp"
namespace strata::kernels {
void decode_combine_mixed8(const float*,const float*,const int32_t*,const int32_t*,
                           const float*,const float*,float*,int,void*);
}
struct G25Frame {
    strata::kernels::NativeExpertLayout layout;
    unsigned long long* ptr;
    int* hits;
};
static G25Frame baseline[480];
static uint8_t *native_x,*native_tmp,*cached_x;
static float *slots_out,*sums_out,*mapped_out;

void reset_results() {
    auto& d=device();
    std::fill_n(mapped_out,480*64*2048,-12345.f);
    d.q.fill(slots_out,-12345.f,480*66*2048);
    d.q.fill(sums_out,-12345.f,480*10*2048);
    d.q.wait_and_throw();
}

float* select_results(int frame) {
    auto& d=device();
    d.output=slots_out+frame*66*2048;
    d.merged=sums_out+frame*10*2048;
    d.mapped=mapped_out+frame*64*2048;
    return d.mapped;
}

void native_upload(int frame,int gu,int down,int groups,size_t bytes,
                   const uint8_t* const* records,int hits,int batch) {
    using namespace strata::kernels;
    auto& d=device();
    auto& f=baseline[frame];
    f.layout=native_expert_layout(gu,down,2048,512);
    if(f.layout.bytes!=bytes) throw std::runtime_error("G25 stride");
    if(!frame) {
        slots_out=d.allocate<float>(480*66*2048);
        sums_out=d.allocate<float>(480*10*2048);
        mapped_out=sycl::malloc_host<float>(480*64*2048,d.q);
        if(!mapped_out) throw std::bad_alloc();
        d.buffers.push_back(mapped_out);
        cached_x=d.allocate<uint8_t>(480*8*64*36);
        native_x=d.allocate<uint8_t>(8*64*36);
        native_tmp=d.allocate<uint8_t>(native_expert_scratch_bytes(64,512));
    }
    static std::unordered_map<const uint8_t*,uint8_t*> slots;
    unsigned long long ptr[64]{};
    for(int i=0;i<groups;++i) {
        auto& slot=slots[records[i]];
        if(!slot) {
            if(slots.size()>1139) throw std::runtime_error("native capacity");
            slot=d.allocate<uint8_t>(bytes);
            d.q.memcpy(slot,records[i],bytes);
        }
        ptr[i]=reinterpret_cast<unsigned long long>(slot);
    }
    quantize_q8_1_rows(d.input,batch,2048,cached_x+frame*8*64*36,&d.q);
    f.ptr=d.allocate<unsigned long long>(64);
    f.hits=d.allocate<int>(1);
    d.q.memcpy(f.ptr,ptr,sizeof(ptr));
    d.q.memcpy(f.hits,&hits,sizeof(int)).wait_and_throw();
    if(frame==479 && slots.size()!=1139) throw std::runtime_error("native coverage");
}

void native_submit(int frame,int batch,bool reuse) {
    auto& d=device();
    auto& f=baseline[frame];
    auto x=reuse?cached_x+frame*8*64*36:native_x;
    if(!reuse) strata::kernels::quantize_q8_1_rows(d.input,batch,2048,x,&d.q);
    strata::kernels::native_expert_grouped(f.layout,f.ptr,d.start,d.counts,d.dst,d.tok,
        batch*8,batch*8,x,native_tmp,d.output+2048,&d.q);
}

void native_finish(int frame,int batch) {
    auto& d=device();
    strata::kernels::decode_combine_mixed8(d.output+2048,d.mapped,d.dst,baseline[frame].hits,
        d.weights,d.shared,d.merged+2048,batch,&d.q);
    d.q.wait_and_throw();
}

void native_read(float* output) {
    auto& d=device();
    d.q.memcpy(output,d.output+2048,64*2048*sizeof(float)).wait_and_throw();
}
#endif
