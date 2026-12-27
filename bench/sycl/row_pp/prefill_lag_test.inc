// Standalone component for the SYCL Qwen4 prefill recurrence.
// Compiled after the checked G25 prefill definitions by lag.py.
#include "strata/prefill/qwen4_prefill_gdn.hpp"
#include <array>
#include <bit>
#include <limits>
#include <sys/resource.h>
#include <time.h>
#include <vector>

namespace q4_prefill_lag_test {
using strata::prefill::qwen4_prefill_lag_select;
using Receipt=strata::prefill::qwen4::PrefillDispatch;
constexpr int heads=32, width=4096, channels=8192;
constexpr size_t state_count=128*width;
static void ensure(bool ok,const char* what) {
    if(!ok) throw std::runtime_error(what);
}
using U32=uint32_t;

static float sample(U32 i,U32 salt) {
    U32 t=i*1664525u+salt*9111971u;
    t=(t^(t>>13))*1199540897u;
    return (int((t>>17)&32767u)-16384)*(1.f/16384.f);
}

template<class T> bool same(const std::vector<T>& a,const std::vector<T>& b) {
    return a.size()==b.size()&&!std::memcmp(a.data(),b.data(),a.size()*sizeof(T));
}

template<class T> struct Device {
    sycl::queue& q;
    static constexpr size_t edge=128;
    size_t n;
    T *base;
    T* ptr() const {return base+edge;}
    Device(sycl::queue& queue,size_t count):q(queue),n(count),
        base(sycl::malloc_device<T>(n+2*edge,q)) {
        if(!base) throw std::bad_alloc();
        q.memset(base,0xa5,(n+2*edge)*sizeof(T)).wait_and_throw();
    }
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    ~Device(){q.wait();sycl::free(base,q);}
    void set(const std::vector<T>& a) {
        ensure(a.size()==n,"item count");
        q.memcpy(ptr(),a.data(),n*sizeof(T)).wait_and_throw();
    }
    std::vector<T> get() {
        std::array<uint8_t,2*edge*sizeof(T)> guards{};
        std::vector<T> out(n);
        q.memcpy(guards.data(),base,edge*sizeof(T));
        q.memcpy(out.data(),ptr(),n*sizeof(T));
        q.memcpy(guards.data()+edge*sizeof(T),ptr()+n,edge*sizeof(T)).wait_and_throw();
        for(auto byte:guards)ensure(byte==0xa5,"plane bounds");
        return out;
    }
};

struct Timer {
    int64_t wall,user,system,vol,invol;
    static Timer now(){
        rusage u{}; timespec t{};
        ensure(!getrusage(RUSAGE_SELF,&u)&&!clock_gettime(CLOCK_MONOTONIC_RAW,&t),"timer");
        auto us=[](timeval x){return int64_t(x.tv_sec)*1000000+x.tv_usec;};
        return {int64_t(t.tv_sec)*1000000000+t.tv_nsec,us(u.ru_utime),us(u.ru_stime),u.ru_nvcsw,u.ru_nivcsw};
    }
};

static void host_columns(int n,const std::vector<float>& initial,const std::vector<float>& h,
                         const std::vector<float>& beta,const std::vector<float>& state,
                         const std::vector<float>& out) {
#pragma clang fp contract(off)
    // These four heads have log decay zero. Test both halves sharing
    // each of two keys, all SG16 and column-group boundaries, and every
    // output step with ordinary CPU FP32 arithmetic. The reference scale
    // uses sqrt, independently of the kernel rsqrt.
    for(int head:{0,15,16,31})for(int col:{0,15,16,31,32,63,64,95,96,127}){
        float c[128];
        auto index=[&](int r){return (r*heads+head)*128+col;};
        for(int r=0;r<128;++r)c[r]=initial[index(r)];
        for(int t=0;t<n;++t){
            const auto* row=h.data()+t*channels;
            const auto* query=row+(head%16)*128;
            const auto* key=query+2048;
            auto inner=[&](const float *x){
                float sums[4]={};
                for(int r=0;r<128;++r)
                    sums[r/32]=std::fma(c[r],x[r],sums[r/32]);
                return sums[0]+sums[1]+sums[2]+sums[3];
            };
            const float change=(row[4096+head*128+col]-inner(key))*beta[t*heads+head];
            for(int r=0;r<128;++r)c[r]=std::fma(1.f,c[r],key[r]*change);
            const float y=inner(query)/std::sqrt(128.f);
            const float got=out[t*width+head*128+col];
            ensure(std::isfinite(y)&&std::abs(got-y)<=1e-8f+3e-7f*std::abs(y),"independent response");
        }
        for(int r=0;r<128;++r)
            ensure(std::bit_cast<U32>(c[r])==std::bit_cast<U32>(state[index(r)]),"independent state");
    }
}

struct Outputs {
    std::vector<float> state,y;
    std::vector<uint16_t> norm;
    bool equals(const Outputs& b) const {
        return same(state,b.state)&&same(y,b.y)&&same(norm,b.norm);
    }
};
static void test(sycl::queue& q,int n,int pad,bool measure) {
    const int ld=width+pad;
    std::vector<float> init(state_count),h(n*channels),g(n*heads),beta(n*heads),z(n*width),gamma(128);
    for(U32 i=0;i<init.size();++i)init[i]=sample(i,1)*0.0625f;
    for(U32 i=0;i<h.size();++i)h[i]=sample(i,2)*(i%channels<width?0.0625f:1.f);
    for(U32 i=0;i<g.size();++i){
        g[i]=(i%16==0||i%16==15)?0.f:(sample(i,3)-1.f)*0.03125f;
        beta[i]=0.5f+0.375f*sample(i,4);
    }
    for(U32 i=0;i<z.size();++i)z[i]=sample(i,5);
    for(U32 i=0;i<gamma.size();++i)gamma[i]=1.f+0.25f*sample(i,6);
    Device<float> state(q,init.size()),a(q,h.size()),decay(q,g.size()),b(q,beta.size()),
                       v(q,z.size()),gain(q,gamma.size()),y(q,n*width);
    Device<uint16_t> norm(q,n*ld);
    a.set(h);decay.set(g);b.set(beta);v.set(z);gain.set(gamma);

    auto reset=[&](int mode) {
        ensure(qwen4_prefill_lag_select(mode)==0,"unclaimed calls");
        state.set(init);
        q.memset(y.ptr(),255,y.n*sizeof(float));
        q.memset(norm.ptr(),255,norm.n*sizeof(uint16_t)).wait_and_throw();
    };
    auto launch=[&]{
        strata::prefill::qwen4::prefill_gdn(2,state.ptr(),a.ptr(),decay.ptr(),b.ptr(),v.ptr(),gain.ptr(),
                                            1e-6f,y.ptr(),norm.ptr(),n,&q,pad?ld:0);
    };
    auto read=[&]{
        Outputs got{state.get(),y.get(),norm.get()};
        for(float x:got.state)ensure(std::isfinite(x),"invalid state");
        for(float x:got.y)ensure(std::isfinite(x),"unwritten output");
        for(int t=0;t<n;++t){
            int nonzero=0;
            for(int j=0;j<ld;++j){
                uint16_t x=got.norm[t*ld+j];
                if(j<width){
                    ensure((x&0x7c00u)!=0x7c00u,"unwritten half");
                    nonzero+=int((x&0x7fffu)!=0);
                }else ensure(x==0xffffu,"output stride");
            }
            ensure(nonzero>0,"zero output row");
        }
        return got;
    };

    Outputs control;
    for(int mode:{0,1,2,3,3,2,1,0}){
        reset(mode);
        Receipt d;
        ensure(!Receipt::active,"nested dispatch");
        Receipt::active=&d;
        try {launch();} catch(...) {Receipt::active=nullptr;throw;}
        Receipt::active=nullptr;
        q.wait_and_throw();
        ensure(d.kind==Receipt::gdn_paired&&d.rows==n&&d.calls==1&&
               qwen4_prefill_lag_select(0)==1,"GDN2 path");
        auto got=read();
        if(control.state.empty()){
            host_columns(n,init,h,beta,got.state,got.y);
            control=std::move(got);
        } else ensure(control.equals(got),"recurrent parity");
    }
    std::printf("checked %d %d 8 %d %zu %zu\n",n,pad,n*40,control.y.size(),control.norm.size());
    if(measure){
        // A batch is a connected state sequence. No reset, wait or
        // observer per subchunk. Reset and warm-up outside every batch.
        const int repeats=16384/n;
        ensure(repeats*n==16384,"connected batch");
        Outputs endpoint;
        for(int reverse=0;reverse<2;++reverse)
            for(int r=0;r<4;++r)
                for(int c=0;c<4;++c) {
                    int row=reverse?3-r:r,col=reverse?3-c:c;
                    int mode=(row+col)%4;
                    reset(mode);
                    launch();
                    q.wait_and_throw();
                    state.set(init);
                    Timer t=Timer::now();
                    for(int j=0;j<repeats;++j)launch();
                    q.wait_and_throw();
                    Timer end=Timer::now();
                    ensure(qwen4_prefill_lag_select(0)==unsigned(repeats+1),"call count");
                    std::printf("time %d %d %d %d %d %d %ld %ld %ld %ld %ld\n",
                        n,repeats,reverse,row,col,mode,long(end.wall-t.wall),long(end.user-t.user),
                        long(end.system-t.system),long(end.vol-t.vol),long(end.invol-t.invol));
                    auto got=read();
                    if(endpoint.state.empty())endpoint=std::move(got);
                    else ensure(endpoint.equals(got),"connected state parity");
                }
    }
    ensure(same(a.get(),h)&&same(decay.get(),g)&&same(b.get(),beta)&&
           same(v.get(),z)&&same(gain.get(),gamma),"input write");
    std::printf("intact %d %d\n",n,pad);
}

static void run(){
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list errors){
        for(auto& e:errors)std::rethrow_exception(e);
    },sycl::property::queue::in_order{});
    const auto device=q.get_device();
    ensure(q.is_in_order()&&q.get_backend()==sycl::backend::ext_oneapi_level_zero&&
           device.get_info<sycl::info::device::name>().find("B570")!=std::string::npos,
           "device");
    size_t size=device.get_info<sycl::info::device::max_mem_alloc_size>();
    size_t global=device.get_info<sycl::info::device::global_mem_size>();
    ensure(size>=(size_t(8192)*channels+256)*4&&global>=(2ull<<30),"capacity");
    auto initial=Timer::now();
    int64_t last=initial.wall;
    for(int i=0;i<8192;++i){
        Timer now=Timer::now();
        ensure(now.wall>=last,"clock sequence");
        last=now.wall;
    }
    std::printf("timer 8192 %ld %zu %zu\n",long(last-initial.wall),size,global);
    for(int n:{1,2,3,7,63,64,127,128,512,2047,2048,2049,8191,8192}){
        for(int pad:{0,64})
            test(q,n,pad,pad==0&&(n==128||n==512||n==2048||n==8192));
    }
    q.wait_and_throw();
}
}  // namespace q4_prefill_lag_test

int main(){
    try {
        q4_prefill_lag_test::run();
        return 0;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"GDN PP lag: %s\n",e.what());
        return 1;
    }
}
