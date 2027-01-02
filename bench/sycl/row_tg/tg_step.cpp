// Serial Qwen4 TG, B570. One graph covers all 30 distinct GDN states.
#define DPCT_PROFILING_ENABLED
#include "tg_step.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/sycl_queue.hpp"
#include <cmath>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <stdexcept>
#include <string>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>
#include <sys/resource.h>
#include <time.h>
#include <vector>

namespace sx = sycl::ext::oneapi::experimental;
namespace native = strata::kernels;
namespace row_tg::step_test {
static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
struct Stamp {
    int64_t ns, user, sys, nv, ni;
    static Stamp now() {
        timespec w{};
        rusage u{};
        require(!getrusage(RUSAGE_SELF, &u) && !clock_gettime(CLOCK_MONOTONIC_RAW, &w), "cpu clocks");
        auto us = [](timeval v) -> int64_t { return int64_t(v.tv_sec) * 1000000 + v.tv_usec; };
        return {int64_t(w.tv_sec) * 1000000000 + w.tv_nsec, us(u.ru_utime), us(u.ru_stime), u.ru_nvcsw,
                u.ru_nivcsw};
    }
};

using Graph = sx::command_graph<sx::graph_state::executable>;

constexpr int H = 32, K = 16, S = 128, N = H*S, C = 2*K*S+N;
constexpr int Matrix = H*S*S, Depth = 30, Repeats = 24, Arms = 9;
constexpr float Eps = 1.0e-6f;
constexpr auto &g = strata::core::kCompiledGeometry;
static_assert(g.ssm_conv_channels == C && g.ssm_state_size == S && g.ssm_k_heads == K &&
              g.ssm_v_heads == H && g.n_embd == 2048 && g.n_layers == 40);
constexpr int Guard = 16;
using Word = uint32_t;

template<class T> struct Buffer {
    static_assert(sizeof(T) == 4);
    sycl::queue& q;
    const size_t n;
    T* const base;
    T* const p;
    Buffer(sycl::queue& queue, size_t length)
        : q(queue), n(length),
          base(sycl::aligned_alloc_device<T>(64,n+2*Guard,q)),
          p(base ? base+Guard : nullptr) {
        require(p && !(uintptr_t(p) % 64), "USM");
        fill(0xa5);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        try {
            q.wait_and_throw();
            sycl::free(base,q);
        } catch (...) { std::_Exit(3); }
    }
    void fill(int value) {
        q.memset(base,value,(n+2*Guard)*4).wait_and_throw();
    }
    void put(const std::vector<T>& v) {
        require(v.size()==n, "capacity");
        q.memcpy(p,v.data(),n*4).wait_and_throw();
    }
    std::vector<T> read(int byte = 0xa5) {
        std::vector<T> v(n+2*Guard);
        q.memcpy(v.data(),base,v.size()*4).wait_and_throw();
        const Word mark = Word(byte)*0x01010101u;
        for (int i=0;i<Guard;++i)
            require(std::bit_cast<Word>(v[i])==mark && std::bit_cast<Word>(v[n+Guard+i])==mark, "guard");
        return {v.begin()+Guard,v.end()-Guard};
    }
    void same(const std::vector<T>& expected) {
        auto actual = read();
        require(n==expected.size() && !std::memcmp(expected.data(),actual.data(),4*n), "result");
    }
};


static float wave(size_t i, unsigned seed) {
    Word x = (Word(i) ^ (seed*0x9e3779b1u)) + 0xb5297a4du;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return (int(x >> 16) - 32768) * 0x1p-15f;
}

struct Data {
    std::vector<float> state,h,gate,beta,z,gamma;
    Data(int layers, int t)
        : state(layers*Matrix), h(layers*t*C), gate(layers*t*H), beta(gate.size()),
          z(layers*t*N), gamma(layers*S) {
        for (size_t i=0;i<state.size();++i) state[i]=wave(i,13)*0.25f;
        for (size_t i=0;i<h.size();++i) h[i]=wave(i,5)*((i%C)<2*K*S?0.15625f:1.f);
        for (size_t i=0;i<gate.size();++i) {
            gate[i]=wave(i,3)-1.f;
            beta[i]=wave(i,2)*0.5f+0.5f;
        }
        for (size_t i=0;i<z.size();++i) z[i]=wave(i,4)*6.f;
        for (size_t i=0;i<gamma.size();++i) gamma[i]=wave(i,7)+1.f;
        // z enters a sigmoid, so z=0 would multiply by 0.5. Set the
        // first layer's first 32 output gains to zero for all heads.
        for (int j=0;j<32;++j) gamma[j]=0;
    }

    // Independent recurrence in double, one rotating head per layer.
    double reference(int layers, int width, const std::vector<float>& y) const {
        double maximum=0;
        for (int l=0;l<layers;++l) {
            int v=(l*7+width)%H;
            std::vector<double> a(S*S);
            for (int i=0;i<S;++i)
                for (int j=0;j<S;++j) a[i*S+j]=state[l*Matrix+i*N+v*S+j];
            for (int t=l*width;t<(l+1)*width;++t) {
                const float *q=h.data()+t*C+(v%K)*S;
                const float *key=q+K*S, *value=h.data()+t*C+2*K*S+v*S;
                double g=std::exp(double(gate[t*H+v]));
                double out[S]{},sum=0;
                for (int j=0;j<S;++j) {
                    double kv=0;
                    for (int i=0;i<S;++i) kv+=key[i]*a[i*S+j];
                    double delta=(value[j]-g*kv)*beta[t*H+v];
                    for (int i=0;i<S;++i) {
                        double& x=a[i*S+j];
                        x=g*x+key[i]*delta;
                        out[j]+=x*q[i];
                    }
                    out[j]/=std::sqrt(double(S));
                    sum+=out[j]*out[j];
                }
                for (int j=0;j<S;++j) {
                    int i=t*N+v*S+j;
                    double result=out[j]/std::sqrt(sum/S+Eps)*gamma[l*S+j]/
                                  (1.0+std::exp(-double(z[i])));
                    double error=std::abs(result-y[i]);
                    maximum=std::max(maximum,error);
                    if (!(error<=1e-4*(1+std::abs(result)))) {
                        std::fprintf(stderr,"oracle mismatch l=%d t=%d v=%d j=%d %.12g %.12g\n",
                                     l,t,v,j,result,double(y[i]));
                        throw std::runtime_error("double oracle");
                    }
                }
            }
        }
        return maximum;
    }
};

struct Trial {
    sycl::queue& q;
    const int depth,t;
    const Data data;
    Buffer<float> state,h,gate,beta,z,gamma,y;
    Buffer<Word> packed;
    std::vector<float> values;
    std::vector<Word> words;
    std::vector<Graph> graphs;

    Trial(sycl::queue& queue,int layers,int width)
        : q(queue), depth(layers), t(width), data(depth,t),
          state(q,data.state.size()),h(q,data.h.size()),gate(q,data.gate.size()),beta(q,data.beta.size()),
          z(q,data.z.size()),gamma(q,data.gamma.size()),y(q,z.n),packed(q,9*(y.n/32)) {
        state.put(data.state);
        h.put(data.h);
        gate.put(data.gate);
        beta.put(data.beta);
        z.put(data.z);
        gamma.put(data.gamma);
        std::printf("shape %d %d %zu %zu %zu\n",depth,t,state.n,y.n,packed.n);
        graphs.reserve(Arms);
        record<-1>();
    }

    template<int Mask>
    void record() {
        sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(),q.get_device());
        graph.begin_recording(q);
        try {
            for (int l=0;l<depth;++l) {
                float *a=state.p+l*Matrix,*b=h.p+l*t*C,*c=gate.p+l*t*H,*d=beta.p+l*t*H;
                float *e=z.p+l*t*N,*f=gamma.p+l*S,*out=y.p+l*t*N;
                Word *p=packed.p+(l*t*N/32)*9;
                if constexpr (Mask<0)
                    native::gdn_step_norm_multi(a,b,C,c,d,e,f,Eps,out,K,H,t,nullptr,&q,0,nullptr);
                else
                    native::tg_step::issue<Mask>(q,a,b,C,c,d,e,f,Eps,out,K,H,t,p);
                if constexpr (Mask<0 || !(Mask&4))
                    native::native_quantize_q8_1(out,p,N,t,&q);
            }
        } catch (...) {
            graph.end_recording();
            throw;
        }
        graph.end_recording();
        graphs.emplace_back(graph.finalize());
        if constexpr (Mask<Arms-2) record<Mask+1>();
    }

    void inputs() {
        state.same(data.state);
        h.same(data.h);
        gate.same(data.gate);
        beta.same(data.beta);
        z.same(data.z);
        gamma.same(data.gamma);
    }
    template<class T>
    static void compare(const std::vector<T>& got, const std::vector<T>& expected, int mode, const char* field) {
        require(got.size()==expected.size(),"length");
        if (!std::memcmp(expected.data(),got.data(),got.size()*4)) return;
        for (size_t i=0;i<got.size();++i) {
            Word x=std::bit_cast<Word>(got[i]), y=std::bit_cast<Word>(expected[i]);
            if (x!=y) {
                std::fprintf(stderr,"difference %d %s %zu %08x %08x\n",mode,field,i,x,y);
                throw std::runtime_error("projection parity");
            }
        }
    }

    void run(int slot,int rounds,int pass,int row,int col) {
        const int mode=slot-1;
        const int poison=pass<0?(pass==-2?0xff:0):(slot+row+pass)%2?0xa5:0x5a;
        y.fill(poison);
        packed.fill(poison);
        const auto start=Stamp::now();
        for (int i=0;i<rounds;++i) q.ext_oneapi_graph(graphs.at(slot));
        q.wait_and_throw();
        const auto finish=Stamp::now();
        std::printf("run %d %d %d %d %d %d %lld %lld %lld %lld %lld\n", t,pass,row,col,mode,rounds,
                    (long long)(finish.ns-start.ns),(long long)(finish.user-start.user),
                    (long long)(finish.sys-start.sys),(long long)(finish.nv-start.nv),
                    (long long)(finish.ni-start.ni));
        auto v=y.read(poison);
        auto w=packed.read(poison);
        if (pass==-2 && !slot) {
            for (float f:v) require((std::bit_cast<Word>(f)&0x7f800000u)!=0x7f800000u,"nonfinite y");
            for (size_t i=0;i<w.size();i+=9) {
                require((w[i]&0x7c00u)!=0x7c00u && (w[i]&0x7c000000u)!=0x7c000000u,"nonfinite scale");
                for (int j=1;j<=8;++j)
                    for (int b=0;b<32;b+=8) require(((w[i+j]>>b)&255)!=128,"A8 range");
            }
            for (int j=0;j<32;++j)
                require(!(std::bit_cast<Word>(v[j])&0x7fffffffu),"zero activation");
            require(!(w[0]&0x7fffu) && (w[9]&0x7fffu),"zero and nonzero scales");
            auto oracle=data.reference(depth,t,v);
            std::printf("oracle %d %d %.9g\n",t,depth*t*S,oracle);
            values=std::move(v);
            words=std::move(w);
        } else {
            compare(v,values,mode,"y");
            compare(w,words,mode,"Q8");
        }
        if (pass<0) inputs();
    }
    void measure(bool smoke) {
        require(graphs.size()==Arms,"graph count");
        for (int pass:{-2,-1})
            for (int slot=0;slot<Arms;++slot) run(slot,1,pass,0,slot);
        if (smoke || (t>4 && t<8)) return;
        for (int pass=0;pass<2;++pass) {
            // Same cyclic square, then all cells in reverse order.
            for (int i=0;i<Arms;++i) {
                for (int j=0;j<Arms;++j) {
                    int r=pass?Arms-1-i:i, c=pass?Arms-1-j:j;
                    run((r+c)%Arms,Repeats,pass,r,c);
                }
            }
            inputs();
        }
    }
};

static int test(bool smoke) {
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list errors) {
        for (auto& e:errors) std::rethrow_exception(e);
    },sycl::property::queue::in_order{});
    auto d=q.get_device();
    require(q.is_in_order() && q.get_backend()==sycl::backend::ext_oneapi_level_zero &&
            d.get_info<sycl::info::device::name>().find("B570")!=std::string::npos &&
            d.get_info<sycl::info::device::max_work_group_size>()>=1024 &&
            d.has(sycl::aspect::usm_host_allocations),"device");
    for (const char* opt:{"STRATA_QFUSE","STRATA_GDN_QK_REG","STRATA_PRIVATE_B60_NEXT_POOL","STRATA_KPROF"})
        require(!std::getenv(opt),"uncontrolled override");
    require(strata::intel_gpu_gen(d)==strata::IntelGpuGen::Battlemage,"Intel Xe2");
    auto start=Stamp::now();
    int64_t prev=start.ns;
    for (int i=0;i<8192;++i) {
        auto end=Stamp::now();
        require(end.ns>=prev,"timer order");
        prev=end.ns;
    }
    std::printf("timer 8192 %lld\n",(long long)(prev-start.ns));
    for (int t:{2,3,4,5,6,7,8})
        if (!smoke || t==2 || t==8) Trial(q,smoke?2:Depth,t).measure(smoke);
    std::puts("PASS");
    return 0;
}
}  // namespace row_tg::step_test

int main(int argc,char** argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        if (argc!=2 || (std::strcmp(argv[1],"trace") && std::strcmp(argv[1],"plain"))) return 2;
        return row_tg::step_test::test(!std::strcmp(argv[1],"trace"));
    } catch (const std::exception& e) {
        std::fprintf(stderr,"TG step fixture failed %s\n",e.what());
        return 1;
    }
}
