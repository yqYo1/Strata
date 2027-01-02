// Isolated serial verification transfers for the fitted B570 worker.
#include "strata/core/window_wait.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/sycl_doorbell.hpp"
#include "tg_prepared.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>
#include <sys/resource.h>
#include <time.h>
#include <vector>

namespace strata::kernels {
void decode_combine_mixed8(const float*, const float*, const int32_t*, const int32_t*,
                           const float*, const float*, float*, int, void*);
}
namespace sx = sycl::ext::oneapi::experimental;
namespace native = strata::kernels;
extern "C" void tg_host_input(const float*,const float*,int8_t*,float*);
namespace row_tg::signal_test {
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

constexpr int N = 2048, Depth = 40, Repeats = 64;
constexpr int Guard = 16;
using Word = uint32_t;

template<class T> struct Buffer {
    static_assert(sizeof(T) == 4);
    sycl::queue& q;
    const size_t n;
    const bool host;
    T* const base;
    T* const p;
    Buffer(sycl::queue& queue, size_t length, bool mapped = false)
        : q(queue), n(length), host(mapped),
          base(host ? sycl::aligned_alloc_host<T>(64,n+2*Guard,q)
                    : sycl::aligned_alloc_device<T>(64,n+2*Guard,q)),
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
        if (host) std::memset(base,value,(n+2*Guard)*4);
        else q.memset(base,value,(n+2*Guard)*4).wait_and_throw();
    }
    void put(const std::vector<T>& v) {
        require(v.size()==n, "capacity");
        if (host) std::memcpy(p,v.data(),n*4);
        else q.memcpy(p,v.data(),n*4).wait_and_throw();
    }
    std::vector<T> read(int byte = 0xa5) {
        std::vector<T> v(n+2*Guard);
        if (host) std::memcpy(v.data(),base,v.size()*4);
        else q.memcpy(v.data(),base,v.size()*4).wait_and_throw();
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

static float value(size_t i, unsigned part) {
    Word key = Word(i) * 0x7f4a7c15u + part * 0x4e6d43fbu;
    return float(int(key >> 24) - 127) * 0x1p-6f;
}

// Odd multiplication permutes the first 64 rows within 256 ids.
// Exactly 30% of the rows miss on a forty-layer traversal.
static bool missing(int l, int row) {
    return (row*5 + l*3)%8 < 2 + ((l + row/8)%5 < 2);
}
static int expert(int l,int r) { return (r*19+l*23)%256; }

struct Trial {
    sycl::queue& q;
    const int depth, t, n, k;
    const size_t moves, values;
    Buffer<float> x, shared, weights, gpu, host_y, host_x, out;
    Buffer<int32_t> ids, res, hits, count, host_ids;
    Buffer<Word> host_seq, host_flags, expiry;
    std::vector<float> expected_x, expected_out;
    std::vector<int32_t> expected_ids;
    const bool prefix;
    Buffer<float> signs;
    Buffer<Word> prepared;
    std::vector<Word> expected_raw,expected_compact,expected_pack;
    std::vector<Graph> graphs;
    Trial(sycl::queue& queue,int layers,int width,bool early)
        : q(queue), depth(layers), t(width), n(N*t), k(8*t),
          moves(size_t(depth)*n), values(8*moves),
          x(q,moves), shared(q,moves), weights(q,depth*k), gpu(q,values),
          host_y(q,values,true),
          host_x(q,moves,true), out(q,moves), ids(q,depth*k), res(q,depth*256),
          hits(q,depth*k), count(q,depth), host_ids(q,depth*k,true),
          host_seq(q,depth*16,true),
          host_flags(q,48,true), expiry(q,16,true),
          expected_x(moves), expected_out(moves), expected_ids(depth*k),
          prefix(early),signs(q,depth*N),prepared(q,584*depth*t),
          expected_raw(moves,0xa5a5a5a5u),expected_compact(expected_raw),
          expected_pack(584*depth*t,0xa5a5a5a5u) {
        require(0<depth && depth<=40 && 1<=t && t<=8, "dimensions");
        std::vector<float> hshared(moves), hw(depth*k), hv(values), hy(values);
        std::vector<int32_t> hr(depth*256,-1), hi(depth*k,-1), hc(depth);
        auto miss=[&](int l,int r) {
            if(depth!=4) return missing(l,r);
            if(l==0) return false;
            if(l==1) return true;
            if(l==2) return r==k-1;
            return missing(l,r);
        };
        size_t rows = 0;
        for (int l=0;l<depth;++l) {
            for (int r=k-1;r>=0;--r) {
                int id = expert(l,r);
                expected_ids[l*k+r]=id;
                if (miss(l,r)) ++rows;
                else {
                    hr[l*256+id]=r;
                    hi[l*k+hc[l]++]=r;
                }
                hw[l*k+r]=float(1+(r+l)%8)*0x1p-6f;
                for (int c=0;c<N;++c) {
                    int j=(l*k+r)*N+c;
                    hv[j]=value(j,2);
                    hy[j]=value(j,3);
                }
            }
            for (int i=0;i<n;++i) {
                int u=l*n+i;
                expected_x[u]=value(u,0);
                if(depth==4) {
                    if(l==1) expected_x[u]=0.f;
                    if(l==2 && !i) expected_x[u]=std::bit_cast<float>(0x7fc00031u);
                    if(l==3) expected_x[u]*=0.487317f;
                }
                hshared[u]=value(u,1);
                float sum=0.f;
                for (int b=0;b<8;++b) {
                    int r=i/N*8+b, j=(l*k+r)*N+i%N;
                    sum+=(miss(l,r)?hy[j]:hv[j])*hw[l*k+r];
                }
                expected_out[u]=sum+hshared[u];
            }
        }
        require(depth!=Depth || 10*rows==3*depth*k, "synthetic density");
        std::printf("shape %d %d %zu %zu %zu\n",depth,t,rows,moves*4+depth*k*4,rows*N*4);
        gpu.put(hv); host_y.put(hy); x.put(expected_x);
        shared.put(hshared); weights.put(hw); ids.put(expected_ids);
        res.put(hr); hits.put(hi); count.put(hc);
        // The device writes all entries, even if a row is entirely
        // resident. Only the host copy is elided in a no-miss layer.
        std::vector<float> s(depth*N);
        for(int i=0;i<depth*N;++i)
            s[i]=(Word(i*1u)*0x41c64e6du & 0x08000000u)?-1.f:1.f;
        signs.put(s);
        size_t sent=0;
        for(int l=0;l<depth;++l) {
            const bool send=hc[l]!=k;
            sent+=send?t:0;
            if(send) std::memcpy(expected_raw.data()+l*n,expected_x.data()+l*n,n*4);
            for(int row=0;row<t;++row) {
                const int u=l*t+row;
                int8_t bytes[N]{};
                float step=0;
                const bool invalid=depth==4 && l==2 && !row;
                if(!invalid) tg_host_input(expected_x.data()+u*N,s.data()+l*N,bytes,&step);
                auto p=expected_pack.data()+u*584;
                std::memcpy(p,bytes,N);
                for(int b=0;b<64;++b) {
                    int sum=0;
                    for(int j=0;j<32;++j) sum+=bytes[b*32+j];
                    p[512+b]=std::bit_cast<Word>(sum);
                }
                p[576]=std::bit_cast<Word>(step);
                p[577]=Word(invalid);
                if(send) {
                    auto dst=expected_compact.data()+l*n+row*a8::Words;
                    std::memcpy(dst,p,N);
                    std::memcpy(dst+512,p+576,8);
                }
            }
        }
        std::printf("traffic %d %d %d %zu %zu %zu\n",int(prefix),depth,t,sent,sent*8192,sent*2056);
        for(int mode=0;mode<4;++mode) capture(mode);
    }
    void capture(int mode) {
        using namespace strata::core;
        auto flags=host_flags.p;
        sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(),q.get_device());
        graph.begin_recording(q);
        try {
            for(int l=0;l<depth;++l) {
                auto xp=host_x.p+l*n, src=x.p+l*n;
                auto si=host_ids.p+l*k, src_ids=ids.p+l*k;
                auto resident=res.p+l*256;
                auto seq=host_seq.p+16*l;
                auto mem=reinterpret_cast<a8::Input*>(prepared.p+l*t*584);
                auto prep=[&] {
                    a8::dev::prepare<false,false>(q,t,src,signs.p+l*N,{mem,nullptr},{});
                };
                if(mode!=0) prep();
                if(mode==3) a8::publish<true>(q,t,src,mem,src_ids,resident,xp,si,seq);
                else if(mode==2) a8::publish<false>(q,t,src,mem,src_ids,resident,xp,si,seq);
                else native::doorbell_publish_res(src,src_ids,resident,256,n,k,xp,si,seq,&q);
                if(prefix) continue;
                native::wait_flag_ge(flags,l+1,&q,expiry.p,kWaitPlan);
                if(mode==0) prep();
                native::wait_flag_ge(flags+16,l+1,&q,expiry.p,kWaitPcie);
                native::wait_flag_ge(flags+32,l+1,&q,expiry.p,kWaitRows);
                native::decode_combine_mixed8(gpu.p+l*k*N,host_y.p+l*k*N,hits.p+l*k,count.p+l,
                                              weights.p+l*k,shared.p+l*n,out.p+l*n,t,&q);
            }
        } catch (...) {
            graph.end_recording();
            throw;
        }
        graph.end_recording();
        graphs.emplace_back(graph.finalize());
    }
    void run(int mode,int rounds,int pass,int row,int col) {
        auto& seq=host_seq;
        seq.fill(0);
        expiry.fill(0);
        out.fill(0xa5);
        host_x.fill(0xa5);
        host_ids.fill(0xa5);
        prepared.fill(0xa5);
        host_flags.put(std::vector<Word>(48,depth));
        strata::core::wait_record_arm(expiry.p,123);
        const auto start=Stamp::now();
        for(int step=1;step<=rounds;++step) {
            q.ext_oneapi_graph(graphs[mode]);
            q.wait_and_throw();
            auto rec=strata::core::wait_record_read(expiry.p);
            require(rec.epoch==123 && !rec.site && !rec.count && !rec.step,"flag timeout");
        }
        const auto finish=Stamp::now();
        std::printf("run %d %d %d %d %d %d %lld %lld %lld %lld %lld\n", t,pass,row,col,mode,rounds,
                    (long long)(finish.ns-start.ns),(long long)(finish.user-start.user),
                    (long long)(finish.sys-start.sys),(long long)(finish.nv-start.nv),
                    (long long)(finish.ni-start.ni));
        if(prefix) {
            auto u=out.read();
            for(float f:u) require(std::bit_cast<Word>(f)==0xa5a5a5a5u,"prefix output");
        } else out.same(expected_out);
        host_ids.same(expected_ids);
        auto actual=prepared.read();
        auto wire=host_x.read();
        auto& ref=mode==3?expected_compact:expected_raw;
        auto chk=[&](const char* label,size_t i,Word expected,Word got) {
            if(expected!=got) {
                std::printf("DIFF %s %d %d %d %d %zu %08x %08x\n",
                            label,int(prefix),depth,t,mode,i,expected,got);
                throw std::runtime_error("payload mismatch");
            }
        };
        for(size_t i=0;i<actual.size();++i)
            chk("packed",i,(prefix && !mode)?0xa5a5a5a5u:expected_pack[i],actual[i]);
        for(size_t i=0;i<wire.size();++i)
            chk("mapped",i,ref[i],std::bit_cast<Word>(wire[i]));
        auto tags=seq.read(0);
        for(int l=0;l<depth;++l) {
            auto p=tags.data()+l*16;
            require(p[0]==Word(rounds),"sequence");
            for (int j=1;j<=std::min(rounds,4);++j) {
                int tick=rounds-j+1;
                require(p[1+2*(tick%4)]==Word(tick) && p[2+2*(tick%4)]==0,"tag");
            }
            for (int j=9;j<16;++j) require(!p[j],"sequence padding");
        }
        auto record=expiry.read(0);
        for(int j=0;j<16;++j) require(record[j]==(j==strata::core::kWordEpoch?123u:0u),"expiry");
        (void)host_flags.read();
    }
    void measure(bool smoke, int arms) {
        for (int a=0;a<arms;++a) run(a,1,-1,0,a);
        if (smoke) return;
        for (int pass=0;pass<2;++pass) {
            for (int i=0;i<arms;++i) {
                for (int j=0;j<arms;++j) {
                    int r=pass?arms-1-i:i, c=pass?arms-1-j:j;
                    run((r+c)%arms,Repeats,pass,r,c);
                }
            }
        }
    }
};

static int test(bool smoke,bool prefix) {
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list errors) {
        for (auto& e:errors) std::rethrow_exception(e);
    },sycl::property::queue::in_order{});
    auto d=q.get_device();
    require(q.is_in_order() && q.get_backend()==sycl::backend::ext_oneapi_level_zero &&
            d.get_info<sycl::info::device::name>().find("B570")!=std::string::npos &&
            d.get_info<sycl::info::device::max_work_group_size>()>=1024 &&
            d.has(sycl::aspect::usm_host_allocations),"device");
    std::printf("geometry %d %u\n",int(prefix),strata::spin_max(q));
    require(!strata::doorbell_plain_payload() && !strata::a770_fast() &&
            strata::spin_max(q)==20000 && !std::getenv("STRATA_DOORBELL_CHECK"),"transfer mode");
    auto start=Stamp::now();
    int64_t prev=start.ns;
    for (int i=0;i<8192;++i) {
        auto end=Stamp::now();
        require(end.ns>=prev,"timer order");
        prev=end.ns;
    }
    std::printf("timer 8192 %lld\n",(long long)(prev-start.ns));
    if(smoke) {
        for(int t=1;t<=8;++t) Trial(q,4,t,prefix).measure(true,4);
    } else {
        for(int t:{2,3,4,8}) Trial(q,Depth,t,prefix).measure(false,4);
    }
    std::puts("PASS");
    return 0;
}
}  // namespace row_tg::signal_test

int main(int argc,char** argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        if (argc!=3 || (std::strcmp(argv[2],"prefix") && std::strcmp(argv[2],"full")) || (std::strcmp(argv[1],"trace") && std::strcmp(argv[1],"plain"))) return 2;
        return row_tg::signal_test::test(!std::strcmp(argv[1],"trace"),!std::strcmp(argv[2],"prefix"));
    } catch (const std::exception& e) {
        std::fprintf(stderr,"TG signal fixture failed %s\n",e.what());
        return 1;
    }
}
