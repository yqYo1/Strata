#include <barrier>
#include <thread>
#include <pthread.h>
namespace strata::quant::avx2 {
void quantize_q8_0(const float*,void*,int64_t);
void dot_q8_0_q8_0(int,float*,const void*,const void*);
void dot_q8_0_q8_0_x4_avx2(int,float*,const void*,size_t,const void*);
}
using namespace strata::quant::avx2;
using V=__m256i;
using F=__m256;

static void prepare_cpu(const float* input,Activation& a) {
    alignas(64) Byte plain[q8];
    quantize_q8_0(input,plain,n);
    for(int j=0;j<n/32;++j) {
        auto b=plain+34*j;
        a.scale[j]=fp16(b);
        auto v=_mm256_loadu_si256((const V*)(b+2));
        _mm256_storeu_si256((V*)(a.x+32*j),v);
        auto s=_mm256_maddubs_epi16(_mm256_set1_epi8(1),v);
        for(int t=0;t<3;++t) s=_mm256_hadd_epi16(s,s);
        a.sum[2*j]=int16_t(_mm256_extract_epi16(s,0));
        a.sum[2*j+1]=int16_t(_mm256_extract_epi16(s,8));
    }
}

static V load(const void* p) { return _mm256_loadu_si256((const V*)p); }
static V groups(V a,V b,V c,V d) {
    return _mm256_hadd_epi32(_mm256_hadd_epi32(a,b),_mm256_hadd_epi32(c,d));
}
// Eight adjacent groups, each split into two halves. The two vectors
// contain even and odd lanes of the B570 subgroup respectively.
template<int Fmt>
static float projection(const Byte* w,const Activation& a) {
    F even=_mm256_setzero_ps(), odd=even;
    for(int k=0;k<8;++k,w+=Fmt/8) {
        V t[8];
        auto x=a.x+k*256;
        F scale=_mm256_loadu_ps(a.scale+8*k);
        F d,mn;
        if constexpr(Fmt==q8) {
            for(int i=0;i<8;++i) {
                V v=load(w+34*i+2),u=load(x+32*i);
                // The activation excludes -128, so the sign flip is exact.
                V pair=_mm256_maddubs_epi16(_mm256_abs_epi8(v),_mm256_sign_epi8(u,v));
                t[i]=_mm256_madd_epi16(pair,_mm256_set1_epi16(1));
            }
            uint16_t h[8];
            for(int i=0;i<8;++i) memcpy(h+i,w+34*i,2);
            d=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)h));
        } else {
            V mask=_mm256_set1_epi8(15);
            for(int i=0;i<4;++i) {
                V v=load(w+16+32*i);
                V p=_mm256_maddubs_epi16(v&mask,load(x+64*i));
                V q=_mm256_maddubs_epi16(_mm256_srli_epi16(v,4)&mask,load(x+64*i+32));
                t[2*i]=_mm256_madd_epi16(p,_mm256_set1_epi16(1));
                t[2*i+1]=_mm256_madd_epi16(q,_mm256_set1_epi16(1));
            }
            auto fields=_mm_loadu_si128((const __m128i*)w);
            auto low=_mm_srli_si128(fields,4);
            auto last=_mm_shuffle_epi32(fields,0xff);
            auto nib=_mm_unpacklo_epi32(last,_mm_srli_epi16(last,4));
            auto high=(_mm_set1_epi8(15)&nib)|(_mm_srli_epi16(low,2)&_mm_set1_epi8(48));
            auto meta=_mm_unpacklo_epi32(low&_mm_set1_epi8(63),high);
            d=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(meta))*_mm256_set1_ps(fp16(w));
            mn=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(meta,8)))*_mm256_set1_ps(fp16(w+2));
        }
        V first=groups(t[0],t[1],t[2],t[3]),last=groups(t[4],t[5],t[6],t[7]);
        F e=d*_mm256_cvtepi32_ps(_mm256_permute2x128_si256(first,last,0x20));
        F o=d*_mm256_cvtepi32_ps(_mm256_permute2x128_si256(first,last,0x31));
        if constexpr(Fmt==q4) {
            V sums=load(a.sum+16*k);
            e-=mn*_mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(sums,16),16));
            o-=mn*_mm256_cvtepi32_ps(_mm256_srai_epi32(sums,16));
        }
        even=_mm256_fmadd_ps(e,scale,even);
        odd=_mm256_fmadd_ps(o,scale,odd);
    }
    auto reduce=[](F v) {
        __m128 z=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
        z=_mm_add_ps(z,_mm_movehl_ps(z,z));
        return _mm_add_ss(z,_mm_movehdup_ps(z));
    };
    return _mm_cvtss_f32(_mm_add_ss(reduce(even),reduce(odd)));
}
template<int mode>
__attribute__((noinline)) static void pair_cpu(Pair weights,int id,const float* src,float* y) {
    if constexpr(mode<2) {
        alignas(64) Byte a[q8];
        quantize_q8_0(src,a,n);
        for(int r=0;r<rows;r+=mode?4:1) {
            if constexpr(mode) {
                dot_q8_0_q8_0_x4_avx2(n,y+r,weights.g.at(id,r),q8,a);
                dot_q8_0_q8_0_x4_avx2(n,y+rows+r,weights.u.at(id,r),q8,a);
            } else {
                dot_q8_0_q8_0(n,y+r,weights.g.at(id,r),a);
                dot_q8_0_q8_0(n,y+rows+r,weights.u.at(id,r),a);
            }
        }
    } else {
        Activation a;
        prepare_cpu(src,a);
        for(int r=0;r<rows;++r) {
            y[r]=projection<mode==2?q8:q4>(weights.g.at(id,r),a);
            y[rows+r]=projection<q8>(weights.u.at(id,r),a);
        }
    }
}
static F gate8(F g,F u) {
    auto splat=[](float x){ return _mm256_set1_ps(x); };
    F x=_mm256_max_ps(splat(-87.f),_mm256_or_ps(g,splat(-0.f)));
    F k=_mm256_round_ps(x*splat(1.4426950408889634f),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    F r=_mm256_fmadd_ps(k,splat(-0.693145751953125f),x);
    r=_mm256_fmadd_ps(k,splat(-1.4286068203094172e-6f),r);
    F p=splat(1.f/40320);
    for(float c:{1.f/5040,1.f/720,1.f/120,1.f/24,1.f/6,.5f,1.f,1.f})
        p=_mm256_fmadd_ps(p,r,splat(c));
    V exponent=_mm256_add_epi32(_mm256_cvttps_epi32(k),_mm256_set1_epi32(127));
    F e=p*_mm256_castsi256_ps(_mm256_slli_epi32(exponent,23));
    F top=_mm256_blendv_ps(g,g*e,_mm256_cmp_ps(g,splat(0),_CMP_LT_OQ));
    return _mm256_div_ps(top,splat(1)+e)*u;
}
template<int mode>
__attribute__((noinline)) static void vector_cpu(Pair m,int id,const float* src,float* y) {
    pair_cpu<mode>(m,id,src,y);
    for(int j=0;j<rows;j+=8)
        _mm256_storeu_ps(y+j,gate8(_mm256_loadu_ps(y+j),_mm256_loadu_ps(y+rows+j)));
}
template<int mode>
__attribute__((noinline)) static void gated_cpu(Pair m,int id,const float* src,float* y) {
    pair_cpu<mode>(m,id,src,y);
    for(int j=0;j<rows;++j) {
        float g=y[j],u=y[j+rows];
        if constexpr(mode<2) y[j]=(g/(1.f+std::exp(-g)))*u;
        else y[j]=gated(g,u);
    }
}
template<int G,int tile>
__attribute__((noinline)) static void route_cpu(Pair m,Route rt,const Activation* a,float* y) {
    // Adjacent tokens consume the same row before moving on.
    static_assert(rows%tile==0);
    for(int start=0;start<rows;start+=tile) {
        for(int t=0;t<rt.width;++t) {
            const auto& x=a[(rt.first+t)%tokens];
            for(int j=start;j<start+tile;j+=8) {
                alignas(32) float g[8],u[8];
                for(int r=0;r<8;++r) {
                    g[r]=projection<G>(m.g.at(rt.expert,j+r),x);
                    u[r]=projection<q8>(m.u.at(rt.expert,j+r),x);
                }
                _mm256_storeu_ps(y+t*rows+j,gate8(_mm256_load_ps(g),_mm256_load_ps(u)));
            }
        }
    }
}
static constexpr std::array routes={route_cpu<q4,512>,route_cpu<q4,16>,
                                    route_cpu<q4,32>,route_cpu<q4,64>};
static double thread_sec() {
    timespec t;
    if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) std::abort();
    return double(t.tv_sec)+double(t.tv_nsec)*1e-9;
}
static void host_trials(Pair mixed,const float* src,const Routing& plan,bool profile) {
    constexpr int workers=6, windows=24;
    using Clock=std::chrono::steady_clock;
    std::array<double,workers> seconds{},cpu{},service{},waiting{};
    std::array<int,workers> entries{};
    std::barrier sync(workers);
    std::atomic<int> next{0};
    std::vector<float> checks(windows*32),reference;
    auto worker=[&](int id) {
        cpu_set_t mask;
        CPU_ZERO(&mask); CPU_SET(id,&mask);
        if(pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask)) std::abort();
        alignas(64) float y[rows*tokens];
        Activation a[tokens];
        for(int round=0;round<3;++round) for(int b:{0,1,2,3,3,2,1,0}) {
            auto fn=routes[b%2?2:0];
            if(!id) std::fill(checks.begin(),checks.end(),NAN);
            int work=0;
            double wait=0,active=0;
            sync.arrive_and_wait();
            auto start=Clock::now();
            double c0=profile?thread_sec():0;
            for(int pass=0;pass<windows;++pass) {
                if(!id) next.store(0,std::memory_order_relaxed);
                auto t0=profile?Clock::now():Clock::time_point{};
                sync.arrive_and_wait();
                if(profile) {
                    wait+=std::chrono::duration<double>(Clock::now()-t0).count();
                    t0=Clock::now();
                }
                for(int j=0;j<tokens;++j) prepare_cpu(src+j*n,a[j]);
                auto claim=[&](int i) {return b>=2?next.fetch_add(1,std::memory_order_relaxed):i;};
                for(int i=claim(id);i<32;i=claim(i+workers)) {
                    Route rt=plan.group[(i+pass)%32];
                    rt.expert+=32*(pass%2);
                    fn(mixed,rt,a,y);
                    float sum=0;
                    for(int j=0;j<rt.width;++j) sum+=y[j*rows+pass];
                    checks[32*pass+i]=sum;
                    work+=rt.width;
                }
                if(profile) {
                    active+=std::chrono::duration<double>(Clock::now()-t0).count();
                    t0=Clock::now();
                }
                sync.arrive_and_wait();
                if(profile) wait+=std::chrono::duration<double>(Clock::now()-t0).count();
            }
            seconds[id]=std::chrono::duration<double>(Clock::now()-start).count();
            cpu[id]=profile?thread_sec()-c0:0;
            waiting[id]=wait; service[id]=active; entries[id]=work;
            sync.arrive_and_wait();
            if(!id) {
                if(reference.empty()) reference=checks;
                if(memcmp(reference.data(),checks.data(),checks.size()*4)||
                   !std::all_of(checks.begin(),checks.end(),[](float v){return std::isfinite(v);})||
                   std::accumulate(entries.begin(),entries.end(),0)!=windows*jobs) std::abort();
                if(profile) {
                    double wall=0,run=0,used=0,stall=0;
                    for(int i=0;i<workers;++i) {
                        wall+=seconds[i]; run+=service[i]; used+=cpu[i]; stall+=waiting[i];
                    }
                    if(run+stall>wall+1e-6 || wall-run-stall>wall*.02) std::abort();
                    printf("profile %d %d %.5f %.5f %.5f %.5f %d %d\n",round,b,
                           wall,run,stall,used,*std::min_element(entries.begin(),entries.end()),
                           *std::max_element(entries.begin(),entries.end()));
                } else printf("pool %d %d %d %.4f\n",workers,round,b,
                             1e6*(*std::max_element(seconds.begin(),seconds.end()))/windows);
            }
        }
    };
    std::vector<std::thread> pool;
    for(int i=0;i<workers;++i) pool.emplace_back(worker,i);
    for(auto& t:pool) t.join();
}
