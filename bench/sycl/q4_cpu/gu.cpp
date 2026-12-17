// T=1 decode, 2048 -> 512. Standalone host screen, finite activation fixtures.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <thread>
#include <pthread.h>
#include <barrier>

namespace strata::quant::avx2 {
void quantize_q8_K_avx2(const float*, void*, int64_t);
void dot_q4_K_q8_K_opt(int, float*, const void*, const void*);
void dot_q4_K_q8_K_x4_avx2(int, float*, const void*, size_t, const void*);
}
using namespace strata::quant::avx2;
using V = __m256i;
using F = __m256;
struct Block {
    uint16_t d, m;
    uint8_t s[12], w[128];
};
struct Row { Block b[8]; };
static_assert(sizeof(Row)==1152);
struct Act {
    alignas(32) int8_t q[256];
    F scale, sum;
};

static int code(float x, float d) {
    return d ? std::clamp(int(std::round(x/d)), -127, 127) : 0;
}

// Only d and q go into the dot. The minimum term uses reconstructed sums.
static void prepare(const float* x, Act& a) {
    alignas(32) float scales[8], sums[8];
    for(int g=0;g<8;++g,x+=32) {
        float mx=0;
        for(int j=0;j<32;++j) mx=std::max(mx,std::abs(x[j]));
        float d=std::min(mx/127.f,65504.f);
        scales[g]=_cvtsh_ss(_cvtss_sh(d,0));
        int sum=0;
        for(int j=0;j<32;++j) {
            int q=code(x[j],d);
            a.q[g*32+j]=q;
            sum+=q;
        }
        sums[g]=sum*scales[g];
    }
    a.scale=_mm256_load_ps(scales);
    a.sum=_mm256_load_ps(sums);
}

// One vector per group. Native Q4_K order.
static void prepare_vector(const float* x, Act& a) {
    alignas(32) int8_t q[256];
    alignas(32) float scales[8], sums[8];
    const F sign=_mm256_set1_ps(-0.f);
    for(int g=0;g<8;++g,x+=32) {
        F v[4],mx=_mm256_setzero_ps();
        for(int i=0;i<4;++i) {
            v[i]=_mm256_loadu_ps(x+8*i);
            mx=_mm256_max_ps(mx,_mm256_andnot_ps(sign,v[i]));
        }
        __m128 m=_mm_max_ps(_mm256_castps256_ps128(mx),_mm256_extractf128_ps(mx,1));
        m=_mm_max_ps(m,_mm_movehl_ps(m,m));
        float d=std::min(_mm_cvtss_f32(_mm_max_ss(m,_mm_movehdup_ps(m)))/127.f,65504.f);
        scales[g]=_cvtsh_ss(_cvtss_sh(d,0));
        V r[4];
        for(int i=0;i<4;++i) {
            F z=_mm256_div_ps(v[i],_mm256_set1_ps(d?d:1.f));
            F t=_mm256_round_ps(z,_MM_FROUND_TO_ZERO|_MM_FROUND_NO_EXC);
            F inc=_mm256_or_ps(_mm256_and_ps(z,sign),_mm256_set1_ps(1.f));
            F use=_mm256_cmp_ps(_mm256_andnot_ps(sign,z-t),_mm256_set1_ps(.5f),_CMP_GE_OQ);
            r[i]=_mm256_cvttps_epi32(t+_mm256_and_ps(use,inc));
        }
        V pack=_mm256_packs_epi16(_mm256_packs_epi32(r[0],r[1]),_mm256_packs_epi32(r[2],r[3]));
        V bytes=_mm256_permutevar8x32_epi32(pack,_mm256_setr_epi32(0,4,1,5,2,6,3,7));
        _mm256_store_si256((V*)(q+32*g),bytes);
        V pairs=_mm256_maddubs_epi16(_mm256_set1_epi8(1),bytes);
        __m128i s=_mm_add_epi16(_mm256_castsi256_si128(pairs),_mm256_extracti128_si256(pairs,1));
        s=_mm_hadd_epi16(s,s); s=_mm_hadd_epi16(s,s); s=_mm_hadd_epi16(s,s);
        sums[g]=int16_t(_mm_extract_epi16(s,0))*scales[g];
    }
    memcpy(a.q,q,256);
    a.scale=_mm256_load_ps(scales);
    a.sum=_mm256_load_ps(sums);
}

static V load(const void* p) { return _mm256_loadu_si256((const V*)p); }
static V dots(const Block& b,const Act& a) {
    V h[4],mask=_mm256_set1_epi8(15);
    // Within each half, 16 products fit signed 16 bits even at 15 * 127.
    for(int i=0;i<4;++i) {
        V w=load(b.w+32*i);
        h[i]=_mm256_hadd_epi16(
            _mm256_maddubs_epi16(w&mask,load(a.q+64*i)),
            _mm256_maddubs_epi16(_mm256_srli_epi16(w,4)&mask,load(a.q+64*i+32)));
    }
    V t=_mm256_hadd_epi16(_mm256_hadd_epi16(h[0],h[1]),_mm256_hadd_epi16(h[2],h[3]));
    return _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(t)),
                            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(t,1)));
}

template<bool vector_meta>
static inline float project(const Row& row,const Act* a) {
    F total=_mm256_setzero_ps();
    for(const Block& b:row.b) {
        uint32_t u,v,z;
        memcpy(&u,b.s,4); memcpy(&v,b.s+4,4); memcpy(&z,b.s+8,4);
        auto unpack=[](uint32_t x,uint32_t y) {
            auto s=_mm_set_epi32(0,0,((x>>2)&0x30303030)|(y&0x0f0f0f0f),x&0x3f3f3f3f);
            return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(s));
        };
        F p=_mm256_cvtepi32_ps(dots(b,*a));
        F d=_mm256_set1_ps(_cvtsh_ss(b.d)),m=_mm256_set1_ps(_cvtsh_ss(b.m));
        F sc, mn;
        if constexpr(vector_meta) {
            // Bytes 4..15 are the scale/min fields. Reassemble both together.
            auto fields=_mm_loadu_si128((const __m128i*)&b);
            auto low=_mm_srli_si128(fields,4);
            auto last=_mm_shuffle_epi32(fields,0xff);
            auto nib=_mm_unpacklo_epi32(last,_mm_srli_epi16(last,4));
            auto high=_mm_or_si128(_mm_and_si128(nib,_mm_set1_epi8(15)),
                                   _mm_and_si128(_mm_srli_epi16(low,2),_mm_set1_epi8(48)));
            auto meta=_mm_unpacklo_epi32(_mm_and_si128(low,_mm_set1_epi8(63)),high);
            sc=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(meta));
            mn=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(meta,8)));
        } else {
            sc=unpack(u,z);
            mn=unpack(v,z>>4);
        }
        total=_mm256_fmadd_ps(p*sc,d*a->scale,total);
        total=_mm256_fnmadd_ps(mn*a->sum,m,total);
        ++a;
    }
    __m128 t=_mm_add_ps(_mm256_castps256_ps128(total),_mm256_extractf128_ps(total,1));
    t=_mm_add_ps(t,_mm_movehl_ps(t,t));
    return _mm_cvtss_f32(_mm_add_ss(t,_mm_movehdup_ps(t)));
}

constexpr int rows=512;
template<char mode>
__attribute__((noinline)) static void run(const Row* w,const float* x,float* y) {
    if constexpr(mode=='A'||mode=='X') {
        alignas(32) uint8_t q[2336];
        quantize_q8_K_avx2(x,q,2048);
        if constexpr(mode=='A')
            for(int r=0;r<rows;++r) dot_q4_K_q8_K_opt(2048,y+r,w+r,q);
        else
            for(int r=0;r<rows;r+=4) dot_q4_K_q8_K_x4_avx2(2048,y+r,w+r,sizeof(Row),q);
    } else {
        Act a[8];
        for(int k=0;k<8;++k) {
            prepare_vector(x+256*k,a[k]);
        }
        for(int r=0;r<rows;++r) y[r]=project<mode!='B'>(w[r],a);
    }
}

static int weight(const Block& b,int g,int j) {
    return (b.w[32*(g/2)+j]>>(4*(g%2)))&15;
}
static void verify(const Row* w,float* x) {
    float a[rows],b[rows],c[rows];
    run<'A'>(w,x,a); run<'X'>(w,x,b);
    if(memcmp(a,b,sizeof(a))) std::abort();
    run<'B'>(w,x,b); run<'C'>(w,x,c);
    if(memcmp(b,c,sizeof(b))) std::abort();
    double err=0,ref=0,maxerr=0;
    for(int r=0;r<rows;++r) {
        double y=0,mag=0;
        for(int k=0;k<8;++k) for(int g=0;g<8;++g) {
            const Block& p=w[r].b[k];
            int s=g<4?p.s[g]&63:(p.s[g+4]&15)+16*(p.s[g-4]>>6);
            int m=g<4?p.s[g+4]&63:(p.s[g+4]>>4)+16*(p.s[g]>>6);
            auto input=x+256*k+32*g;
            float mx=0;
            for(int j=0;j<32;++j) mx=std::max(mx,std::abs(input[j]));
            float d=mx/127.f;
            for(int j=0;j<32;++j) {
                double v=double(_cvtsh_ss(p.d))*s*weight(p,g,j)-double(_cvtsh_ss(p.m))*m;
                double term=v*_cvtsh_ss(_cvtss_sh(d,0))*(d?std::lround(input[j]/d):0L);
                y+=term; mag+=std::abs(term);
            }
        }
        if(!std::isfinite(b[r]) || std::abs(b[r]-y)>2e-6*mag) std::abort();
        maxerr=std::max(maxerr,std::abs(b[r]-y));
        err+=(b[r]-y)*(b[r]-y); ref+=y*y;
    }
    printf("max %.9g rel %.9g\n",maxerr,ref?std::sqrt(err/ref):0.);
}

// One input feeds both projections. No SiLU or pool synchronization here.
template<char mode>
__attribute__((noinline)) static void pair_gu(const Row* w,const float* x,float* y) {
    alignas(32) uint8_t q[2336];
    Act a[8];
    if constexpr(mode=='A'||mode=='P') quantize_q8_K_avx2(x,q,2048);
    else for(int k=0;k<8;++k) prepare_vector(x+256*k,a[k]);
    for(int r=0;r<rows;++r) {
        if constexpr(mode=='P'||mode=='Q') {
            if(r+1<rows) for(int line=0;line<18;++line) {
                _mm_prefetch((const char*)(w+r+1)+64*line,_MM_HINT_T0);
                _mm_prefetch((const char*)(w+rows+r+1)+64*line,_MM_HINT_T0);
            }
        }
        if constexpr(mode=='A'||mode=='P') {
            dot_q4_K_q8_K_opt(2048,y+r,w+r,q);
            dot_q4_K_q8_K_opt(2048,y+rows+r,w+rows+r,q);
        } else {
            y[r]=project<true>(w[r],a);
            y[rows+r]=project<true>(w[rows+r],a);
        }
    }
}

int main(int argc,char** argv) {
    std::mt19937 rng(418);
    constexpr int count=128;
    std::vector<Row> w(count*rows);
    float x[count][2048];
    if(argc!=2) return 2;
    FILE* fp=std::fopen(argv[1],"rb");
    if(!fp) return 3;
    for(int i=0;i<count;++i) {
        int expert=148+i/2;
        if(std::fseek(fp,(i%2?9508437248L:9354222848L)+expert*rows*sizeof(Row),SEEK_SET) ||
           std::fread(w.data()+i*rows,sizeof(Row),rows,fp)!=rows) return 4;
    }
    std::fclose(fp);
    for(auto& a:x) for(float& v:a) v=(int(rng()%65536)-32768)/8192.f;
    for(auto& input:x) for(int k=0;k<2048;k+=256) {
        Act p,q;
        prepare(input+k,p);
        prepare_vector(input+k,q);
        if(memcmp(&p,&q,sizeof(p))) std::abort();
    }
    verify(w.data(),x[0]);
    float edge[2048]={};
    verify(w.data(),edge);
    for(int j=0;j<2048;++j) edge[j]=j%32==0?127.f:(j%32-16)+0.5f;
    verify(w.data(),edge);
    for(int i=1;i<count;++i) verify(w.data()+rows*i,x[i]);
    for(int i=0;i<count;i+=2) {
        const Row* w0=w.data()+i*rows;
        float ref[2*rows],v[2*rows];
        for(int j=0;j<2;++j) run<'A'>(w0+j*rows,x[i],ref+j*rows);
        pair_gu<'A'>(w0,x[i],v);
        if(memcmp(ref,v,sizeof(v))) std::abort();
        pair_gu<'P'>(w0,x[i],v);
        if(memcmp(ref,v,sizeof(v))) std::abort();
        for(int j=0;j<2;++j) run<'C'>(w0+j*rows,x[i],ref+j*rows);
        pair_gu<'C'>(w0,x[i],v);
        if(memcmp(ref,v,sizeof(v))) std::abort();
        pair_gu<'Q'>(w0,x[i],v);
        if(memcmp(ref,v,sizeof(v))) std::abort();
    }
    constexpr int jobs=60, passes=60;
    for(int workers:{1,6}) {
        std::barrier ready(workers);
        double checks[3][6]={};
        double seconds[6]={};
        auto worker=[&](int id) {
            cpu_set_t cpus;
            CPU_ZERO(&cpus);
            CPU_SET(workers==1?3:id,&cpus);
            if(pthread_setaffinity_np(pthread_self(),sizeof(cpus),&cpus)) std::abort();
            alignas(64) float y[2*rows]={};
            for(int rep=0;rep<3;++rep) {
                for(char mode:"APCQQCPA") {
                    if(!mode) break;
                    ready.arrive_and_wait();
                    auto start=std::chrono::steady_clock::now();
                    double sum=0;
                    for(int pass=0;pass<passes;++pass) for(int i=id;i<jobs;i+=workers) {
                        auto input=x[(i+pass)%count];
                        auto src=w.data()+2*i*rows;
                        if(mode=='A') pair_gu<'A'>(src,input,y);
                        else if(mode=='P') pair_gu<'P'>(src,input,y);
                        else if(mode=='C') pair_gu<'C'>(src,input,y);
                        else pair_gu<'Q'>(src,input,y);
                        sum+=y[i]+y[rows+i];
                    }
                    auto end=std::chrono::steady_clock::now();
                    seconds[id]=std::chrono::duration<double>(end-start).count();
                    int index=(mode=='A'||mode=='P')?0:1;
                    if(!std::isfinite(sum)) std::abort();
                    if(checks[index][id] && checks[index][id]!=sum) std::abort();
                    checks[index][id]=sum;
                    ready.arrive_and_wait();
                    if(!id) {
                        auto elapsed=*std::max_element(seconds,seconds+workers);
                        printf("pool %d %d %c %.4f\n",workers,rep,mode,1e6*elapsed/(jobs*passes));
                        fflush(stdout);
                    }
                }
            }
        };
        std::vector<std::thread> pool;
        for(int id=0;id<workers;++id) pool.emplace_back(worker,id);
        for(auto& thread:pool) thread.join();
    }
}
