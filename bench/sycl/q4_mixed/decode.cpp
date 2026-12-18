#include <sycl/sycl.hpp>
#include <array>
#include <sycl/ext/intel/math.hpp>
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using Byte=uint8_t;
constexpr int rows=512, n=2048, jobs=64, passes=64;
constexpr int q4=1152,q6=1680,q8=2176;
struct Matrix {
    int stride;
    std::vector<Byte> data;
    Matrix(FILE* fp,long offset,int bytes):stride(bytes),data(jobs*rows*bytes) {
        if(!fp || fseek(fp,offset+148L*rows*bytes,SEEK_SET) ||
           fread(data.data(),1,data.size(),fp)!=data.size()) std::abort();
    }
    const Byte* at(int id,int r=0) const { return data.data()+(id*rows+r)*stride; }
};
struct Pair {const Matrix& g; const Matrix& u;};
static double half(const Byte* p) {
    uint16_t d;
    memcpy(&d,p,2);
    return _cvtsh_ss(d);
}
// Independent scalar decoding of each weight and the actual quantized input.
static double value(const Byte* w,int bytes,int j) {
    if(bytes==q8) {
        w+=34*(j/32);
        return half(w)*int8_t(w[2+j%32]);
    }
    w+=(bytes/8)*(j/256);
    int i=j%256;
    if(bytes==q4) {
        int g=i/32;
        auto s=w+4;
        int scale=g<4?s[g]&63:(s[g+4]&15)+16*(s[g-4]>>6);
        int min=g<4?s[g+4]&63:(s[g+4]>>4)+16*(s[g]>>6);
        int code=(w[16+32*(g/2)+i%32]>>(4*(g%2)))&15;
        return half(w)*scale*code-half(w+2)*min;
    }
    int lane=i%32, part=i/128, group=(i/32)%4;
    int lo=(w[64*part+32*(group%2)+lane]>>(4*(group/2)))&15;
    int hi=(w[128+32*part+lane]>>(2*group))&3;
    return half(w+208)*int8_t(w[192+i/16])*(lo+16*hi-32);
}

struct Activation {
    int8_t x[n];
    float scale[n/32];
    int16_t sum[n/16];
};
static float fp16(const Byte* p) {
    uint16_t bits;
    __builtin_memcpy(&bits,p,2);
#ifdef __SYCL_DEVICE_ONLY__
    return float(sycl::bit_cast<sycl::half>(bits));
#else
    return _cvtsh_ss(bits);
#endif
}
static unsigned word(const void* p) {
    unsigned x;
    __builtin_memcpy(&x,p,4);
    return x;
}
static int dot4(unsigned x,unsigned y) {
    int t=0;
    #pragma unroll
    for(int j=0;j<4;++j) t+=int8_t(x>>(8*j))*int8_t(y>>(8*j));
    return t;
}
// A lane handles one group of 16 weights per K block. Explicit reduction
// order is shared with the host. Code extraction is checked separately.
static sycl::uint4 plane(const Byte* p,bool odd) {
    sycl::uint4 raw;
    const Byte* base=(const Byte*)__builtin_assume_aligned(p-(odd?2:0),4);
    __builtin_memcpy(&raw,base,16);
    if(!odd) return raw;
    return (raw>>16)|(sycl::uint4(raw[1],raw[2],raw[3],word(base+16))<<16);
}
template<int F,bool sums=false,bool aligned=false,bool wide_w=false,bool wide_x=false,
         bool fix_low=false,bool fix_high=false>
static float partial(const Byte* w,const Activation& a,int l) {
    float acc=0;
    int g=l/2, start=(l%2)*16;
    for(int k=0;k<8;++k,w+=F/8) {
        int dot=0,sum=0;
        if constexpr(sums) sum=a.sum[k*16+l];
        if constexpr(aligned) {
            if constexpr(F==q4) w=(const Byte*)__builtin_assume_aligned(w,4);
            else w=(const Byte*)__builtin_assume_aligned(w,2);
        }
        sycl::uint4 xs,lo,hi;
        if constexpr(wide_x) __builtin_memcpy(&xs,a.x+k*256+16*l,16);
        if constexpr(wide_w && F==q8) lo=plane(w+34*g+2+start,g%2==0);
        if constexpr(wide_w && F==q4)
            __builtin_memcpy(&lo,w+16+32*(g/2)+start,16);
        if constexpr(wide_w && F==q6) {
            if constexpr(fix_low) lo=plane(w+64*(l/8)+32*(g%2)+start,k%2);
            else __builtin_memcpy(&lo,w+64*(l/8)+32*(g%2)+start,16);
            if constexpr(fix_high) hi=plane(w+128+32*(l/8)+start,k%2);
            else __builtin_memcpy(&hi,w+128+32*(l/8)+start,16);
        }
        #pragma unroll
        for(int j=0;j<16;j+=4) {
            int pos=start+j;
            unsigned v;
            if constexpr(F==q8) v=wide_w?lo[j/4]:word(w+34*g+2+pos);
            if constexpr(F==q4) v=((wide_w?lo[j/4]:word(w+16+32*(g/2)+pos))>>(4*(g%2)))&0x0f0f0f0fu;
            if constexpr(F==q6) {
                unsigned low=wide_w?lo[j/4]:word(w+64*(l/8)+32*(g%2)+pos);
                unsigned high=wide_w?hi[j/4]:word(w+128+32*(l/8)+pos);
                v=((low>>(4*((g/2)%2)))&0x0f0f0f0fu)|
                  (((high>>(2*(g%4)))&0x03030303u)<<4);
            }
            unsigned x=wide_x?xs[j/4]:word(a.x+k*256+16*l+j);
            dot+=dot4(v,x);
            if constexpr(F!=q8 && !sums) sum+=dot4(0x01010101u,x);
        }
        float z;
        if constexpr(F==q8) z=fp16(w+34*g)*dot;
        if constexpr(F==q6) z=fp16(w+208)*(int8_t(w[192+l])*(dot-32*sum));
        if constexpr(F==q4) {
            int s=g<4?w[4+g]&63:(w[g]>>6)*16+(w[8+g]&15);
            int m=g<4?w[8+g]&63:(w[4+g]>>6)*16+(w[8+g]>>4);
            z=fp16(w)*(s*dot)-fp16(w+2)*(m*sum);
        }
        acc=sycl::fma(z,a.scale[8*k+g],acc);
    }
    return acc;
}
constexpr int count=jobs*2*rows;
struct Route {
    int expert, first, width;
};
constexpr int tokens=8;
struct Routing {
    Route single[jobs]{}, pair[jobs]{}, group[32]{};
    int pairs=0;
    Routing() {
        int i=0;
        int heavy[]={8,7,6,5,4,3,2,2,2,2,2};
        for(int e=0;e<32;++e) {
            int width=e<11?heavy[e]:1;
            if(i+width>jobs) std::abort();
            group[e]={e,i,width};
            for(int t=0;t<width;++t) {
                single[i+t]={e,i+t,1};
                if(!(t%2)) pair[pairs++]={e,i+t,std::min(2,width-t)};
            }
            i+=width;
        }
        if(i!=jobs) std::abort();
    }
};
// Each subgroup uses one weight row for one or two input tokens.
template<int F,int T>
static void routed_row(const Byte* w,const Activation* a,Route rt,
                       sycl::sub_group sg,float* out,int pos) {
    int l=sg.get_local_linear_id(),g=l/2,start=16*(l%2);
    float acc[T]={};
    for(int k=0;k<8;++k,w+=F/8) {
        sycl::uint4 packed;
        int sc=1,mn=0;
        float d,m=0;
        if constexpr(F==q4) {
            __builtin_memcpy(&packed,__builtin_assume_aligned(w+16+32*(g/2)+start,4),16);
            packed=(packed>>(4*(g%2)))&0x0f0f0f0fu;
            sc=g<4?w[4+g]&63:(w[g]>>6)*16+(w[8+g]&15);
            mn=g<4?w[8+g]&63:(w[4+g]>>6)*16+(w[8+g]>>4);
            d=fp16(w); m=fp16(w+2);
        } else {
            packed=plane(w+34*g+2+start,g%2==0);
            d=fp16(w+34*g);
        }
        #pragma unroll
        for(int t=0;t<T;++t) {
            const auto& x=a[(rt.first+t)%tokens];
            int dot=0;
            #pragma unroll
            for(int j=0;j<4;++j) dot+=dot4(packed[j],word(x.x+256*k+16*l+4*j));
            float v=d*(sc*dot);
            if constexpr(F==q4) v-=m*(mn*x.sum[16*k+l]);
            acc[t]=sycl::fma(v,x.scale[8*k+g],acc[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<T;++t) {
        for(int d=8;d;d/=2) acc[t]+=sycl::permute_group_by_xor(sg,acc[t],d);
        if(!l) out[(rt.first+t)*2*rows+pos]=acc[t];
    }
}
template<int G,bool share>
static void decode(sycl::queue& q,const Byte* data,const Activation* x,float* out,const Routing* route,int tiles) {
    q.parallel_for(sycl::nd_range<1>(tiles*rows*2*16,128),[=](sycl::nd_item<1> it)
                   [[sycl::reqd_sub_group_size(16)]] {
        auto sg=it.get_sub_group();
        int i=it.get_global_linear_id()/16, tile=i/(rows*2), pos=i%(rows*2);
        Route rt=share?route->pair[tile]:route->single[tile];
        auto base=data+rt.expert*rows*(G+q8);
        if(pos<rows) {
            auto w=base+pos*G;
            if(share&&rt.width==2) routed_row<G,2>(w,x,rt,sg,out,pos);
            else routed_row<G,1>(w,x,rt,sg,out,pos);
        } else {
            auto w=base+rows*G+(pos-rows)*q8;
            if(share&&rt.width==2) routed_row<q8,2>(w,x,rt,sg,out,pos);
            else routed_row<q8,1>(w,x,rt,sg,out,pos);
        }
    });
}
// Negative exponent only. Reduce to +/-ln(2)/2 and reconstruct
// with an exact binary power. The tail below exp(-87) is negligible
// at the absolute error floor used by this component.
static float gated(float g,float u) {
    float x=-sycl::fabs(g);
    x=sycl::fmax(x,-87.f);
    int k=int(sycl::rint(x*1.4426950408889634f));
    float r=sycl::fma(float(k),-0.693145751953125f,x);
    r=sycl::fma(float(k),-1.4286068203094172e-6f,r);
    float p=1.f/40320;
    p=sycl::fma(p,r,1.f/5040);
    p=sycl::fma(p,r,1.f/720);
    p=sycl::fma(p,r,1.f/120);
    p=sycl::fma(p,r,1.f/24);
    p=sycl::fma(p,r,1.f/6);
    p=sycl::fma(p,r,.5f);
    p=sycl::fma(p,r,1.f);
    p=sycl::fma(p,r,1.f);
    float e=p*sycl::bit_cast<float>(unsigned(k+127)<<23);
    float top=g>=0?g:g*e;
#ifdef __SYCL_DEVICE_ONLY__
    float v=sycl::ext::intel::math::fdiv_rn(top,1.f+e);
#else
    float v=top/(1.f+e);
#endif
    return v*u;
}
static void finish(sycl::queue& q,const float* y,float* z) {
    q.parallel_for(sycl::range<1>(count/2),[=](sycl::id<1> id) {
        int i=id[0],a=i/rows*(2*rows)+i%rows;
        z[i]=gated(y[a],y[a+rows]);
    });
}
#include "host.inc"
static void prepare_gpu(sycl::queue& q,const float* src,Activation* out) {
    q.parallel_for(sycl::nd_range<1>(tokens*n/2,128),[=](sycl::nd_item<1> it)
                   [[sycl::reqd_sub_group_size(16)]] {
        auto sg=it.get_sub_group();
        int l=sg.get_local_linear_id(),i=it.get_global_linear_id()/16;
        int id=i/64,g=i%64;
        float a=src[i*32+l],b=src[i*32+l+16];
        float mx=sycl::reduce_over_group(sg,sycl::fmax(sycl::fabs(a),sycl::fabs(b)),sycl::maximum<float>());
        float mul=mx==0?0.f:sycl::ext::intel::math::fdiv_rn(127.f,mx);
        int lo=int(sycl::rint(a*mul)),hi=int(sycl::rint(b*mul));
        out[id].x[g*32+l]=lo;
        out[id].x[g*32+l+16]=hi;
        int s=sycl::reduce_over_group(sg,lo,sycl::plus<int>());
        int t=sycl::reduce_over_group(sg,hi,sycl::plus<int>());
        if(!l) {
            out[id].scale[g]=float(sycl::half(sycl::ext::intel::math::fdiv_rn(mx,127.f)));
            out[id].sum[g*2]=s;
            out[id].sum[g*2+1]=t;
        }
    });
}
static void validate(const Routing& plan,Pair m,const Activation* x,const float* y) {
    double worst=0;
    for(int i=0;i<count;++i) {
        int id=i/(2*rows);
        auto& mat=(i/rows)%2?m.u:m.g;
        auto row=mat.at(plan.single[id].expert,i%rows);
        id%=tokens;
        float lane[16];
        for(int l=0;l<16;++l) {
            lane[l]=mat.stride==q8?partial<q8>(row,x[id],l):
                    mat.stride==q4?partial<q4>(row,x[id],l):partial<q6>(row,x[id],l);
        }
        for(int d=8;d;d/=2) for(int j=0;j<d;++j) lane[j]+=lane[j+d];
        double ref=0,mag=0;
        for(int j=0;j<n;++j) {
            double v=value(row,mat.stride,j)*x[id].x[j]*x[id].scale[j/32];
            ref+=v; mag+=std::abs(v);
        }
        double err=std::abs(ref-y[i]);
        if(!std::isfinite(err)||err>2e-6*mag||memcmp(y+i,lane,4)) {
            fprintf(stderr,"mismatch %d stride %d GPU %a CPU %a ref %.12g mag %.12g\n",
                    i,mat.stride,y[i],lane[0],ref,mag);
            std::exit(5);
        }
        if(mag) worst=std::max(worst,err/mag);
    }
    printf("checked %d %d %d %.9g\n",m.g.stride,m.u.stride,count,worst);
}
// Replay G23's Q8_0 arithmetic independently, tracking error vs the
// same exact input and weight codes as the new 16-lane grouping.
struct Legacy {
    int changed=0;
    double worst=0,old_sse=0,new_sse=0,signal=0;
    void check(const Byte* w,const Activation& a,float old,float current) {
        float lane[8]={};
        double exact=0,mag=0;
        for(int g=0;g<n/32;++g,w+=34) {
            float d=fp16(w)*a.scale[g];
            for(int l=0;l<8;++l) {
                int dot=0;
                for(int j=4*l;j<4*l+4;++j) {
                    int t=int8_t(w[2+j])*a.x[32*g+j];
                    dot+=t;
                    mag+=std::abs(double(d)*t);
                }
                exact+=double(d)*dot;
                lane[l]=std::fma(d,float(dot),lane[l]);
            }
        }
        for(int d=4;d;d/=2) for(int j=0;j<d;++j) lane[j]+=lane[j+d];
        if(memcmp(&old,lane,4)||!std::isfinite(old)||std::abs(old-exact)>2e-6*mag) {
            fprintf(stderr,"legacy mismatch %a %a %.12g\n",old,lane[0],exact);
            std::exit(11);
        }
        changed+=memcmp(&old,&current,4)!=0;
        worst=std::max(worst,std::abs(double(old)-current));
        old_sse+=(old-exact)*(old-exact);
        new_sse+=(current-exact)*(current-exact);
        signal+=exact*exact;
    }
};
int main(int argc,char** argv) {
    if(argc!=4) return 2;
    const bool trace=!strcmp(argv[3],"trace");
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list e){
        for(auto ex:e) std::rethrow_exception(ex);
    },sycl::property::queue::in_order{});
    auto name=q.get_device().get_info<sycl::info::device::name>();
    printf("device %s\n",name.c_str());
    if(name.find("B570")==std::string::npos) return 3;
    auto t=fopen(argv[1],"rb"),s=fopen(argv[2],"rb");

    Matrix g(t,6200838144L,q8),u(t,6489270272L,q8);
    Matrix gate(s,5005455328L,q4);
    fclose(s); fclose(t);
    Pair arms[]={{g,u},{gate,u}};
    Routing plan{};
    printf("routed %d %d %d\n",tokens,jobs,plan.pairs);
    auto route=sycl::malloc_device<Routing>(1,q);
    if(!route) return 4;
    q.memcpy(route,&plan,sizeof(plan)).wait_and_throw();
    auto launch=std::array{decode<q8,false>,decode<q4,false>,decode<q8,true>,decode<q4,true>};
    Activation inputs[tokens],readback[tokens];
    std::vector<float> source(tokens*n);
    std::mt19937 rng(418);
    for(auto& v:source) v=(int(rng()%65536)-32768)/8192.f;
    for(int i=0;i<32;++i) {
        source[i]=0;
        source[i+32]=i==0?127.f:float(i-16)+.5f;
    }
    for(int i=0;i<tokens;++i) prepare_cpu(source.data()+i*n,inputs[i]);
    auto x=sycl::malloc_device<Activation>(tokens,q);
    auto raw=sycl::malloc_device<float>(source.size(),q);
    auto out=sycl::malloc_device<float>(count+32,q);
    if(!x||!out||!raw) return 4;
    q.memcpy(raw,source.data(),source.size()*4).wait_and_throw();
    prepare_gpu(q,raw,x);
    q.memcpy(readback,x,sizeof(inputs)).wait_and_throw();
    for(int i=0;i<tokens;++i) {
        auto a=(const Byte*)(inputs+i),b=(const Byte*)(readback+i);
        for(size_t j=0;j<sizeof(Activation);++j) if(a[j]!=b[j]) {
            fprintf(stderr,"input mismatch %d byte %zu cpu %d gpu %d\n",i,j,a[j],b[j]);
            return 8;
        }
    }
    auto z=sycl::malloc_device<float>(count/2+32,q);
    if(!z) return 4;
    std::vector<float> result(count/2+32);

    Legacy legacy;
    Byte* w[2];
    std::vector<float> y(count+32);
    for(int b=0;b<2;++b) {
        auto m=arms[b];
        size_t gs=m.g.stride*rows, us=m.u.stride*rows;
        std::vector<Byte> packed(jobs*(gs+us));
        for(int i=0;i<jobs;++i) {
            auto p=packed.data()+i*(gs+us);
            memcpy(p,m.g.at(i),gs);
            memcpy(p+gs,m.u.at(i),us);
        }
        w[b]=sycl::malloc_device<Byte>(packed.size(),q);
        if(!w[b]) return 4;
        q.memcpy(w[b],packed.data(),packed.size()).wait_and_throw();
        for(int f=0;f<2;++f) {
            q.memset(out,255,y.size()*4);
            launch[b+2*f](q,w[b],x,out,route,f?plan.pairs:jobs);
            q.memcpy(y.data(),out,y.size()*4).wait_and_throw();
            for(int i=count;i<count+32;++i) if(word(&y[i])!=~0u) return 6;
            validate(plan,m,inputs,y.data());
            q.memset(z,255,result.size()*4);
            finish(q,out,z);
            q.memcpy(result.data(),z,result.size()*4).wait_and_throw();
            for(int i=count/2;i<count/2+32;++i) if(word(&result[i])!=~0u) return 12;
            double worst=0;
            for(int i=0;i<count/2;++i) {
                int a=i/rows*(2*rows)+i%rows;
                float g0=y[a],u0=y[a+rows],cpu=gated(g0,u0);
                double ref=double(g0)/(1+std::exp(-double(g0)))*u0;
                double err=std::abs(result[i]-ref)/std::max(1.e-7,std::abs(ref));
                if(!std::isfinite(err)||err>5.e-7||memcmp(&cpu,&result[i],4)) {
                    fprintf(stderr,"gate mismatch b%d f%d i%d g %a u %a cpu %a gpu %a ref %.12g err %.9g\n",
                            b,f,i,g0,u0,cpu,result[i],ref,err);
                    return 13;
                }
                worst=std::max(worst,err);
            }
            for(const auto rt:plan.group) {
                float ref[tokens*rows];
                routes[b+2*f](m,rt,inputs,ref);
                if(memcmp(ref,result.data()+rt.first*rows,rt.width*rows*sizeof(float))) {
                    fprintf(stderr,"route mismatch b%d f%d e%d\n",b,f,rt.expert);
                    return 16;
                }
            }
            printf("gate %d %d %.9g\n",b,f,worst);
        }
        for(int id=0;id<jobs;++id) {
            float cpu[2*rows],orig[2*rows],four[2*rows];
            int e=plan.single[id].expert;
            auto src=source.data()+(id%tokens)*n;
            (b?pair_cpu<3>:pair_cpu<2>)(m,e,src,cpu);
            float ff[2*rows];
            (b?gated_cpu<3>:gated_cpu<2>)(m,e,src,ff);
            if(memcmp(ff,result.data()+id*rows,rows*sizeof(float))) return 14;
            (b?vector_cpu<3>:vector_cpu<2>)(m,e,src,ff);
            for(int r=0;r<rows;++r) if(memcmp(ff+r,result.data()+id*rows+r,4)) {
                fprintf(stderr,"vector mismatch %d %d %d cpu %a gpu %a\n",b,id,r,ff[r],result[id*rows+r]);
                return 15;
            }
            if(!b) {
                pair_cpu<0>(m,e,src,orig);
                pair_cpu<1>(m,e,src,four);
                if(memcmp(orig,four,sizeof(orig))) return 9;
                for(int j=0;j<2*rows;++j)
                    legacy.check((j<rows?g:u).at(e,j%rows),inputs[id%tokens],orig[j],cpu[j]);
            }
            for(int j=0;j<2*rows;++j) if(memcmp(cpu+j,&y[id*2*rows+j],4)) {
                fprintf(stderr,"AVX2 mismatch %d expert %d row %d cpu %a gpu %a\n",
                        b,id,j,cpu[j],y[id*2*rows+j]);
                return 10;
            }
        }
    }
    printf("legacy %d/%d changed max %.9g relative L2 %.9g %.9g\n",
           legacy.changed,count,legacy.worst,std::sqrt(legacy.old_sse/legacy.signal),
           std::sqrt(legacy.new_sse/legacy.signal));
    auto step=[&](int b) {
        prepare_gpu(q,raw,x);
        launch[b](q,w[b%2],x,out,route,b>=2?plan.pairs:jobs);
        finish(q,out,z);
    };
    if(!trace) {
        for(int b=0;b<4;++b) for(int j=0;j<64;++j) step(b);
        q.wait_and_throw();
    }
    if(!trace) for(int r=0;r<3;++r) for(int b:{0,1,2,3,3,2,1,0}) {
        for(int j=0;j<4;++j) step(b);
        q.wait_and_throw();
        auto start=std::chrono::steady_clock::now();
        for(int j=0;j<passes;++j) step(b);
        q.wait_and_throw();
        double us=1e6*std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()/passes;
        printf("time %d %d %.4f\n",r,b,us);
    }
    for(auto p:w) sycl::free(p,q);
    sycl::free(route,q); sycl::free(z,q); sycl::free(raw,q); sycl::free(x,q); sycl::free(out,q);
    if(!trace) host_trials(arms[0],arms[1],source.data(),plan);
    printf("decode PASS\n");
}
