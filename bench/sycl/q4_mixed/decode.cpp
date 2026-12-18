#include <sycl/sycl.hpp>
#include <array>
#include "unbound.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include <numeric>
#include <atomic>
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
    explicit Matrix(const unbound::Projection& p):stride(p.bytes()/rows),
        data(p.data.begin(),p.data.begin()+32*p.bytes()) {}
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

template<int K> struct Quantized {
    int8_t x[K];
    float scale[K/32];
    int16_t sum[K/16];
};
using Activation=Quantized<n>;
using Hidden=Quantized<rows>;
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
         bool fix_low=false,bool fix_high=false,int K=n>
static float partial(const Byte* w,const Quantized<K>& a,int l) {
    float acc=0;
    int g=l/2, start=(l%2)*16;
    for(int k=0;k<K/256;++k,w+=F/8) {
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
    Route single[jobs]{}, tile[4][jobs]{}, group[32]{};
    int size[4]={};
    Routing() {
        int i=0;
        int heavy[]={8,7,6,5,4,3,2,2,2,2,2};
        for(int e=0;e<32;++e) {
            int width=e<11?heavy[e]:1;
            if(i+width>jobs) std::abort();
            group[e]={e,i,width};
            for(int t=0;t<width;++t) {
                single[i+t]={e,i+t,1};
            }
            for(int a=0;a<4;++a) {
                for(int t=0;t<width;) {
                    int take=1<<a;
                    while(take>width-t) take/=2;
                    tile[a][size[a]++]={e,i+t,take};
                    t+=take;
                }
            }
            i+=width;
        }
        if(i!=jobs) std::abort();
    }
};
// Each subgroup uses one weight row for a power-of-two token tile.
template<int F,int T,int K>
static void routed_row(const Byte* w,const Quantized<K>* a,Route rt,
                       sycl::sub_group sg,float* out,int pos) {
    int l=sg.get_local_linear_id(),g=l/2,start=16*(l%2);
    float acc[T]={};
    for(int k=0;k<K/256;++k,w+=F/8) {
        sycl::uint4 packed;
        int sc=1,mn=0;
        float d,m=0;
        if constexpr(F==q4) {
            __builtin_memcpy(&packed,__builtin_assume_aligned(w+16+32*(g/2)+start,4),16);
            packed=(packed>>(4*(g%2)))&0x0f0f0f0fu;
            sc=g<4?w[4+g]&63:(w[g]>>6)*16+(w[8+g]&15);
            mn=g<4?w[8+g]&63:(w[4+g]>>6)*16+(w[8+g]>>4);
            d=fp16(w); m=fp16(w+2);
        } else if constexpr(F==q6) {
            auto lo=plane(w+64*(l/8)+32*(g%2)+start,k%2);
            auto hi=plane(w+128+32*(l/8)+start,k%2);
            packed=((lo>>(4*((g/2)%2)))&0x0f0f0f0fu) |
                   (((hi>>(2*(g%4)))&0x03030303u)<<4);
            sc=int8_t(w[192+l]);
            d=fp16(w+208);
        } else {
            packed=plane(w+34*g+2+start,g%2==0);
            d=fp16(w+34*g);
        }
        #pragma unroll
        for(int t=0;t<T;++t) {
            const auto& x=a[K==n?(rt.first+t)%tokens:rt.first+t];
            int dot=0;
            #pragma unroll
            for(int j=0;j<4;++j) dot+=dot4(packed[j],word(x.x+256*k+16*l+4*j));
            if constexpr(F==q6) dot-=32*x.sum[16*k+l];
            float v=d*(sc*dot);
            if constexpr(F==q4) v-=m*(mn*x.sum[16*k+l]);
            acc[t]=sycl::fma(v,x.scale[8*k+g],acc[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<T;++t) {
        for(int d=8;d;d/=2) acc[t]+=sycl::permute_group_by_xor(sg,acc[t],d);
        if(!l) out[(rt.first+t)*(K==n?2*rows:n)+pos]=acc[t];
    }
}
template<int G,int max_width,int K>
static void tile_row(const Byte* w,const Quantized<K>* x,Route rt,sycl::sub_group sg,float* out,int pos) {
    if(max_width>=8&&rt.width==8) routed_row<G,8>(w,x,rt,sg,out,pos);
    else if(max_width>=4&&rt.width==4) routed_row<G,4>(w,x,rt,sg,out,pos);
    else if(max_width>=2&&rt.width==2) routed_row<G,2>(w,x,rt,sg,out,pos);
    else routed_row<G,1>(w,x,rt,sg,out,pos);
}
template<int A,int G>
static void decode(sycl::queue& q,const Byte* data,const Activation* x,float* out,const Routing* route,int tiles,int stride) {
    q.parallel_for(sycl::nd_range<1>(tiles*rows*2*16,128),[=](sycl::nd_item<1> it)
                   [[sycl::reqd_sub_group_size(16)]] {
        auto sg=it.get_sub_group();
        int i=it.get_global_linear_id()/16, tile=i/(rows*2), pos=i%(rows*2);
        Route rt=route->tile[A][tile];
        auto base=data+rt.expert*stride;
        if(pos<rows) tile_row<G,1<<A>(base+pos*G,x,rt,sg,out,pos);
        else tile_row<q8,1<<A>(base+rows*G+(pos-rows)*q8,x,rt,sg,out,pos);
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
static void finish(sycl::queue& q,const float* y,float* z,const int* start=nullptr,const int* groups=nullptr) {
    q.parallel_for(sycl::range<1>(count/2),[=](sycl::id<1> id) {
        int i=id[0],a=i/rows*(2*rows)+i%rows;
        if(start && (i/rows<start[0] || i/rows>=start[*groups])) return;
        z[i]=gated(y[a],y[a+rows]);
    });
}
#include "host.inc"
template<bool Fuse=false,int K>
static void prepare_gpu(sycl::queue& q,const float* src,Quantized<K>* out,int batch=tokens,const int* start=nullptr,const int* groups=nullptr) {
    q.parallel_for(sycl::nd_range<1>(batch*K/2,128),[=](sycl::nd_item<1> it)
                   [[sycl::reqd_sub_group_size(16)]] {
        auto sg=it.get_sub_group();
        int l=sg.get_local_linear_id(),i=it.get_global_linear_id()/16;
        int id=i/(K/32),g=i%(K/32);
        if(start && (id<start[0]||id>=start[*groups])) return;
        float a,b;
        if constexpr(Fuse) {
            static_assert(K==rows);
            int offset=id*(2*rows)+g*32+l;
            a=gated(src[offset],src[offset+rows]);
            b=gated(src[offset+16],src[offset+rows+16]);
        } else {
            a=src[i*32+l];
            b=src[i*32+l+16];
        }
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
#include "down.inc"
#include "paired.inc"
#include "dynamic.inc"
#include "strata/kernels/verify_kernels.hpp"
#include <sycl/ext/oneapi/experimental/graph.hpp>
namespace graph_api = sycl::ext::oneapi::experimental;
#include "prefill.inc"
int main(int argc,char** argv) {
    if(argc!=4) return 2;
    unbound::Weights model(argv[1],argv[2]);
    if(!strcmp(argv[3],"payload")) {
        const auto reject=[](auto fn) {
            try { fn(); } catch(const std::logic_error&) { return; }
            throw std::runtime_error("unexpected acceptance");
        };
        auto first=model.layer(0,true);
        reject([&]{model.layer(40,true);});
        reject([&]{first.pack(255,2,{});});
        reject([&]{first.pack(0,1,{});});
        reject([&]{first.roles[1].expert(256);});
        strata::TensorInfo info{"gate",{2048,512,256},12,0};
        auto len=first.roles[0].data.size();
        unbound::check(info,0,12,len);
        reject([&]{unbound::check(info,0,8,len);});
        reject([&]{unbound::check(info,2,12,len);});
        reject([&]{unbound::check(info,0,12,len-1);});
        info.offset=UINT64_MAX-31;
        reject([&]{unbound::check(info,0,12,len);});
        size_t total=0;
        for(int l=0;l<40;++l) {
            auto mixed=model.layer(l,true);
            std::vector<Byte> batch(mixed.bytes()*16);
            for(int i=0;i<256;i+=16) {
                mixed.pack(i,16,batch);
                if(fwrite(batch.data(),1,batch.size(),stdout)!=batch.size()) return 44;
                total+=batch.size();
            }
        }
        return total==20348665856ull && !fflush(stdout)?0:45;
    }
    bool trace=!strcmp(argv[3],"trace")||!strcmp(argv[3],"pf_trace");
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list e){
        for(auto ex:e) std::rethrow_exception(ex);
    },sycl::property::queue::in_order{});
    auto name=q.get_device().get_info<sycl::info::device::name>();
    printf("device %s\n",name.c_str());
    if(name.find("B570")==std::string::npos) return 3;


    if(trace && !strcmp(argv[3],"pf_trace")) return prefill_check(q,model,true);
    if(!strcmp(argv[3],"pf_clean")) return prefill_check(q,model,false);
    Routing plan{};
    printf("routed %d %d %d %d\n",plan.size[0],plan.size[1],plan.size[2],plan.size[3]);
    auto route=sycl::malloc_device<Routing>(1,q);
    if(!route) return 4;
    q.memcpy(route,&plan,sizeof(plan)).wait_and_throw();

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


    Byte* weights[2];
    for(int b=0;b<2;++b) {
        weights[b]=sycl::malloc_device<Byte>(32*rows*((b?q4:q8)+q8+q6),q);
        if(!weights[b]) return 4;
    }
    std::vector<float> y(count+32);
    auto hx=sycl::malloc_device<Hidden>(jobs,q);
    auto down_y=sycl::malloc_device<float>(jobs*n+32,q);
    if(!hx||!down_y) return 4;
    namespace prod=strata::kernels;
    auto md=sycl::malloc_device<DevicePlan>(2,q);
    auto did=sycl::malloc_device<int>(jobs,q);
    auto res=sycl::malloc_device<int>(256,q);
    auto flag=sycl::malloc_device<uint32_t>(1,q);
    if(!did||!res||!flag) return 31;
    int slots[256],ids[jobs];
    for(int i=0;i<256;++i) slots[i]=i<32?i:-1;
    for(int i=0;i<jobs;++i) ids[((i*5+3)%8)*8+((i/8*3+1)%8)]=plan.single[i].expert;
    q.memcpy(did,ids,sizeof(ids));
    q.memcpy(res,slots,sizeof(slots));
    auto qx=sycl::malloc_device<Byte>(tokens*n/32*36,q);
    auto tmp=sycl::malloc_device<Byte>(prod::native_expert_scratch_bytes(jobs,rows),q);
    if(!md||!qx||!tmp) return 25;
    for(int layer:{0,4}) {
      int d=layer?q4:q6;
      auto mixed_layer=model.layer(layer,true);
      std::vector<float> expected[2];

      for(int b=0;b<2;++b) {
        auto w=weights[b];
        auto layout=model.layer(layer,b!=0);
        Matrix g(layout.roles[0]),u(layout.roles[1]),dn(layout.roles[2]);
        Pair m{g,u};
        size_t gs=m.g.stride*rows, us=m.u.stride*rows;
        int stride=gs+us+d*rows;
        if(layout.bytes()!=size_t(stride)) return 46;
        std::vector<Byte> packed(32*stride);
        layout.pack(0,32,packed);
        q.memcpy(w,packed.data(),packed.size()).wait_and_throw();
        {
            constexpr int f=2;
            q.memset(out,255,y.size()*4);
            (b?decode<f,q4>:decode<f,q8>)(q,w,x,out,route,plan.size[f],stride);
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
                (b?route_cpu<q4,32>:route_cpu<q8,32>)(m,rt,inputs,ref);
                if(memcmp(ref,result.data()+rt.first*rows,rt.width*rows*sizeof(float))) {
                    fprintf(stderr,"route mismatch b%d f%d e%d\n",b,f,rt.expert);
                    return 16;
                }
            }
            printf("gate %d %d %.9g\n",b,f,worst);
        }
        auto check=d==q4?check_down<q4>:check_down<q6>;
        if(!check(q,w,stride,z,hx,down_y,route,plan,dn,result.data(),expected[b])) return 21;
        std::vector<Hidden> baseline(jobs),joined(jobs);
        q.memcpy(baseline.data(),hx,jobs*sizeof(Hidden)).wait_and_throw();
        q.memset(hx,255,jobs*sizeof(Hidden));
        prepare_gpu<true>(q,out,hx,jobs);
        q.memcpy(joined.data(),hx,jobs*sizeof(Hidden)).wait_and_throw();
        if(memcmp(baseline.data(),joined.data(),jobs*sizeof(Hidden))) return 23;
      }
      auto layout=prod::native_expert_layout(8,d==q6?14:12,n,rows);
      if(layout.bytes!=size_t(rows*(2*q8+d))) return 26;
      Matrix g(mixed_layer.roles[0]),u(mixed_layer.roles[1]),dn(mixed_layer.roles[2]);
      Pair mixed{g,u};
      std::vector<float> cpu(jobs*n),verify(jobs*n+32),combined(jobs*n);
      for(int i=0;i<jobs;++i) cpu_row(mixed,dn,inputs,ids[i],i/8,cpu.data()+i*n);
      for(int nt=1;nt<=tokens;++nt) {
        if(!trace && nt!=tokens) continue;
        std::vector<graph_api::command_graph<graph_api::graph_state::executable>> graphs;
        std::vector<float> native_hits;
        for(int mode=0;mode<5;++mode) {
          int cap=nt*8;

          DevicePlan tables[2];
          for(int b=0;b<2;++b) {
              int stride=rows*((b?q4:q8)+q8+d);
              tables[b]=make_plan(mode,cap,ids,weights[b],stride);
              if(mode) {
                  q.memcpy(md+b,&tables[b],sizeof(DevicePlan)).wait_and_throw();
              } else {
                  q.memset(flag,0,4);
                  q.memset(md+b,0,sizeof(DevicePlan));
                  prod::resident_plan(did,cap,8,res,256,weights[b],nullptr,stride,
                      reinterpret_cast<int*>(md+b),jobs,nullptr,0,&q,flag);
                  DevicePlan read;
                  uint32_t err;
                  q.memcpy(&err,flag,4);
                  q.memcpy(&read,md+b,sizeof(read)).wait_and_throw();
                  if(err||memcmp(&read,&tables[b],offsetof(DevicePlan,start2)+sizeof(int))) return 32;
              }
          }
          auto direct=[&](int arm) {
              int b=arm!=0;
              if(!b) prod::quantize_q8_1_rows(raw,nt,n,qx,&q);
              else prepare_gpu(q,raw,x,nt);
              for(int part=0;part<2;++part) {
                  auto view=groups(md+b,part);
                  int grid=part?4:cap;
                  if(!b) {
                      prod::native_expert_grouped(layout,view.ptr,view.start,view.groups,
                          view.dst,view.tok,cap,cap,qx,tmp,down_y,&q,part?4:0);
                  } else {
                      int compact=std::min(grid,16);
                      int gu_grid=(arm==2||arm==4)?compact:grid;
                      int down_grid=arm>=3?compact:grid;
                      paired<q4>(q,view,gu_grid,x,out);
                      if(d==q6) {
                          prepare_gpu<true>(q,out,hx,cap,view.start,view.groups);
                          paired<q6>(q,view,down_grid,hx,down_y);
                      } else {
                          finish(q,out,z,view.start,view.groups);
                          prepare_gpu(q,z,hx,cap,view.start,view.groups);
                          paired<q4>(q,view,down_grid,hx,down_y);
                      }
                  }
              }
          };
          if(mode==0) for(int b=0;b<5;++b) {
              graph_api::command_graph graph(q.get_context(),q.get_device());
              graph.begin_recording(q);
              direct(b);
              graph.end_recording(q);
              graphs.push_back(graph.finalize());
          }
          auto step=[&](int b) { q.ext_oneapi_graph(graphs[b]); };
          std::vector<float> ref[5];
          for(int b=0;b<5;++b) {
              q.memset(down_y,255,verify.size()*4);
              direct(b);
              if(b) for(int i=0;i<cap;++i) if(owner(mode,ids[i])==2)
                  cpu_row(mixed,dn,inputs,ids[i],i/8,combined.data()+i*n);
              q.memcpy(verify.data(),down_y,verify.size()*4).wait_and_throw();
              for(size_t i=0;i<verify.size();++i) {
                  bool active=i<size_t(cap*n)&&owner(mode,ids[i/n])!=2;
                  if(!active && word(&verify[i])!=~0u) return 33;
                  if(active && !std::isfinite(verify[i])) return 34;
                  if(active && b) combined[i]=verify[i];
                  if(active && !b && mode && word(&verify[i])!=word(&native_hits[i])) {
                      fprintf(stderr,"native mismatch %d %d %d %zu %a %a\n",
                              layer,nt,mode,i,verify[i],native_hits[i]);
                      return 37;
                  }
              }
              if(b) for(int i=0;i<cap*n;++i) if(word(&combined[i])!=word(&cpu[i])) {
                  fprintf(stderr,"mismatch layer%d nt%d mode%d index%d got %a cpu %a\n",
                          layer,nt,mode,i,combined[i],cpu[i]);
                  return 35;
              }
              if(!b && !mode) native_hits=verify;
              ref[b]=verify;
              q.memset(down_y,255,verify.size()*4);
              step(b);
              q.memcpy(verify.data(),down_y,verify.size()*4).wait_and_throw();
              if(memcmp(verify.data(),ref[b].data(),verify.size()*4)) {
                  fprintf(stderr,"graph mismatch %d %d %d %d\n",layer,nt,mode,b);
                  return 38;
              }
          }
          printf("ownership %d %d %d %d %d %d\n",layer,nt,mode,tables[1].counts[0],
                 tables[1].counts[1],tables[1].counts[2]);
          if(nt!=tokens || mode!=2) continue;
          sycl::queue transfer(q.get_context(),q.get_device(),[](sycl::exception_list e) {
              for(auto ex:e) std::rethrow_exception(ex);
          },sycl::property::queue::in_order{});
          for(int b=0;b<2;++b) {
              const int stride=rows*((b?q4:q8)+q8+d);
              const size_t bytes=32*stride;
              auto host=sycl::malloc_host<Byte>(bytes,q);
              if(!host) return 39;
              q.memcpy(host,weights[b],bytes).wait_and_throw();
              DevicePlan previous=tables[b];
              for(int shift:{1,7,19,0}) {
                  auto current=tables[b];
                  for(int part=0;part<2;++part) {
                      auto ptr=part?current.ptr2:current.ptr;
                      for(int j=0;j<current.counts[2*part];++j) {
                          int e=(ptr[j]-(unsigned long long)weights[b])/stride;
                          if(e<0||e>=32) return 40;
                          ptr[j]=(unsigned long long)(weights[b]+((e+shift)%32)*stride);
                      }
                  }
                  // Reuse the same 32 slots. The prior graph has retired.
                  if(shift) transfer.memcpy(weights[b],host+(32-shift)*stride,shift*stride);
                  transfer.memcpy(weights[b]+shift*stride,host,(32-shift)*stride);
                  auto ready=transfer.memcpy(md+b,&current,sizeof(current));
                  q.ext_oneapi_submit_barrier({ready});
                  for(bool stale:{false,true}) {
                      if(stale) q.memcpy(md+b,&previous,sizeof(previous));
                      for(int arm=b;arm<(b?5:1);++arm) {
                          q.memset(down_y,255,verify.size()*4);
                          step(arm);
                          q.memcpy(verify.data(),down_y,verify.size()*4).wait_and_throw();
                          int changed=0;
                          for(int i=0;i<jobs;++i) {
                              bool active=owner(mode,ids[i])!=2;
                              bool diff=memcmp(verify.data()+i*n,ref[arm].data()+i*n,n*4);
                              if(diff!=(stale && active)) {
                                  fprintf(stderr,"slot mismatch %d %d %d %d %d\n",layer,arm,shift,stale,i);
                                  return 41;
                              }
                              changed+=diff;
                          }
                          for(int i=0;i<jobs*n;++i)
                              if(owner(mode,ids[i/n])!=2 && !std::isfinite(verify[i])) return 42;
                          if(memcmp(verify.data()+jobs*n,ref[arm].data()+jobs*n,32*4)) return 43;
                          printf("slot %d %d %d %d %d\n",layer,arm,shift,stale,changed);
                      }
                  }
                  transfer.wait_and_throw();
                  previous=current;
              }
              q.memcpy(md+b,&tables[b],sizeof(previous)).wait_and_throw();
              sycl::free(host,q);
          }
        }
      }
    }
    sycl::free(did,q); sycl::free(res,q); sycl::free(flag,q);
    sycl::free(md,q); sycl::free(qx,q); sycl::free(tmp,q);
    sycl::free(hx,q); sycl::free(down_y,q);

    for(void* ptr:std::array<void*,7>{weights[0],weights[1],x,raw,route,out,z}) sycl::free(ptr,q);
    puts("decode PASS");
}
