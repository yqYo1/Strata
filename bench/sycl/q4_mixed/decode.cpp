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
// A tag, never a byte count. SOA is restricted to 2048-wide up rows.
constexpr int q6soa=-6;
constexpr int stride_of(int format) { return format==q6soa?q6:format; }
struct Matrix {
    int stride;
    std::vector<Byte> data;
    explicit Matrix(const unbound::Projection& p):stride(p.bytes()/rows),
        data(p.data.begin(),p.data.begin()+32*p.bytes()) {}
    const Byte* at(int id,int r=0) const { return data.data()+(id*rows+r)*stride; }
};
static bool pack_up(Matrix& up, std::vector<Byte>& packed, size_t expert_bytes) {
    if(up.stride!=q6) return false;
    for(int e=0;e<32;++e) for(int r=0;r<rows;++r) {
        Byte* src=up.data.data()+(e*rows+r)*q6;
        Byte* dst=packed.data()+e*expert_bytes+rows*q4+r*q6;
        if(memcmp(src,dst,q6)) return false;
        for(int k=0;k<8;++k) {
            memcpy(dst+192*k,src+210*k,192);
            memcpy(dst+1536+16*k,src+210*k+192,16);
            memcpy(dst+1664+2*k,src+210*k+208,2);
        }
        for(int i=0;i<q6;++i) {
            int j=i%210,b=i/210;
            int pos=j<192?192*b+j:j<208?1536+16*b+j-192:1664+2*b+j-208;
            if(dst[pos]!=src[i]) return false;
        }
        memcpy(src,dst,q6);
    }
    return true;
}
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

#include "paired.inc"
#include "dynamic.inc"
#include "strata/kernels/verify_kernels.hpp"
#include <sycl/ext/oneapi/experimental/graph.hpp>
namespace graph_api = sycl::ext::oneapi::experimental;

int main(int argc,char** argv) {
    if(argc!=4) return 2;
    unbound::Weights model(argv[1],argv[2]);
    bool trace=!strcmp(argv[3],"trace");
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list e){
        for(auto ex:e) std::rethrow_exception(ex);
    },sycl::property::queue::in_order{});
    auto name=q.get_device().get_info<sycl::info::device::name>();
    printf("device %s\n",name.c_str());
    if(name.find("B570")==std::string::npos) return 3;


    Routing plan{};
    printf("routed %d %d %d %d\n",plan.size[0],plan.size[1],plan.size[2],plan.size[3]);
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



    Byte* weights[4];
    for(int b=0;b<4;++b) {
        weights[b]=sycl::malloc_device<Byte>(32*rows*(2*q8+q6),q);
        if(!weights[b]) return 4;
    }
    std::vector<float> y(count+32);
    auto hx=sycl::malloc_device<Hidden>(jobs,q);
    auto down_y=sycl::malloc_device<float>(jobs*n+32,q);
    if(!hx||!down_y) return 4;

    auto md=sycl::malloc_device<DevicePlan>(4,q);
    if(!md) return 25;
    for(int layer:{0,4}) {
      const int down=layer?q4:q6;
      const auto original=model.layer(layer,false);
      const auto mixed=model.layer(layer,true,true);
      std::vector<graph_api::command_graph<graph_api::graph_state::executable>> graphs;
      std::vector<float> ref[4], check(jobs*n+32);
      std::vector<Matrix> gates,ups;
      Matrix dn(original.roles[2]);
      for(int arm=0;arm<4;++arm) {
          auto layout=original;
          if(arm>0) layout.roles[0]=mixed.roles[0];
          if(arm&2) layout.roles[1]=mixed.roles[1];
          gates.emplace_back(layout.roles[0]);
          ups.emplace_back(layout.roles[1]);
          std::vector<Byte> packed(32*layout.bytes());
          layout.pack(0,32,packed);
          if(arm==3 && !pack_up(ups.back(),packed,layout.bytes())) return 56;
          q.memcpy(weights[arm],packed.data(),packed.size()).wait_and_throw();
          DevicePlan table{};
          table.counts[0]=32;
          table.counts[1]=jobs;
          for(int e=0;e<32;++e) {
              table.ptr[e]=(unsigned long long)(weights[arm]+layout.bytes()*e);
              table.start[e]=plan.group[e].first;
          }
          table.start[32]=jobs;
          for(int i=0;i<jobs;++i) {
              table.dst[i]=i;
              table.tok[i]=i%tokens;
          }
          q.memcpy(md+arm,&table,sizeof(table)).wait_and_throw();
          auto view=groups(md+arm,false);
          auto direct=[&] {
              prepare_gpu(q,raw,x);
              auto project=[&]<int G,int U>() {
                  paired<q4,G,U>(q,view,16,x,out);
                  if(down==q6) {
                      prepare_gpu<true>(q,out,hx,jobs);
                      paired<q6,G,U>(q,view,16,hx,down_y);
                  } else {
                      finish(q,out,z);
                      prepare_gpu(q,z,hx,jobs);
                      paired<q4,G,U>(q,view,16,hx,down_y);
                  }
              };
              switch(arm) {
                  case 0: project.template operator()<q8,q8>(); break;
                  case 1: project.template operator()<q4,q8>(); break;
                  case 2: project.template operator()<q4,q6>(); break;
                  case 3: project.template operator()<q4,q6soa>(); break;
              }
          };
          graph_api::command_graph graph(q.get_context(),q.get_device());
          graph.begin_recording(q);
          direct();
          graph.end_recording(q);
          graphs.push_back(graph.finalize());
          q.memset(out,255,y.size()*4);
          q.memset(down_y,255,check.size()*4);
          direct();
          q.memcpy(y.data(),out,y.size()*4);
          q.memcpy(check.data(),down_y,check.size()*4).wait_and_throw();
          validate(plan,{gates.back(),ups[arm==3?2:arm]},inputs,y.data());
          if(arm==3 && memcmp(check.data(),ref[2].data(),check.size()*4)) return 57;
          for(int j=0;j<32;++j) if(word(y.data()+count+j)!=~0u ||
              word(check.data()+jobs*n+j)!=~0u) return 51;
          for(int i=0;i<jobs*n;++i) if(!std::isfinite(check[i])) return 52;
          ref[arm]=check;
          q.memset(down_y,255,check.size()*4);
          q.ext_oneapi_graph(graphs[arm]);
          q.memcpy(check.data(),down_y,check.size()*4).wait_and_throw();
          if(memcmp(check.data(),ref[arm].data(),check.size()*4)) return 53;
      }
      auto cpu=[&](int arm) {
          Pair m{gates[arm],ups[arm]};
          for(int i=0;i<jobs;++i)
              cpu_row(arm==3,m,dn,inputs,plan.single[i].expert,i%tokens,check.data()+i*n);
      };
      for(int a=0;a<4;++a) {
          memset(check.data(),255,check.size()*4);
          cpu(a);
          for(int i=0;i<jobs*n+32;++i) if(word(&check[i])!=word(&ref[a][i])) {
              fprintf(stderr,"mismatch l%d a%d i%d CPU %a GPU %a\n",layer,a,i,check[i],ref[a][i]);
              return 54;
          }
          printf("match %d %d %d %d\n",layer,a,gates[a].stride,ups[a].stride);
      }
      if(trace) continue;
      for(int host=0;host<=1;++host) {
          int reps=host?2:passes;
          for(int round=0;round<4;++round) for(int arm:{0,1,2,3,3,2,1,0}) {
              auto step=[&] {
                  if(host) cpu(arm);
                  else q.ext_oneapi_graph(graphs[arm]);
              };
              for(int j=0;j<(host?1:8);++j) step();
              q.wait_and_throw();
              auto start=std::chrono::steady_clock::now();
              for(int j=0;j<reps;++j) step();
              if(!host) q.wait_and_throw();
              double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
              if(!host) q.memcpy(check.data(),down_y,check.size()*4).wait_and_throw();
              if(memcmp(check.data(),ref[arm].data(),check.size()*4)) return 55;
              printf("time %d %d %d %.4f\n",layer*10+host,round,arm,us/reps);
          }
      }
    }
    sycl::free(md,q);
    sycl::free(hx,q);
    sycl::free(down_y,q);
    for(auto ptr:weights) sycl::free(ptr,q);
    for(void* ptr:std::array<void*,4>{x,raw,out,z}) sycl::free(ptr,q);
    puts("decode PASS");
}
