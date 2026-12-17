#include <sycl/sycl.hpp>
#include <array>
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using Byte=uint8_t;
constexpr int rows=512, n=2048, jobs=32, passes=64;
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
         bool fix_low=false,bool fix_high=false,bool tail=false>
static float partial(const Byte* w,const Activation& a,int l) {
    float acc=0;
    int g=l/2, start=(l%2)*16;
    auto row=w;
    for(int k=0;k<8;++k,w+=(tail?208:F/8)) {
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
            if constexpr(fix_low) lo=plane(w+64*(l/8)+32*(g%2)+start,!tail && k%2);
            else __builtin_memcpy(&lo,w+64*(l/8)+32*(g%2)+start,16);
            if constexpr(fix_high) hi=plane(w+128+32*(l/8)+start,!tail && k%2);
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
        if constexpr(F==q6) z=fp16(tail?row+1664+2*k:w+208)*(int8_t(w[192+l])*(dot-32*sum));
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
template<int G,int U,bool tail=false>
void decode(sycl::queue& q,const Byte* data,const Activation* x,float* out) {
    q.parallel_for(sycl::nd_range<1>(count*16,128),[=](sycl::nd_item<1> it)
                   [[sycl::reqd_sub_group_size(16)]] {
        auto sg=it.get_sub_group();
        int l=sg.get_local_linear_id(), i=it.get_global_linear_id()/16;
        int id=i/(2*rows), r=i%rows;
        auto base=data+id*rows*(G+U);
        float v=(i/rows)%2 ? partial<U,true,true,true,false,true,true,tail>(base+rows*G+r*U,x[id],l)
                           : partial<G,true,true,true,false>(base+r*G,x[id],l);
        for(int d=8;d;d/=2) v+=sycl::permute_group_by_xor(sg,v,d);
        if(!l) out[i]=v;
    });
}
static void validate(Pair m,const Activation* x,const float* y) {
    double worst=0;
    for(int i=0;i<count;++i) {
        int id=i/(2*rows);
        auto& mat=(i/rows)%2?m.u:m.g;
        auto row=mat.at(id,i%rows);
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
    Matrix gate(s,5005455328L,q4),up(s,5159669728L,q6);
    fclose(s); fclose(t);
    Pair arms[]={{g,u},{gate,u},{g,up},{gate,up},{gate,up}};
    auto launch=std::array{decode<q8,q8>,decode<q4,q8>,decode<q8,q6>,decode<q4,q6>,decode<q4,q6,true>};
    Activation inputs[jobs];
    std::mt19937 rng(418);
    for(auto& a:inputs) {
        for(auto& v:a.x) v=int(rng()%255)-127;
        for(int i=0;i<n/16;++i) {
            a.sum[i]=0;
            for(int j=0;j<16;++j) a.sum[i]+=a.x[16*i+j];
        }
        for(auto& d:a.scale) d=_cvtsh_ss(_cvtss_sh((1+rng()%2048)*1.e-5f,0));
    }
    auto x=sycl::malloc_device<Activation>(jobs,q);
    auto out=sycl::malloc_device<float>(count+32,q);
    if(!x||!out) return 4;
    q.memcpy(x,inputs,sizeof(inputs)).wait_and_throw();
    Byte* w[5];
    std::vector<float> y(count+32);
    for(int b=0;b<5;++b) {
        auto m=arms[b];
        size_t gs=m.g.stride*rows, us=m.u.stride*rows;
        std::vector<Byte> packed(jobs*(gs+us));
        for(int i=0;i<jobs;++i) {
            auto p=packed.data()+i*(gs+us);
            memcpy(p,m.g.at(i),gs);
            if(b!=4) memcpy(p+gs,m.u.at(i),us);
            else for(int r=0;r<rows;++r) {
                auto dst=p+gs+r*q6;
                auto src=m.u.at(i,r);
                for(int k=0;k<8;++k) {
                    memcpy(dst+208*k,src+210*k,208);
                    memcpy(dst+1664+2*k,src+210*k+208,2);
                }
                for(int k=0;k<8;++k)
                    if(memcmp(dst+208*k,src+210*k,208)||
                       memcmp(dst+1664+2*k,src+210*k+208,2)) return 7;
            }
        }
        w[b]=sycl::malloc_device<Byte>(packed.size(),q);
        if(!w[b]) return 4;
        q.memcpy(w[b],packed.data(),packed.size()).wait_and_throw();
        q.memset(out,255,y.size()*4);
        launch[b](q,w[b],x,out);
        q.memcpy(y.data(),out,y.size()*4).wait_and_throw();
        for(int i=count;i<count+32;++i) if(word(&y[i])!=~0u) return 6;
        validate(m,inputs,y.data());
    }
    if(!trace) {
        for(int b=0;b<5;++b) for(int j=0;j<64;++j) launch[b](q,w[b],x,out);
        q.wait_and_throw();
    }
    if(!trace) for(int r=0;r<3;++r) for(int b:{4,0,1,2,3,3,2,1,0,4}) {
        for(int j=0;j<4;++j) launch[b](q,w[b],x,out);
        q.wait_and_throw();
        auto start=std::chrono::steady_clock::now();
        for(int j=0;j<passes;++j) launch[b](q,w[b],x,out);
        q.wait_and_throw();
        double us=1e6*std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()/passes;
        printf("time %d %d %.4f\n",r,b,us);
    }
    for(int i=0;i<5;++i) sycl::free(w[i],q);
    sycl::free(x,q); sycl::free(out,q);
    printf("decode PASS\n");
}
