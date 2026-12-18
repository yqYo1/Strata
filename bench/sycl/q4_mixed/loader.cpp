#include "strata/kernels/cpu/expert_layout.hpp"
#include <cstdio>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
namespace strata::kernels::cpu::q4_decode {
void mixed_rows(bool,const NativeFmt&,const uint8_t*,const void* const*,int,float* const*,int,int);
void mixed_quant(const float*,void*,int);
}
#include <string>
using namespace strata::kernels::cpu;
using Byte=uint8_t;
constexpr int q4=1152,q6=1680,q8=2176;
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


static bool test_rows(const ExpertLayout& layout,int i) {
    const auto& f=layout.fmt[i];
    if(f.d_act!=8 || f.h_bytes!=544) return false;
    std::filesystem::path trunk=std::getenv("Q4_NATIVE");
    std::vector<Byte> blob(f.bytes);
    size_t off[]={0,f.up_off,f.down_off,f.bytes};
    for(int r=0;r<3;++r) {
        auto file=layout.gguf_file.at(3*i+r);
        std::ifstream in(file.empty()?trunk:trunk.parent_path()/file,std::ios::binary);
        size_t size=off[r+1]-off[r];
        in.seekg(layout.gguf_off.at(3*i+r)+255*size);
        if(!in.read(reinterpret_cast<char*>(blob.data()+off[r]),size)) return false;
    }
    float x[2][2048],y[2][2048];
    alignas(64) Byte packed[2][2176];
    const void* in[]={packed[0],packed[1]};
    float* out[]={y[0],y[1]};
    for(int t=0;t<2;++t) for(int j=0;j<2048;++j) x[t][j]=std::sin(j*0.017+t);
    for(int d=0;d<2;++d) {
        int k=d?512:2048,rows=d?2048:512;
        for(int t=0;t<2;++t) {
            q4_decode::mixed_quant(x[t],packed[t],k);
            std::fill_n(y[t],2048,-12345.f);
        }
        q4_decode::mixed_rows(d,f,blob.data(),in,2,out,3,rows-5);
        for(int t=0;t<2;++t) for(int r=0;r<rows;++r) {
            if((r<3 || r>=rows-5) && y[t][r]!=-12345.f) return false;
        }
        q4_decode::mixed_rows(d,f,blob.data(),in,2,out,0,3);
        q4_decode::mixed_rows(d,f,blob.data(),in,2,out,rows-5,rows);
        for(int t=0;t<2;++t) for(int r=0;r<rows;++r) {
            auto dot=[&](int role,int stride) {
                double z=0;
                const Byte* w=blob.data()+off[role]+r*stride;
                for(int j=0;j<k;++j) z+=value(packed[t],q8,j)*value(w,stride*2048/k,j);
                return z;
            };
            double g=d?dot(2,f.d_row):dot(0,q4);
            double want=d?g:g/(1+std::exp(-g))*dot(1,q8);
            if(!std::isfinite(y[t][r]) || std::abs(y[t][r]-want)>2e-5*(1+std::abs(want))) {
                std::fprintf(stderr,"layer %d role %d token %d row %d %g vs %g\n",i,d,t,r,y[t][r],want);
                return false;
            }
            x[t][r]=y[t][r];
        }
    }
    return true;
}
int main(int argc,char** argv) {
    if(argc!=3) return 1;
    std::string error;
    if(!expert_layout_load(argv[1],40,256,error)) {
        std::fprintf(stderr,"%s\n",error.c_str());
        return 2;
    }
    const auto& layout=expert_layout();
    bool mixed=std::string(argv[2])=="mixed";
    if(!layout.native || layout.total!=(mixed?20348665856ULL:21690843136ULL)) return 3;
    for(int i=0;i<40;++i) {
        const auto& f=layout.fmt[i];
        if(i<10 && mixed) {
            if(!test_rows(layout,i)) return 6;
            if(f.gu_type!=12 || f.up_type!=8 || f.gu_act!=8 || f.act_bytes!=2176 ||
               f.up_off!=589824 || f.down_off!=1703936 ||
               layout.gguf_file.at(3*i).empty() || !layout.gguf_file.at(3*i+1).empty() ||
               !layout.gguf_file.at(3*i+2).empty()) return 4;
        } else if(f.up_type!=-1 || f.up_format()!=f.gu_type || f.down_off!=2*f.up_off) return 5;
        std::printf("%d %d %d %d %zu %zu %zu %zu %zu %zu %zu\n",i,f.gu_type,f.up_format(),
                    f.d_type,layout.offset[i],f.bytes,f.up_off,f.down_off,
                    layout.gguf_off[3*i],layout.gguf_off[3*i+1],layout.gguf_off[3*i+2]);
    }
}
