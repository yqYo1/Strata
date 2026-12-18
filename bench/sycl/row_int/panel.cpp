#include "../../../include/strata/sycl/qwen4_row_decode.hpp"
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
using namespace strata::sycl_backend::qwen4_row;
namespace fs=std::filesystem;

void panel_gpu(int,int,int,const int*,const uint8_t* const*,const float*,const uint16_t*,
               const int*,const float*,const int8_t*,const float*);

int main(int argc,char** argv) try {
    if(argc!=3) return 2;
    fs::path base(argv[1]);
    int order=std::stoi(argv[2]);
    std::vector<float> signs(Layout::sign_count);
    std::ifstream file(base/"row-signs.bin",std::ios::binary), header(base/"native_experts.txt");
    if(!file.read(reinterpret_cast<char*>(signs.data()),signs.size()*4)) return 3;
    auto size=fs::file_size(base/"experts.bin");
    Layout::validate(header,size,signs);
    int fd=open((base/"experts.bin").c_str(),O_RDONLY);
    if(fd<0) return 4;
    void* p=mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
    if(close(fd) || p==MAP_FAILED) return 5;
    std::span<const uint8_t> bytes(static_cast<const uint8_t*>(p),size);
    std::vector<uint16_t> input(1024*2048);
    uint32_t seed=777;
    for(auto& h:input) {
        seed=1664525u*seed+1013904223u;
        h=_cvtss_sh((int(seed>>16)-32768)*0x1p-16f,0);
    }
    for(int layer:{0,5}) for(int shape:{0,32,512,-1}) {
        if(order>=0 && shape<=0) continue;
        auto data=input;
        if(shape<0) for(auto& h:data) h=_cvtss_sh(_cvtsh_ss(h)*1024.f,0);
        int width[]={1,7,8,9,15,16,17,31,32,33,47,63,64,65,127,257};
        int tok[8192],n=0;
        const uint8_t* records[16];
        std::vector<float> out(8192*2048),steps(8192);
        std::vector<int8_t> codes(8192*512);
        decode::Workspace work;
        for(int e=0;e<16;++e) {
            auto record=Layout::expert(bytes,layer,(53*e+97)%256);
            records[e]=record.data();
            if(shape>0) width[e]=shape;
            for(int i=0;i<width[e];++i,++n) {
                tok[n]=((i*73+(e/2)*37)%512)*2+e%2;
                float x[2048];
                for(int j=0;j<2048;++j) x[j]=_cvtsh_ss(data[tok[n]*2048+j]);
                decode::expert<1>(record,layer,signs,x,std::span(out).subspan(n*2048,2048),work);
                steps[n]=work.step[0];
                std::memcpy(codes.data()+512*n,work.a,512);
            }
        }
        panel_gpu(order,layer,shape,width,records,signs.data(),data.data(),tok,out.data(),
                  codes.data(),steps.data());
    }
    if(munmap(p,size)) return 6;
    std::puts("PASS");
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
