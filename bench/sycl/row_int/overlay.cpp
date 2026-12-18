// Validate native row-v1 boundaries and one complete CPU expert job per endpoint.
#include "../../../include/strata/sycl/qwen4_row_decode.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

using namespace strata::sycl_backend::qwen4_row;
namespace fs = std::filesystem;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("row-v1 validation failed");
}
template<class F> static void rejected(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    catch (const std::out_of_range&) { return; }
    throw std::runtime_error("invalid row-v1 input accepted");
}

void validate_gpu(int,const uint8_t*,const float*,const float*,const float*,const int8_t*,const float*);

static void validate_job(std::span<const uint8_t> bytes, int layer,
                         std::span<const float> signs, int expert) {
    auto record=Layout::expert(bytes,layer,expert);
    auto end=Layout::projection(record,layer,2);
    check(reinterpret_cast<const uint8_t*>(end.unit+2048)==record.data()+record.size());
    check(end.bits==(layer<5?4:6));
    if (expert!=0 && expert!=255) return;
    std::array<float,4*2048> x, one, four;
    uint32_t seed=1+layer*256+expert;
    for(auto& f:x) {
        seed^=seed<<13;
        seed^=seed>>17;
        seed^=seed<<5;
        f=(int(seed%65536)-32768)*0x1p-16f;
    }
    decode::Workspace work;
    decode::expert<4>(record,layer,signs,x,four,work);
    validate_gpu(layer,record.data(),signs.data(),x.data(),four.data(),work.a,work.step);
    for(int r=0;r<4;++r)
        decode::expert<1>(record,layer,signs,std::span(x).subspan(r*2048,2048),
                          std::span(one).subspan(r*2048,2048),work);
    check(std::memcmp(one.data(),four.data(),sizeof(one))==0);
    double energy=0;
    for(auto f:one) energy+=double(f)*f;
    check(std::isfinite(energy) && energy>0);

    // Independent scalar reference on the last row of the down projection.
    for(int r=0;r<2048;++r) {
        int64_t dot=0;
        for(int i=0;i<512;++i) {
            int strip=r/16*16+i/32, lane=r%16, j=i%32;
            int q=(end.low[64*strip+16*(j/8)+lane]>>(4*(j%8)))&15;
            int tag=end.tags[16*strip+lane], shift=((tag&7)^4)-4;
            if(layer>=5) {
                int h=(end.high[32*strip+16*(j/16)+lane]>>(2*(j%16)))&3;
                q+=16*(h>=2?h-4:h);
                q=2*q+1-4*shift;
            } else q=2*q-15-shift;
            dot+=int64_t(q)*(tag>>3)*work.a[i];
        }
        check(dot==work.dot[r]);
        int h=end.unit[r];
        check(h>=1024 && h<31744);
        float unit=std::ldexp(float(1024+(h&1023)),(h>>10)-25);
        float ref=(float(dot)*unit)*work.step[0];
        check(std::bit_cast<uint32_t>(ref)==std::bit_cast<uint32_t>(one[3*2048+r]));
    }
}

int main(int argc,char** argv) try {
    if(argc!=2) return 2;
    fs::path base(argv[1]);
    std::ifstream header(base/"native_experts.txt");
    std::string text((std::istreambuf_iterator<char>(header)),{});
    std::ifstream file(base/"row-signs.bin",std::ios::binary);
    std::vector<float> signs(Layout::sign_count);
    check(bool(file.read(reinterpret_cast<char*>(signs.data()),signs.size()*sizeof(float))));
    check(file.peek()==EOF);
    auto size=fs::file_size(base/"experts.bin");
    auto validate=[&](const std::string& body,size_t length) {
        std::istringstream input(body);
        Layout::validate(input,length,signs);
    };
    validate(text,size);
    rejected([&]{validate(text,size-1);});
    rejected([&]{validate(text+"0\n",size);});
    rejected([&]{validate(text.substr(0,text.size()/2),size);});
    auto malformed=text;
    malformed.at(malformed.find("\n0 0 ")+3)='1';
    rejected([&]{validate(malformed,size);});
    auto old=signs.back();
    signs.back()=0;
    rejected([&]{validate(text,size);});
    signs.back()=old;
    int fd=open((base/"experts.bin").c_str(),O_RDONLY);
    check(fd>=0);
    void* p=mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
    check(close(fd)==0 && p!=MAP_FAILED);
    std::span<const uint8_t> bytes(static_cast<const uint8_t*>(p),size);
    rejected([&]{Layout::expert(bytes,-1,0);});
    rejected([&]{Layout::expert(bytes,40,0);});
    rejected([&]{Layout::expert(bytes,0,256);});
    rejected([&]{Layout::projection(bytes.first(Layout::stride(0)),0,3);});
    rejected([&]{Layout::projection(bytes.subspan(1,Layout::stride(0)),0,0);});
    for(int l=0;l<40;++l)
        for(int i=0;i<256;++i) validate_job(bytes,l,signs,i);
    check(munmap(p,size)==0);
    std::puts("PASS 10240 records 80 jobs 655360 outputs 163840 scalar 10 rejects");
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
