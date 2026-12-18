#include "../../../include/strata/sycl/qwen4_row_decode.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <thread>
#include <sstream>
#include "legacy.hpp"
using namespace strata::sycl_backend::qwen4_row;
namespace fs=std::filesystem;
constexpr int tokens=32768, hits=tokens*8;
void live_gpu(int,int,const uint8_t*,const float*,const uint16_t*,const int*,const int*,
              const float*,float*,LegacyLayer);

template<class T> void load(const fs::path& path,std::vector<T>& v) {
    std::ifstream in(path,std::ios::binary);
    if(!in.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(T)) || in.peek()!=EOF)
        throw std::runtime_error("input size");
}

static LegacyLayer read_native(fs::path root,int layer,std::vector<uint8_t>& data) {
    std::ifstream index(root/"pack/native_experts.txt");
    std::ifstream trunk(root/"trunk40.gguf",std::ios::binary);
    std::string line;
    for(int i=0;i<layer+2;++i) if(!std::getline(index,line)) throw std::runtime_error("index");
    std::istringstream row(line);
    int id,gu,down,stride;
    int64_t cache,gate,up,d;
    std::string extra;
    if(!(row>>id>>gu>>down>>cache>>stride>>gate>>up>>d) || row>>extra || id!=layer ||
       gu!=((layer>=10 && layer<=31)?12:8) ||
       down!=((layer==0 || layer==31)?14:layer==39?8:12))
        throw std::runtime_error("unexpected native format");
    int plane=LegacyLayer::plane_bytes(gu);
    int tail=LegacyLayer::plane_bytes(down);
    if(stride!=2*plane+tail) throw std::runtime_error("native stride");
    data.resize(256*stride);
    for(auto start:{gate,up,d}) {
        trunk.seekg(start);
        int offset=start==d?2*plane:start==up?plane:0;
        for(int e=0;e<256;++e)
            if(!trunk.read(reinterpret_cast<char*>(data.data()+e*stride+offset),start==d?tail:plane))
                throw std::runtime_error("trunk read");
    }
    return {data.data(),gu,down,stride,nullptr};
}

int main(int argc,char** argv) try {
    if(argc!=7) return 2;
    fs::path base(argv[1]),capture(argv[3]),extra(argv[6]),scratch(argv[4]);
    int order=std::stoi(argv[2]);
    std::vector<float> signs(Layout::sign_count);
    load(base/"row-signs.bin",signs);
    std::ifstream header(base/"native_experts.txt");
    auto size=fs::file_size(base/"experts.bin");
    Layout::validate(header,size,signs);
    int fd=open((base/"experts.bin").c_str(),O_RDONLY);
    if(fd<0) return 3;
    void* p=mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
    if(close(fd) || p==MAP_FAILED) return 4;
    std::span<const uint8_t> bytes(static_cast<const uint8_t*>(p),size);
    for(int layer:{0,5,39,10,24,31}) {
        const auto& bank=(layer>=10 && layer<=31)?extra:capture;
        std::ifstream in(bank/("layer"+std::to_string(layer)),std::ios::binary);
        std::vector<uint16_t> x(tokens*2048);
        std::vector<int> ids(hits),tok(hits);
        std::vector<float> w(hits),sorted(hits),ref(tokens*2048);
        if(!in.read(reinterpret_cast<char*>(x.data()),x.size()*2) ||
           !in.read(reinterpret_cast<char*>(ids.data()),hits*4) ||
           !in.read(reinterpret_cast<char*>(w.data()),hits*4) || in.peek()!=EOF) return 5;
        std::array<int,257> offsets{};
        for(int id:ids) {
            if(id<0 || id>=256) return 6;
            ++offsets[id+1];
        }
        for(int e=0;e<256;++e) offsets[e+1]+=offsets[e];
        auto fill=offsets;
        for(int i=0;i<hits;++i) {
            int j=fill[ids[i]]++;
            tok[j]=i/8;
            sorted[j]=w[i];
        }
        auto oracle=scratch/("oracle"+std::to_string(layer));
        if(order<0) {
            // Token partitions avoid sharing an accumulator. Each worker visits
            // experts in ascending order and looks up weights in the original IDs.
            std::array<std::thread,5> workers;
            std::exception_ptr errors[5];
            for(int t=0;t<5;++t) workers[t]=std::thread([&,t] {
              try {
                decode::Workspace work;
                float input[2048],out[2048];
                for(int e=0;e<256;++e) {
                    auto record=Layout::expert(bytes,layer,e);
                    for(int i=offsets[e];i<offsets[e+1];++i) {
                        int token=tok[i];
                        if(token%5!=t) continue;
                        for(int k=0;k<2048;++k) input[k]=_cvtsh_ss(x[token*2048+k]);
                        decode::expert<1>(record,layer,signs,input,out,work);
                        int rank=0;
                        while(rank<8 && ids[token*8+rank]!=e) ++rank;
                        if(rank==8) throw std::runtime_error("missing rank");
                        for(int k=0;k<2048;++k) {
                            float& v=ref[token*2048+k];
                            v=std::fma(w[token*8+rank],out[k],v);
                        }
                    }
                }
              } catch(...) { errors[t]=std::current_exception(); }
            });
            for(auto& thread:workers) thread.join();
            for(auto error:errors) if(error) std::rethrow_exception(error);
            std::ofstream file(oracle,std::ios::binary);
            file.write(reinterpret_cast<char*>(ref.data()),ref.size()*4);
            file.close();
            if(!file) return 7;
        } else load(oracle,ref);
        std::vector<uint8_t> records;
        auto legacy=read_native(argv[5],layer,records);
        auto baseline=scratch/("g25-"+std::to_string(layer));
        std::vector<float> repeat(tokens*2048);
        if(order>=0) load(baseline,repeat);
        legacy.repeat=repeat.data();
        live_gpu(order,layer,Layout::expert(bytes,layer,0).data(),signs.data(),
                 x.data(),offsets.data(),tok.data(),sorted.data(),ref.data(),legacy);
        if(order<0) {
            std::ofstream file(baseline,std::ios::binary);
            file.write(reinterpret_cast<char*>(repeat.data()),repeat.size()*4);
            file.close();
            if(!file) return 9;
        }
    }
    if(munmap(p,size)) return 8;
    std::puts("PASS");
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
