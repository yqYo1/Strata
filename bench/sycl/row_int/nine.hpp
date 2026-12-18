#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// Private probe for a single verifier, one request, no peer or PCIe share.
namespace nine {
constexpr int rank[]={2,12,22,28};
constexpr size_t bytes=3088384;
struct Snapshot {
    int counts[3],start[33],dst[32],tok[32];
    unsigned long long ptr[32];
    uint8_t xq[4][2304],hq[32][576];
    float output[32][2048];
};
inline Snapshot* device=nullptr;
inline bool armed=false;
inline float x[4][2048];
inline int ids[32];
inline void require(bool ok) {
    if(!ok) throw std::runtime_error("unexpected L1 expert 9 observation");
}
inline void save(const char* name,const void* data,size_t size) {
    auto root=std::getenv("STRATA_NINE");
    require(root && *root);
    auto path=std::string(root)+"/"+name;
    auto f=std::fopen(path.c_str(),"wbx");
    require(f!=nullptr);
    auto written=std::fwrite(data,1,size,f);
    require(!std::fclose(f) && written==size);
}
}
