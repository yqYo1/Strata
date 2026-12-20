#pragma once
#include <string>
#include <cstdint>

namespace strata::kernels::cpu {
struct ExpertLayout;
struct ExpertJobMulti;
class ExpertPool;
}
namespace row_engine {
namespace cpu = strata::kernels::cpu;
bool active();
struct DecodeService {
    bool gain=false;
    int batches=0, pairs=0;
    int64_t ns=0;
};
extern thread_local DecodeService* decode_service;
void decode_routes(int,int,const int32_t*,const int32_t*,const int32_t*);
void finish_decode_routes();
std::string root();
void configure(cpu::ExpertLayout&);
const float* signs();
bool serve(cpu::ExpertPool&, int, cpu::ExpertJobMulti*, int);
}
