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
struct DecodePressure {
    int width, layers;
    uint8_t ids[40][24], misses[40];
};
extern thread_local DecodePressure decode_pressure;
void decode_routes(int,int,const int32_t*,const int32_t*,const int32_t*);
void freeze_decode_routes();
void finish_decode_routes();
std::string root();
void configure(cpu::ExpertLayout&);
const float* signs();
bool serve(cpu::ExpertPool&, int, cpu::ExpertJobMulti*, int);
}
