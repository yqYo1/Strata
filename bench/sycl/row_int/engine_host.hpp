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
struct DecodeRouteProbe {
    int width, layers;
    int32_t ids[40][64];
};
extern DecodeRouteProbe* decode_probe;
void decode_routes(int,int,const int32_t*,const int32_t*,const int32_t*);
void freeze_decode_routes();
void finish_decode_routes();
std::string root();
void configure(cpu::ExpertLayout&);
const float* signs();
bool serve(cpu::ExpertPool&, int, cpu::ExpertJobMulti*, int);
}
