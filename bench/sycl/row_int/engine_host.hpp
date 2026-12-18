#pragma once
#include <string>

namespace strata::kernels::cpu {
struct ExpertLayout;
struct ExpertJobMulti;
class ExpertPool;
}
namespace row_engine {
namespace cpu = strata::kernels::cpu;
bool active();
bool finish_request();
std::string root();
void configure(cpu::ExpertLayout&);
const float* signs();
bool serve(cpu::ExpertPool&, int, cpu::ExpertJobMulti*, int);
}
