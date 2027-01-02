// Build with the identical host arithmetic flags used by the serial engine.
#include "../../../include/strata/sycl/qwen4_row_decode.hpp"
#include <cfenv>
#include <stdexcept>

extern "C" void tg_host_input(const float* x,const float* sign,int8_t* a,float* step) {
    if(std::fegetround()!=FE_TONEAREST || _MM_GET_ROUNDING_MODE()!=_MM_ROUND_NEAREST)
        throw std::logic_error("CPU rounding");
    alignas(64) float tmp[2048];
    strata::sycl_backend::qwen4_row::decode::decode_prepare(
        2048,x,sign,float(1./std::sqrt(2048.)),tmp,a,step);
}
