#include "qwen4_row_decode.hpp"

using namespace strata::sycl_backend::qwen4_row;

void decode_single_reference(int layer, const uint8_t *record, const float *signs, const float *input,
                             float *output) {
    decode::Workspace scratch;
    decode::expert<1>({record, Layout::stride(layer)}, layer, {signs, Layout::sign_count}, {input, 2048},
                      {output, 2048}, scratch);
}
