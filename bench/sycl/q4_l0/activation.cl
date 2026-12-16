// Small prefill expert activation. Inputs are bounded to avoid saturation.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
kernel void prefill_activate(global const float2 *gu, global half *out) {
    size_t i = get_global_id(0);
    float2 x = gu[i];
    out[i] = convert_half_rte((x.x / (1.0f + native_exp(-x.x))) * x.y);
}
