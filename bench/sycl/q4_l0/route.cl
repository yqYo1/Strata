// Resident-expert mask for sixteen consecutive packed slices.
// Grid count is never zero. Empty work consumes one guarded group.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
kernel void prefill_plan(global const uint *masks, global uint *plan) {
    uint step = plan[3]++;
    if(step >= 128) {
        plan[0] = plan[1] = plan[2] = 1;
        plan[4] = 0;
        return;
    }
    uint mask = masks[step] & 65535u;
    uint n = popcount(mask);
    plan[0] = max(1u, n*2u);
    plan[1] = 1;
    plan[2] = 1;
    plan[4] = n;
    plan[5] = step;
    for(uint j=0; j<16; ++j)
        if(mask & (1u<<j)) plan[6 + popcount(mask & ((1u<<j)-1u))] = j;
}
kernel void prefill_active(global const float2 *gu, global half *out, global const uint *plan) {
    const uint id = get_global_id(0);
    if(id >= 8192 || id >= 512*plan[4] || plan[5]>=128) return;
    uint slot = plan[6 + id/512];
    if(slot>=16) return;
    uint i = slot*512 + (id%512);
    float2 x = gu[i];
    out[plan[5]*8192+i] = convert_half_rte(x.x/(1.0f+native_exp(-x.x))*x.y);
}
