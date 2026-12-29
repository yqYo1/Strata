// A partial four-cell block can rotate the lane at which every
// following page starts. Verify the actual pool rows in each tile.
// A discontinuity is legal only on an aligned group boundary.
SYCL_ESIMD_FUNCTION inline bool prefill_pv_regular(simd<int, 32> rows, int offset) {
    const simd<int, 32> lane(0, 1);
    const simd<int, 32> cell = (lane + offset) & 3;
    simd<int, 64> pair;
    pair.template select<32,1>(0) = rows;
    pair.template select<32,1>(32) = rows;
    const simd<int, 32> previous = pair.template select<32,1>(31);
    const simd_mask<32> valid = ((rows & 3) == cell) &
        ((lane == 0) | (cell == 0) | (rows == previous + 1));
    return valid.all();
}

// Each word holds one channel for four adjacent cells. Shift in
// unsigned arithmetic to preserve all the signed bytes. Read one GRF
// from each end page and seven whole pages. The original DPAS and
// all P and scale operations keep exactly their original order.
SYCL_ESIMD_FUNCTION inline simd<int, 128> prefill_pv_realign(
        const int *data, simd<int, 32> rows, int t, int nt, unsigned shift) {
    simd<uint32_t, 128> left, right;
    const uint32_t *strip = reinterpret_cast<const uint32_t *>(data) + 64*t + 16*nt;
#pragma unroll
    for (int page = 0; page < 8; ++page) {
        const auto *src = strip + 256 * (size_t(rows[4 * page]) >> 2);
        left.template select<16,1>(16 * page) = block_load<uint32_t,16>(src);
    }
#pragma unroll
    for (int page = 0; page < 7; ++page)
        right.template select<16,1>(16 * page) = left.template select<16,1>(16 * (page + 1));
    const auto *end = strip + 256 * (size_t(rows[31]) >> 2);
    right.template select<16,1>(112) = block_load<uint32_t,16>(end);
    simd<uint32_t, 128> joined = (left >> shift) | (right << (32u - shift));
    return joined.template bit_cast_view<int>();
}
