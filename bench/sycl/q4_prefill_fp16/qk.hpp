// Included inside each isolated Qwen4 prefill namespace, after the B NVFP4 helpers.
// The KV backing pool, scale bytes and page table are unchanged.
static_assert(G == 8 && HD == 256 && NTH == 4 && SS == 128 && QT_OFF == 0);

SYCL_ESIMD_FUNCTION inline void prefill_q_to_slm(const float* q, int t) {
    // One 64-dimension slice per thread. Convert Q only once per workgroup.
    simd<sycl::half, 128> tile[4];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        simd<sycl::half, 64> row = block_load<float, 64>(q + HD * h + 64 * t);
#pragma unroll
        for (int g = 0; g < 4; ++g)
            tile[g].template select<16, 1>(16 * h) = row.template select<16, 1>(16 * g);
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const simd<uint32_t, 64> packed = tile[g].template bit_cast_view<uint32_t>();
        slm_block_store<uint32_t, 64>(uint32_t(4 * t + g) * 256u, packed);
    }
}

SYCL_ESIMD_FUNCTION inline void prefill_qk_fp16(const Args& a, simd<int, 16> rows,
                                                int pos, int n, uint32_t dst) {
    // A = 8 query heads, B = 16 selected cells. Each 16-wide product has its
    // own scale. In B each uint32 is two adjacent dimensions from one cell.
    const simd<uint32_t, 16> base = rows;
    // ESIMD gather takes byte offsets even for a uint32_t base pointer.
    // Each K row has 128 payload bytes and a separate 16 scale bytes.
    simd<uint32_t, 32> offsets;
    offsets.template select<16, 1>(0) = base * 128u;
    offsets.template select<16, 1>(16) = base * 128u + 4u;
    simd<float, 128> acc = 0.f;
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const simd<uint32_t, 16> scales = gather<uint32_t, 16>(
            reinterpret_cast<const uint32_t*>(a.ks), base * 16u + uint32_t(j * 4));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int g = 4 * j + k;
            simd<uint32_t, 32> raw = gather<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(a.kq), offsets + uint32_t(8 * g));
            const simd<uint8_t, 16> sb = (scales >> uint32_t(k * 8)) & 255u;
            const simd<sycl::half, 16> scale = ue4m3_to_f32_half_simd<16>(sb);
            simd<sycl::half, 256> dec = unpack_nvfp4_pairs<128>(raw.template bit_cast_view<uint8_t>());
            simd<sycl::half, 256> b;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                const simd<sycl::half, 16> x = dec.template select<16, 8>((d / 8) * 128 + d % 8);
                b.template select<16, 2>((d / 2) * 32 + d % 2) = x * scale;
            }
            auto packed = slm_block_load<uint32_t, 64>(uint32_t(g) * 256u);
            const simd<sycl::half, 128> q = packed.template bit_cast_view<sycl::half>();
            acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc, b, q);
        }
    }
    // Keep the online FP32 softmax and PV layout unchanged.
    simd<float, 256> cells = 0.f;
    const simd<int, 16> lane(pos, 1);
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        simd<float, 16> x = acc.template select<16, 1>(16 * h) * a.scale_log2;
        x.merge(simd<float, 16>(-INFINITY), lane >= n);
        cells.template select<16, 16>(h) = x;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
        slm_block_store<float, 128>(dst + uint32_t(i * 512), cells.template select<128, 1>(128 * i));
}
