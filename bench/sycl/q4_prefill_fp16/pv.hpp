// P.V keeps the online FP32 probability sum. Only the temporary matrix
// operands are half. Inputs are the original E2M1 pairs and E4M3 scales.
template<bool Fast>
SYCL_ESIMD_FUNCTION inline void prefill_pv_fp16(
        const Args& a, simd<float, 512>& out, simd<float, 16>& sum,
        simd<float, 16> maxval, uint32_t offset, simd<uint32_t, 32> scales,
        simd_mask<32> valid, const simd<int, 32>& rows, int t) {
    simd<float, 8> p[32];
    const simd<float, 8> peak = maxval.template select<8, 1>(0);
    simd<float, 8> part = sum.template select<8, 1>(0);
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        const simd<float, 8> scores = slm_block_load<float, 8>(offset + uint32_t(64 * c));
        p[c] = exp2(scores - peak);
        part += p[c];
    }
    sum.template select<8, 1>(0) = part;
#pragma unroll 1
    for (int nt = 0; nt < 4; ++nt) {
        const simd<uint8_t, 32> sb = (scales >> uint32_t(8 * nt)) & 255u;
        // P <= 1, scale/2 <= 224. 256x reduces loss of small products and
        // 57344 fits in half. Undo it before the next FP32 online rescale.
        simd<float, 32> scale = ue4m3_to_f32_half_simd<32>(sb) * 256.f;
        scale.merge(simd<float, 32>(0.f), !valid);
        simd<float, 128> acc = 0.f;
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            simd<sycl::half, 128> weights;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int c = 16 * step + j;
                const float factor = scale[c];
                const simd<sycl::half, 8> w = p[c] * factor;
                weights.template select<8, 16>(j) = w;
            }
            simd<sycl::half, 256> values;
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                const int c0 = 16 * step + 4 * group;
                simd<uint32_t, 8> raw;
                const uint32_t* pool = reinterpret_cast<const uint32_t*>(a.vq);
                if constexpr (Fast) {
                    raw = sycl::ext::intel::experimental::esimd::lsc_load_2d<uint32_t, 2, 4, 1, false, false>(
                        pool, 127u, SURF_H, 127u, 8 * t + 2 * nt, int(rows[c0]));
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const size_t row = size_t(rows[c0 + j]);
                        raw.template select<2, 1>(2 * j) = block_load<uint32_t, 2>(pool + row * 32 + 8 * t + 2 * nt);
                    }
                }
                simd<sycl::half, 64> unpacked = unpack_nvfp4_pairs<32>(raw.template bit_cast_view<uint8_t>());
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    values.template select<16, 2>(64 * group + 32 * (j / 2) + j % 2) =
                        unpacked.template select<16, 1>(16 * j);
            }
            acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc, values, weights);
        }
        out.template select<128, 1>(128 * nt) += acc * (1.f / 256.f);
    }
}
