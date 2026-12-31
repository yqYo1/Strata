// Included in the same translation unit as the pinned QSA graph
// specializations. Do not change scales, KV layout or accumulation order.
namespace row_tg::attention {
namespace detail {
using namespace row_tg::vector_decode;
constexpr int kCapacity = 2051;
static_assert(G == 8 && HD == 256 && CHUNK == 64 && THREADS == 256);

template <int Mask>
void launch(sycl::queue &q, const float *x, strata::kernels::QsaAttnPools p,
            const int32_t *pages, const int32_t *s, strata::kernels::QsaShapes sh,
            float *scratch, float *y, int n) {
    constexpr int chunks = (kCapacity + CHUNK - 1) / CHUNK;
    const long long stride = strata::kernels::qsa_decode_attn_scratch_floats(kCapacity, sh);
    auto *m = scratch + size_t(chunks) * sh.n_head * HD;
    auto *l = m + size_t(chunks) * sh.n_head;
    const float scale = 1.f / std::sqrt(float(HD));
    q.parallel_for(sycl::nd_range<3>({size_t(n), size_t(sh.n_head_kv), size_t(chunks * THREADS)},
                                      {1, 1, THREADS}),
                   [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
        chunk_vector_codes_kernel<4, (Mask < 0 ? 0 : Mask)>(
            x, p, pages, s, sh.n_head_kv, sh.page_size, scale, scratch, m, l,
            chunks, kCapacity, stride);
    });
    q.parallel_for(sycl::nd_range<3>({1, size_t(n), size_t(sh.n_head * THREADS)}, {1, 1, THREADS}),
                   [=](sycl::nd_item<3>) {
        if constexpr (Mask < 0) attn_merge_kernel(scratch, m, l, chunks, y, stride);
        else attn_merge_active_kernel(scratch, m, l, chunks, y, stride, s);
    });
}
}  // namespace detail

void enqueue(const float *x, const strata::kernels::QsaAttnPools &p,
             const int32_t *pages, const int32_t *s, int64_t cap,
             const strata::kernels::QsaShapes &sh, float *scratch,
             float *y, int64_t n, void *stream) {
    // Invalidate the capture after end_recording rather than unwinding
    // a recording queue on an unsupported geometry.
    if (!current || current->width != n || !p.nvfp4 || !p.k_q || !p.v_q ||
        !p.k_scale || !p.v_scale || !p.page_table || !scratch || !pages ||
        !s || !x || !y || !stream || cap != detail::kCapacity || sh.head_dim != 256 ||
        sh.n_head != 16 || sh.n_head_kv != 2 || sh.page_size != 4) {
        if (current) current->valid = false;
        return;
    }
    ++current->count;
    if (current->mode == 0) {
        strata::kernels::qsa_decode_attn_batch(x, p, pages, s, cap, sh, scratch, y, n, stream);
        return;
    }
    // Use the original capture queue, with no transient device allocations.
    auto &q = *strata::q_of(stream);
    using Entry = decltype(&detail::launch<0>);
    static constexpr Entry by_mode[] = {
        detail::launch<-1>, detail::launch<0>, detail::launch<1>,
        detail::launch<2>, detail::launch<3>, detail::launch<4>,
        detail::launch<5>, detail::launch<6>, detail::launch<7>,
    };
    by_mode[current->mask() + 1](q, x, p, pages, s, sh, scratch, y, int(n));
}
}  // namespace row_tg::attention
