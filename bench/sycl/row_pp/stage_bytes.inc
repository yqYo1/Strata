// PP-only scratch for a single 1M NVFP4 identity-mapped stage.
// No pointer survives the last kernel on this in-order queue.
namespace strata::prefill::row_bytes {
using strata::kernels::QsaAttnPools;
using strata::kernels::QsaShapes;

inline unsigned option(const char *key, char last) {
    auto *s = std::getenv(key);
    if (!s)
        return 0;
    if (s[0] < '0' || s[0] > last || s[1])
        throw std::runtime_error("invalid PP expansion setting");
    return unsigned(s[0] - '0');
}

inline unsigned variant(unsigned mask) {
    // One bit per conversion, then the independent probability orientation.
    return 1u + 32u * (mask & 3u) + ((mask & 4u) ? 4u : 0u);
}

struct Prefix {
    static constexpr size_t per_page = 2 * 4 * 128;
    static constexpr size_t max_pages = 8192;
    static constexpr size_t capacity = 262144;
    static constexpr size_t offset = (capacity - 2 * max_pages) * per_page;
    static_assert(offset >= max_pages * per_page && offset % 256 == 0);

    size_t occupied;
    size_t end;
    int8_t *key, *value;
    const int8_t *view(sycl::queue &q, int8_t *p) const {
        const size_t bytes = occupied * per_page;
        const size_t limit = end;
        int8_t *output = p + offset;
        // Rows in a page are contiguous, four per KV head. Avoid
        // consuming any uncommitted row in the last partial page.
        q.parallel_for(sycl::range<1>(bytes), [=](sycl::id<1> it) {
            size_t i = it[0];
            size_t cell = (i / per_page) * 4 + ((i / 128) & 3);
            uint8_t code = cell < limit ? uint8_t(p[i]) : uint8_t(0);
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                int m = (code >> (4 * part)) & 7;
                int mag = m <= 4 ? m : m == 7 ? 12 : 2 * m - 4;
                output[2 * i + part] = int8_t((code & (8 << (4 * part))) ? -mag : mag);
            }
        });
        return output;
    }
    QsaAttnPools prepare(sycl::queue &q, QsaAttnPools pools, unsigned mask) const {
        if (mask & 1u)
            pools.k_q = view(q, key);
        if (mask & 2u)
            pools.v_q = view(q, value);
        return pools;
    }
};

struct Pass {
    sycl::queue &q;
    unsigned choice;
    bool audit;
    float *reference = nullptr;
    uint32_t *counts = nullptr;
    static constexpr size_t max_words = 2048 * 16 * 256;
    static constexpr size_t strip = 32;

    explicit Pass(sycl::queue &queue)
        : q(queue), choice(option("STRATA_ROW_PP_E2M1", '7')),
          audit(option("STRATA_ROW_PP_E2M1_CHECK", '1') != 0) {
        if (audit && choice != 7)
            throw std::runtime_error("check all PP variants");
    }
    Pass(const Pass &) = delete;
    ~Pass() {
        if (!reference && !counts)
            return;
        q.wait();
        if (reference)
            sycl::free(reference, q);
        if (counts)
            sycl::free(counts, q);
    }

    // One device reference per macro window. Report all covered words,
    // including nonfinite pairs, through independent host-visible results.
    void reserve() {
        if (!reference)
            reference = sycl::malloc_device<float>(max_words, q);
        if (!counts)
            counts = sycl::malloc_host<uint32_t>(max_words / strip, q);
        if (!counts || !reference)
            throw std::bad_alloc();
    }

    void compare(const float *candidate, size_t words, unsigned mask) {
        const size_t parts = words / strip;
        auto *results = counts;
        auto *base = reference;
        std::fill_n(results, parts, 0u);
        q.parallel_for(sycl::range<1>(parts), [=](sycl::id<1> at) {
             uint32_t count = 0, first = 0;
#pragma unroll
             for (unsigned i = 0; i < strip; ++i) {
                 size_t pos = at[0] * strip + i;
                 auto a = sycl::bit_cast<uint32_t>(base[pos]);
                 auto b = sycl::bit_cast<uint32_t>(candidate[pos]);
                 if (a != b || (a & 0x7f800000u) == 0x7f800000u) {
                     if (!count)
                         first = i;
                     ++count;
                 }
             }
             results[at[0]] = 1u + count + (first << 8);
         }).wait_and_throw();
        size_t changed = 0, first = words;
        for (size_t r = 0; r < parts; ++r) {
            uint32_t entry = results[r];
            if (!entry || (entry >> 8) >= strip || (entry & 255u) > strip + 1 || !(entry & 255u))
                throw std::runtime_error("incomplete PP comparison");
            if (entry == 1)
                continue;
            if (!changed)
                first = r * strip + (entry >> 8);
            changed += (entry & 255u) - 1;
        }
        if (changed) {
            // Both device images are still live.
            q.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) {
                 results[0] = sycl::bit_cast<uint32_t>(base[first]);
                 results[1] = sycl::bit_cast<uint32_t>(candidate[first]);
             }).wait_and_throw();
            std::fprintf(stderr, "ROWBYTEDIFF %u %zu %zu %08x %08x\n", mask, changed, first, results[0],
                         results[1]);
            throw std::runtime_error("PP scratch comparison");
        }
    }

    void attend(qwen4::QsaTrial &trial, const float *query, const QsaAttnPools &pools, const int32_t *ids,
                const int32_t *steps, int64_t cap, const QsaShapes &s, float *output, int64_t pos,
                int64_t n, int64_t layer, bool allowed, int64_t pages, int64_t total, int8_t *k,
                int8_t *v) {
        bool use = allowed && trial.attention() == 1 && !trial.checking() && q.is_in_order() && k && v &&
                   k == pools.k_q && v == pools.v_q && k != v && pools.nvfp4 &&
                   pages == int64_t(Prefix::capacity) && total == pages && s.n_head == 16 &&
                   s.n_head_kv == 2 && s.page_size == 4 && s.head_dim == 256 && n >= 2044 && n <= 2048 &&
                   pos >= 0 && pos <= int64_t(Prefix::max_pages * 4) - n;
        unsigned mask = use ? choice : 0;
        if (audit && !use)
            throw std::runtime_error("PP scratch audit outside envelope");
        if (choice || audit || std::getenv("STRATA_ROW_PP_E2M1"))
            std::fprintf(stderr, "ROWBYTES %u %u %d %lld %lld %lld\n", choice, mask, int(audit),
                         (long long)layer, (long long)pos, (long long)n);
        if (!mask) {
            trial.attend(query, pools, ids, steps, cap, s, output, n);
            return;
        }
        size_t end = size_t(pos + n);
        Prefix prefix{(end + 3) / 4, end, k, v};
        size_t words = size_t(n) * 16 * 256;
        if (audit) {
            reserve();
            auto submit = [&](unsigned m, float *dst) {
                auto local = prefix.prepare(q, pools, m);
                q.memset(dst, 255, words * sizeof(float));
                if (!strata::kernels::qsa_prompt_attn_esimd(query, local, ids, steps, cap, s, dst, n, &q,
                                                            variant(m)))
                    throw std::runtime_error("PP witness declined");
            };
            submit(0, reference);
            for (unsigned i = 1; i < 7; ++i) {
                submit(i, output);
                compare(output, words, i);
            }
            q.memset(output, 255, words * sizeof(float));
        }
        auto local = prefix.prepare(q, pools, mask);
        trial.attend(query, local, ids, steps, cap, s, output, n, variant(mask));
        if (audit) {
            compare(output, words, mask);
            std::fprintf(stderr, "ROWBYTEOK %lld %lld %zu %zu\n", (long long)layer, (long long)pos, words,
                         prefix.occupied * prefix.per_page);
        }
    }
};
} // namespace strata::prefill::row_bytes
