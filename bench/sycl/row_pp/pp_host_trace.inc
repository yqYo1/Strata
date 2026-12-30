// Diagnostics for a cold, two-window PP pass. No device work, device
// reads or extra queue waits. The router download is live for one layer.
// Read the NVFP4 host copy only after the final existing queue drain.
struct HostTrace {
    static constexpr int width = 128;
    static constexpr int length = 32765;
    static constexpr int segments = (length + width - 1) / width;
    struct Routes { uint64_t ids, weights; };
    std::vector<Routes> rows;
    int visits = 0;

    HostTrace(int64_t start, int64_t n, int64_t window, int64_t chunk, const QsaShapes& s) {
        if (!option("STRATA_ROW_PP_HOST_TRACE", '1')) return;
        if (start != 0 || n != length || window != 16384 || chunk != 2048 ||
            s.page_size != 4 || s.head_dim != 256 || s.n_head_kv != 2 || s.n_head != 16)
            throw std::runtime_error("unexpected PP trace extent");
        rows.resize(40 * segments);
    }

    // This diagnostic compares byte streams, including routing weight
    // bits. Always use memcpy for the unaligned, differently typed data.
    static uint64_t fold(uint64_t h, const void *src, size_t n) {
        auto *p = static_cast<const unsigned char *>(src);
        if (!p || (n & 7)) throw std::runtime_error("invalid PP hash input");
        for (size_t i = 0; i < n; i += 8) {
            uint64_t u;
            std::memcpy(&u, p + i, sizeof(u));
            h = (h ^ u) * 0x9e3779b185ebca87ULL;
            h ^= h >> 29;
        }
        return h;
    }

    static constexpr uint64_t seed = 0xcbf29ce484222325ULL;

    void take(int64_t layer, int64_t pos, int64_t n, const int32_t *ids, const float *weights) {
        if (rows.empty()) return;
        if (visits >= 80 || layer != visits % 40 || pos != (visits / 40) * 16384 ||
            n != (pos ? 16381 : 16384))
            throw std::runtime_error("unexpected PP trace order");
        ++visits;
        for (int i = 0; i < n; i += width) {
            const size_t count = 8 * std::min<int64_t>(width, n - i);
            rows[layer * segments + (pos + i) / width] =
                {fold(seed, ids + 8 * i, count * sizeof(*ids)),
                 fold(seed, weights + 8 * i, count * sizeof(*weights))};
        }
    }

    template<class State>
    static uint64_t plane(const State& st, const void *p, int first, int n, size_t step) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(st.host_cpu_base);
        const uintptr_t ptr = reinterpret_cast<uintptr_t>(p);
        const size_t limit = st.host_allocation_bytes;
        // A segment starts at a page boundary and the last segment has
        // one valid cell per head in its last four-cell page.
        const size_t end = size_t((first + n + 3) / 4) * 8 * step;
        if (!base || !ptr || base != reinterpret_cast<uintptr_t>(st.host_device_base) ||
            ptr < base || end > limit || ptr - base > limit - end)
            throw std::runtime_error("invalid PP trace plane");
        const auto *start = st.host_cpu_base + (ptr - base) + size_t(first) * 2 * step;
        const size_t whole = size_t(n / 4) * 8 * step;
        auto h = fold(seed, start, whole);
        if (n % 4)
            for (int head = 0; head < 2; ++head)
                h = fold(h, start + whole + head * 4 * step, (n % 4) * step);
        return h;
    }

    template<class Session>
    void report(const Session& ss) const {
        if (rows.empty()) return;
        if (visits != 80) throw std::runtime_error("incomplete PP host trace");
        for (int layer = 0; layer < 40; ++layer) {
            for (int i = 0; i < segments; ++i) {
                const int pos = width * i;
                const int n = std::min(width, length - pos);
                auto r = rows[layer * segments + i];
                std::fprintf(stderr, "ROWPPHOST %d %d %d %016llx %016llx\n", layer, pos, n,
                             (unsigned long long) r.ids, (unsigned long long) r.weights);
                if (layer % 4 != 3) continue;
                const auto& st = ss.qsa_states[layer / 4];
                if (st.kv_mode != 1 || !st.kv_nvfp4 || st.n_pages < (length + 3) / 4)
                    throw std::runtime_error("unexpected PP trace KV format");
                const auto& h = st.host;
                std::fprintf(stderr, "ROWPPKV %d %d %d %016llx %016llx %016llx %016llx\n",
                             layer, pos, n,
                             (unsigned long long) plane(st, h.k_q, pos, n, 128),
                             (unsigned long long) plane(st, h.k_scale, pos, n, 16),
                             (unsigned long long) plane(st, h.v_q, pos, n, 128),
                             (unsigned long long) plane(st, h.v_scale, pos, n, 16));
            }
        }
    }
};
