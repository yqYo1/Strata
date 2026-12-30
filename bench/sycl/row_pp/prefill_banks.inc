// These buffers belong to the current PP loan. A Sweep never frees them.
// Queue order is GEMM, routing download, row groups, next layer GEMM.
struct PrefillBanks {
    static constexpr size_t gate_bytes = sizeof(uint32_t) * pp::byte_scratch_words;
    static constexpr size_t down_bytes = gate_bytes / 2;
    static_assert(gate_bytes == (64u << 20) && down_bytes == (32u << 20));
    static_assert(sizeof(pp::Token) == 2368 && sizeof(pp::Panel) == 51264);
    static_assert(sizeof(pp::Link) == 8 && sizeof(int) == 4);
    static_assert(Layout::weights == 2048 * 512);

    uint32_t *gate = nullptr;
    uint32_t *down = nullptr;
    uint32_t *adjacent = nullptr;
    unsigned choice = 0;
    unsigned groups = 0;
    unsigned large = 0;
    unsigned largest = 0;

    void bind(sycl::queue &q, void *gs, void *ws) {
        const char *v = std::getenv("STRATA_ROW_PP_BANKS");
        if (!v || !*v || v[1] || *v < '0' || *v > '3')
            throw std::invalid_argument("PP product selection");
        choice = unsigned(*v - '0');
        if (!gs || !ws || uintptr_t(gs) % 256 || uintptr_t(ws) % 256 ||
            uintptr_t(ws) <= uintptr_t(gs) || uintptr_t(ws) - uintptr_t(gs) != gate_bytes + 256 ||
            sycl::get_pointer_type(gs, q.get_context()) != sycl::usm::alloc::device ||
            sycl::get_pointer_type(ws, q.get_context()) != sycl::usm::alloc::device ||
            sycl::get_pointer_type(static_cast<uint8_t *>(ws) + down_bytes + 255, q.get_context())
                != sycl::usm::alloc::device || !q.is_in_order())
            throw std::runtime_error("PP product loan");
        if (choice & 2u) {
            gate = static_cast<uint32_t *>(gs);
            adjacent = static_cast<uint32_t *>(ws);
        }
        if (choice & 1u) down = static_cast<uint32_t *>(ws);
    }

    void record(int layer, int count) {
        ++groups;
        large += count >= (layer < 5 ? 15 : 13);
        largest = std::max(largest, unsigned(count));
    }

    void report(int rows) const {
        if (!groups || largest > 16 || !gate || !down ||
            ((down != gate) != bool(choice & 1u)))
            throw std::runtime_error("PP product coverage");
        std::fprintf(stderr, "ROWPPBANK %u %d %u %u %u %zu\n",
                     choice, rows, groups, large, largest, choice & 2u ? 0 : gate_bytes);
    }

    // Audit a logical four-coefficient column against the original packed
    // bytes. The producer reads u32 words and writes two VNNI streams.
    // Here derive one byte/nibble at a time, including the signed 6b tail.
    template<bool Down, bool Six, int Format>
    static void verify(sycl::queue &q, pp::Group group, uint32_t *dst, size_t capacity,
                       uint32_t pattern, int *bad) {
        constexpr int roles = Down ? 1 : 2;
        constexpr int words = Layout::weights / 4;
        constexpr bool packed = Format == 2;
        static_assert(!packed || !Six);
        const size_t quads = group.count * roles * words;
        if (quads * 8 > capacity) throw std::runtime_error("PP bank extent");
        q.parallel_for(sycl::range<1>(quads), [=](sycl::id<1> id) {
            int slot = id[0] / words;
            int i = id[0] % words, col = i % 16;
            int tile = i / 128, segment = (i / 16) % 8;
            auto src = group.weight[slot / roles] + (Down ? 2 : slot % roles) * Layout::gate_bytes;
            const auto *p = dst + 2 * slot * words;
            int tag = src[(Six ? 3 : 2) * words + tile * 16 + col];
            int offset = tag & 7;
            if (offset >= 4) offset -= 8;
            unsigned hi = packed ? p[words + (i / 32) * 16 + col] >> ((segment & 1) * 16)
                                 : p[words + i];
            unsigned lo = p[i];
            bool invalid = false;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int k = segment * 4 + j;
                int n = (tile * 4 + k / 8) * 64 + 4 * col + (k % 8) / 2;
                int v = (src[n] >> (4 * (k % 2))) & 15;
                if constexpr (Six) {
                    int h = 2 * words + (tile * 2 + k / 16) * 64 + 4 * col + (k % 16) / 4;
                    v += ((src[h] >> (2 * (k % 4))) & 3) * 16;
                    if (v >= 32) v -= 64;
                }
                unsigned need = (tag / 8) * (2 * v + (Six ? 1 - 4 * offset : -15 - offset));
                unsigned top = (hi >> ((packed ? 4 : 8) * j)) & (packed ? 15u : 255u);
                invalid |= ((lo >> (8 * j)) & 255) != (need & 255);
                invalid |= top != ((need >> 8) & (packed ? 15u : 255u));
            }
            if constexpr (packed)
                if (i < words / 2 && p[words + words / 2 + i] != pattern) invalid = true;
            if (invalid) flag(bad, Down ? 2 : 1);
        });
        untouched(q, dst, 2 * quads, capacity, pattern, bad);
    }

    static void flag(int *bad, int kind) {
        sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(*bad).fetch_or(kind);
    }

    static void untouched(sycl::queue &q, uint32_t *dst, size_t first, size_t capacity,
                          uint32_t pattern, int *bad) {
        q.parallel_for(sycl::range<1>(capacity / 4 - first + 64), [=](sycl::id<1> i) {
            if (dst[first + i[0]] != pattern) flag(bad, first ? 4 : 8);
        });
    }

    // Preserve grouped_bytes and its integer and floating-point order.
    // Down uses a single role per expert, at most 16 * 2 MiB.
    template<int gate_format, int down_format, int wide_format>
    void product(sycl::queue &q, int layer, const pp::Group &group, const int *tok,
                 const float *signs, pp::Panel *panels, size_t capacity, float *out,
                 const pp::Token *input, int *bad) const {
        if (!down || !gate || layer < 0 || layer >= 40 || group.count < 1 || group.count > 16 ||
            !tok || !signs || !panels || !out || !input || capacity < size_t(group.padded[group.count] / 8))
            throw std::invalid_argument("PP split product arguments");
        constexpr unsigned fill = gate_format == 0 ? 0x5au : 0xa5u;
        constexpr uint32_t pattern = fill * 0x01010101u;
        constexpr uint32_t other = ~pattern;
        const size_t capacity_down = down == gate ? gate_bytes : down_bytes;
        if (bad) {
            q.memset(gate, fill, gate_bytes + 256);
            if (gate != down || adjacent)
                q.memset(gate != down ? down : adjacent, fill ^ 255u, down_bytes + 256);
        }
        pp::gather<128>(q, group, tok, input, panels);
        pp::byte_product<false, false, gate_format>(gate, q, group, panels, out);
        if (bad) {
            verify<false, false, gate_format>(q, group, gate, gate_bytes, pattern, bad);
            if (gate != down || adjacent)
                untouched(q, gate != down ? down : adjacent, 0, down_bytes, other, bad);
            if (gate == down) q.memset(down, fill ^ 255u, capacity_down + 256);
        }
        pp::pack<true, 32, 4>(q, group, nullptr, tok, signs + layer * 2560 + 2048, panels);
        if (layer < 5)
            pp::byte_product<true, false, down_format>(down, q, group, panels, out);
        else
            pp::byte_product<true, true, wide_format>(down, q, group, panels, out);
        if (bad) {
            if (layer < 5) verify<true, false, down_format>(q, group, down, capacity_down, other, bad);
            else verify<true, true, wide_format>(q, group, down, capacity_down, other, bad);
            if (gate != down) verify<false, false, gate_format>(q, group, gate, gate_bytes, pattern, bad);
            else if (adjacent) untouched(q, adjacent, 0, down_bytes, other, bad);
        }
    }
};
