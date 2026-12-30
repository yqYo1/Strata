    // Check step widths and bounds and count FAST-eligible PV tiles
    // independently of the ESIMD implementation. Identity mapping and
    // two KV heads make contig4 equivalent to one ordered four-cell page.
    // One count per query, before the packed and candidate submissions.
    void coverage(const int32_t *steps, const int32_t *ids, int64_t cap,
                  const int32_t *table, int64_t layer, int64_t pos, int64_t rows) {
        const auto *debug = std::getenv("STRATA_ESIMD_DBG");
        if (!counts || !steps || !ids || !table || cap != 2051 || rows < 2044 || rows > 2048 ||
            (debug && std::strcmp(debug, "0") != 0))
            throw std::runtime_error("invalid PP coverage arguments");
        auto *words = counts;
        static_assert(max_words / strip >= 3 * 2048);
        std::fill_n(words, 3 * rows, 0u);
        q.parallel_for(sycl::range<1>(rows), [=](sycl::id<1> id) {
            const size_t r = id[0];
            const auto *step = steps + r * strata::kernels::kStepCount;
            const int n = step[strata::kernels::kStepWidth], cells = step[strata::kernels::kStepNKv];
            if (n < 1 || n != (cells < 2051 ? cells : 2051) ||
                cells != pos + int64_t(r) + 1)
                return;
            const int32_t *row = ids + r * cap;
            int first = row[0], full = 0;
            int shifts[4]{}, broken = 0, unordered = 0;
            int previous = -1;
            for (int c = 0; c < ((n + 127) & ~127); c += 32) {
                int base = 0;
                bool fast = true, regular = true;
                const int phase = c < n ? row[c] & 3 : 0;
                for (int i = 0; i < 32; ++i) {
                    int token = c + i < n ? row[c + i] : first;
                    if (token < 0 || token >= cells || table[token / 4] != token / 4 ||
                        (cells <= 2051 && c + i < n && token != c + i))
                        return;
                    if (c + i < n) {
                        unordered += int(token <= previous);
                        int lane = (phase + i) & 3;
                        regular = regular && (token & 3) == lane &&
                                  (!i || !lane || token == previous + 1);
                        previous = token;
                    }
                    if (!(i & 3))
                        base = token;
                    fast = fast && !(base & 3) && token == base + (i & 3);
                }
                if (c + 32 <= n) {
                    if (regular) ++shifts[phase];
                    else ++broken;
                }
                full += int(fast);
            }
            words[r + rows] = unsigned(shifts[0]) | (unsigned(shifts[1]) << 8) |
                              (unsigned(shifts[2]) << 16) | (unsigned(shifts[3]) << 24);
            words[r + 2 * rows] = unsigned(broken) | (unsigned(unordered) << 8);
            words[r] = unsigned(n) | (unsigned(full) << 12);
        }).wait_and_throw();
        int phases[4]{}, irregular = 0, worst = 0, unordered = 0;
        int peak = 0, min_width = 2051, full = 0, parts = 0, rows_with_tail = 0;
        for (int i = 0; i < rows; ++i) {
            int n = counts[i] & 4095, fast = counts[i] >> 12;
            int chunks = (n + 127) / 128 * 4;
            if (!n || n > 2051 || fast > n / 32)
                throw std::runtime_error("invalid identity-mapped PP selection");
            int rejected = counts[i + 2 * rows] & 255;
            int total = rejected;
            for (int j = 0; j < 4; ++j) {
                int amount = (counts[i + rows] >> (8 * j)) & 255;
                if (j == 0 && amount > fast)
                    throw std::runtime_error("aligned PP tile was not FAST");
                phases[j] += amount;
                total += amount;
            }
            if (total != n / 32)
                throw std::runtime_error("invalid PP full tile count");
            irregular += rejected;
            worst = std::max(worst, rejected);
            unordered += !!(counts[i + 2 * rows] >> 8);
            full += fast;
            parts += chunks;
            rows_with_tail += int(fast < chunks);
            peak = std::max(peak, n);
            min_width = std::min(min_width, n);
        }
        std::fprintf(stderr, "ROWPVSHIFT %lld %lld %lld %d %d %d %d %d %d %d\n",
                     (long long)layer, (long long)pos, (long long)rows,
                     phases[0], phases[1], phases[2], phases[3], irregular, worst, unordered);
        std::fprintf(stderr, "ROWPVSHAPE %lld %lld %lld %d %d %d %d %d\n",
                     (long long)layer, (long long)pos, (long long)rows, min_width, peak,
                     full, parts - full, rows_with_tail);
    }
