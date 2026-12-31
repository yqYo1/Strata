    const auto policy = qwen4_pp_history();
    if (!policy.mode || rows <= kRows) {
        if (!original()) return false;
        if (kQwen4Draft) std::fprintf(stderr, "ROWRESTORE 0 %zu 0 0 0 0\n", rows);
    } else {
        // The input codes, scales and CPU RoPE tables are the same as for
        // record_kv. No writer to the live conversation during this call.
        using namespace kernels;
        constexpr int panel = 128, width = 2048, kv = 2 * 128;
        constexpr size_t capacity = kRing + kRows, packed = panel * width;
        static_assert(panel % kRows == 0 && packed % 256 == 0);
        static_assert(packed + panel * (kv * 2 + 128) * sizeof(float) <= capacity * width);
        if (!kQwen4Draft || N_ != width || NKV_ != 2 || L_ != 5 || HD_ != 128 ||
            window_ != 2048 || epoch_ < 0 || lo < 0 || lo >= hi || hi > 1048576 ||
            hi - lo >= window_ || rows > size_t(hi - lo) || !log_on_ ||
            !cs_ || !cs_->is_in_order() || !common_queue_.usable() || pend_pos0_ >= 0 ||
            !rb_q_ || !rb_d_ || !rb_pos_ || !tag_ || !d_meta_ || !h_meta_)
            throw std::runtime_error("PP history geometry or queue");
        for (size_t i = 0; i < rows; ++i)
            if (pos[i] < lo || pos[i] >= hi || (i && pos[i] <= pos[i-1]))
                throw std::runtime_error("PP history position");
        // Keep all positions and scales. Reuse only one panel of codes
        // at a time, followed by disjoint projection and RoPE scratch.
        auto *key = reinterpret_cast<float*>(rb_q_ + packed);
        float *value = key + panel * kv;
        float *angles = value + panel * kv;
        Df2Mat proj[5][2];
        const float *knorm[5];
        for (int l = 0; l != L_; ++l) {
            const auto path = "layers." + std::to_string(l) + ".self_attn.";
            auto bind = [&](const char* name, float* y) {
                const auto& t = find(path + name);
                if (t.dtype != "q4_0" || t.rows != kv || t.cols != width)
                    throw std::runtime_error("PP history projection");
                return Df2Mat{blob_ + t.off, y, kv, true};
            };
            proj[l][0] = bind("k_proj.weight", key);
            proj[l][1] = bind("v_proj.weight", value);
            knorm[l] = f32(path + "k_norm.weight");
        }

        auto pp_sync = [&] {
            if (common_queue_.checked()) common_queue_.finish(cs_);
            else cs_->wait_and_throw();
            if (dpct::strata_common_async_failed.load())
                throw std::runtime_error("PP history queue failure");
        };
        struct Logged {
            const int8_t* codes;
            const float *scale, *rope;
            const int32_t* index;
            size_t n;
        };
        const Logged full{q.data(), d.data(), tab.data(), pos.data(), rows};
        struct Counts { int panels = 0, projections = 0, writes = 0; };
        auto pp_restore = [&](int mode, Logged src) {
            Counts out;
            CommonTransfer pending(*this);
            h_meta_[18] = epoch_;
            cs_->memcpy(d_meta_, h_meta_, kMetaInts * 4);
            cs_->memcpy(rb_d_, src.scale, src.n * nd * sizeof(float));
            cs_->memcpy(rb_pos_, src.index, src.n * sizeof(int32_t));
            for (size_t b = 0; b < src.n; b += panel) {
                const int m = int(std::min<size_t>(panel, src.n - b));
                cs_->memcpy(rb_q_, src.codes + b * width, size_t(m) * width);
                cs_->memcpy(angles, src.rope + b * 128, size_t(m) * 128 * sizeof(float));
                ++out.panels;
                const int step = mode >= 3 ? m : kRows;
                for (int l = 0; l < L_; ++l) {
                    if (policy.audit) cs_->memset(key, 0xff, 2 * panel * kv * sizeof(float));
                    if (mode == 2 || mode == 4)
                        df2_prefill_gemm(proj[l], 2, rb_q_, rb_d_ + b * nd, width, m, cs_);
                    else
                        df2_gemm(proj[l], 2, rb_q_, rb_d_ + b * nd, width, m, cs_);
                    ++out.projections;
                    for (int i = 0; i < m; i += step) {
                        df2_kv_ring(key + i * kv, value + i * kv, knorm[l], rb_pos_ + b + i,
                                    angles + i * 128, kring_[l], vring_[l], kRing,
                                    std::min(step, m - i), NKV_, eps_, cs_, tag_, d_meta_ + 18);
                        ++out.writes;
                    }
                }
            }
            pp_sync();
            pending.complete = true;
            return out;
        };

        Counts used;
        if (!policy.audit) {
            used = pp_restore(policy.mode, full);
        } else {
            // Compare the entire live ring, including untouched slots.
            // The old call is the control. Do not leave its results under
            // the tested stores, even for partial or disjoint row sets.
            struct Image {
                std::vector<float> data;
                std::vector<int64_t> tags;
            } before, expected, actual, seed;
            constexpr size_t plane = size_t(kRing) * kv;
            if (!debug_ring(before.data, before.tags, err) || !original() ||
                !debug_ring(expected.data, expected.tags, err)) return false;
            pp_sync();
            bool active[kRing]{};
            for (int32_t p : pos) {
                const int slot = p % kRing;
                if (active[slot] || expected.tags[slot] != ((int64_t(epoch_) << 32) | p))
                    throw std::runtime_error("PP history reference tag");
                active[slot] = true;
            }
            for (int s = 0; s < kRing; ++s) {
                if (!active[s] && before.tags[s] != expected.tags[s])
                    throw std::runtime_error("PP history untouched tag");
                for (int h = 0; h < L_ * 2 * NKV_; ++h) {
                    const size_t i = (size_t(h) * kRing + s) * HD_;
                    if (active[s]) {
                        for (int j = 0; j < HD_; ++j)
                            if (!std::isfinite(expected.data[i + j]))
                                throw std::runtime_error("PP history nonfinite reference");
                    } else if (std::memcmp(before.data.data() + i, expected.data.data() + i, HD_ * 4)) {
                        throw std::runtime_error("PP history reference clobber");
                    }
                }
            }
            auto compare = [&](int mode, Logged sample) {
                seed = expected;
                for (size_t i = 0; i < sample.n; ++i) {
                    const int s = sample.index[i] % kRing;
                    seed.tags[s] = -1;
                    for (int h = 0; h < L_ * 2 * NKV_; ++h)
                        std::memset(seed.data.data() + (size_t(h) * kRing + s) * HD_, 0xff, HD_ * 4);
                }
                {
                    CommonTransfer pending(*this);
                    for (int l = 0; l < L_; ++l) {
                        cs_->memcpy(kring_[l], seed.data.data() + l * 2 * plane, plane * 4);
                        cs_->memcpy(vring_[l], seed.data.data() + (l * 2 + 1) * plane, plane * 4);
                    }
                    cs_->memcpy(tag_, seed.tags.data(), kRing * 8);
                    cs_->memset(rb_q_, 0xff, capacity * width);
                    cs_->memset(rb_d_, 0xff, capacity * nd * sizeof(float));
                    cs_->memset(rb_pos_, 0, capacity * sizeof(int32_t));
                    pp_sync();
                    pending.complete = true;
                }
                auto counts = pp_restore(mode, sample);
                if (!debug_ring(actual.data, actual.tags, err)) throw std::runtime_error(err);
                pp_sync();
                if (expected.tags != actual.tags ||
                    std::memcmp(expected.data.data(), actual.data.data(), expected.data.size() * 4)) {
                    size_t j = 0;
                    while (j < expected.data.size() &&
                           !std::memcmp(expected.data.data() + j, actual.data.data() + j, 4)) ++j;
                    std::fprintf(stderr, "ROWRESTOREDIFF %d %zu %zu %d\n",
                                 mode, sample.n, j, int(expected.tags != actual.tags));
                    throw std::runtime_error("PP history discrepancy");
                }
                std::fprintf(stderr, "ROWRESTOREOK %d %zu %d %d %d %zu %zu\n", mode, sample.n,
                             counts.panels, counts.projections, counts.writes,
                             expected.data.size(), expected.tags.size());
                return counts;
            };
            constexpr size_t test = panel + kRows - 1;
            if (rows < 2 * test) throw std::runtime_error("short PP history proof");
            std::vector<int8_t> qq(test * nq);
            std::vector<float> dd(test * nd), tt(test * 128);
            std::vector<int32_t> ii(test);
            for (size_t j = 0; j < test; ++j) {
                const size_t r = 2 * j + 1;
                std::memcpy(&qq[j * nq], &q[r * nq], nq);
                std::memcpy(&dd[j * nd], &d[r * nd], nd * 4);
                std::memcpy(&tt[j * 128], &tab[r * 128], 128 * 4);
                ii[j] = pos[r];
            }
            for (int mode = 1; mode <= 4; ++mode) {
                for (size_t n : {size_t(9), size_t(16)})
                    compare(mode, {qq.data(), dd.data(), tt.data(), ii.data(), n});
                for (size_t n = panel - 1; n <= test; ++n)
                    compare(mode, {qq.data(), dd.data(), tt.data(), ii.data(), n});
                used = compare(mode, full);
            }
        }
        std::fprintf(stderr, "ROWRESTORE %d %zu %d %d %d %d\n", policy.mode, rows,
                     used.panels, used.projections, used.writes, int(policy.audit));
    }
