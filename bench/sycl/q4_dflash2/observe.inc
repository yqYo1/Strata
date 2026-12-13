                // Test-only. At RESTORE no later request may have touched the uploaded state.
                // A streamed map is reset at restore. Look at all owned layers at every boundary.
                if (L < 1 || L > ss.max_cells || ss.qsa_alloc != 10 || !live_ok || (!use_df2 && !use_mtp) ||
                    (use_df2 && !df2.ring_log_on()) || qs.page_size != 4 || qs.n_head_kv != 2 || qs.head_dim != 256) {
                    std::printf("ERR bad target shape or ownership\n");
                    return 1;
                }
                const auto& primary = ss.qsa_states[ss.qsa_primary()];
                const bool streamed = primary.kv_mode == 1;
                unsigned long long calls = 0, lookups = 0, misses = 0;
                for (int i = 0; i < ss.qsa_alloc; ++i) {
                    const auto& st = ss.qsa_states[ss.qsa_ord0 + i];
                    const auto bytes = strata::kernels::kv_block_bytes(qs, strata::core::qsa_kv_format(st));
                    if (!st.kv_nvfp4 || bytes != 2304 || st.kv_mode != primary.kv_mode ||
                        st.n_slots != primary.n_slots || (streamed && (!st.map.ctl || st.map.n_slots != 5120))) {
                        std::printf("ERR unexpected physical KV storage\n");
                        return 1;
                    }
                    if (!streamed) continue;
                    std::array<int32_t, strata::kernels::kKvCtlInts> ctl{};
                    dpct::get_in_order_queue().memcpy(ctl.data(), st.map.ctl, sizeof(ctl)).wait_and_throw();
                    // Control words [4:10] are three native uint64_t counters.
                    uint64_t c[3]{};
                    std::memcpy(c, ctl.data() + 4, sizeof(c));
                    if (ctl[3] || c[0] > c[1] || (restoring ? (c[0] || c[1] || c[2]) : (!c[2] || !c[1]))) {
                        std::fprintf(stderr, "Q4 map failure layer=%d overflow=%d misses=%llu lookups=%llu calls=%llu\n",
                                     i, ctl[3], (unsigned long long)c[0], (unsigned long long)c[1], (unsigned long long)c[2]);
                        std::printf("ERR bad streaming counters\n");
                        return 1;
                    }
                    misses += c[0];
                    lookups += c[1];
                    calls += c[2];
                }
                // A fresh worker has no draft lineage until the next request. Inspect only
                // actual committed target cells here. Hash each valid draft K/V row after GEN/FILL.
                uint64_t ids_hash = fnv1a(live.data(), live.size() * sizeof(live[0]));
                uint64_t ring = 1469598103934665603ull, suffix = ring;
                int64_t count = 0, recent = 0;
                if (use_df2 && !restoring) {
                    constexpr int slots = strata::core::Dflash2Drafter::kRing;
                    constexpr int planes = 5 * 2 * 2, hd = 128;
                    std::vector<float> data;
                    std::vector<int64_t> tags;
                    std::string why;
                    if (!df2.debug_ring(data, tags, why) || tags.size() != slots || data.size() != slots * planes * hd) {
                        std::printf("ERR reading DFlash2 ring\n");
                        return 1;
                    }
                    for (int64_t pos = std::max<int64_t>(0, L - 2047); pos < L; ++pos) {
                        const int slot = int(pos % slots);
                        if (tags[slot] != ((int64_t(df2.epoch()) << 32) | pos)) continue;
                        ++count;
                        const bool tail = pos >= ss.max_cells - 17;
                        if (tail) ++recent;
                        ring = fnv1a(&pos, sizeof(pos), ring);
                        for (int plane = 0; plane < planes; ++plane) {
                            const float* row = data.data() + (size_t(plane) * slots + slot) * hd;
                            for (int d = 0; d < hd; ++d) if (!std::isfinite(row[d])) {
                                std::printf("ERR nonfinite draft state\n");
                                return 1;
                            }
                            ring = fnv1a(row, hd * sizeof(float), ring);
                            if (tail) suffix = fnv1a(row, hd * sizeof(float), suffix);
                        }
                    }
                }
                std::fprintf(stderr, "Q4 extent restore=%d L=%lld ids=%016llx map=%d slots=%lld calls=%llu "
                                     "look=%llu miss=%llu bytes=%llu epoch=%d valid=%lld recent=%lld ring=%016llx suffix=%016llx\n",
                             int(restoring), (long long)L, (unsigned long long)ids_hash, int(streamed),
                             (long long)primary.n_slots, calls, lookups, misses, misses * 2304ull, use_df2 ? df2.epoch() : 0,
                             (long long)count, (long long)recent, (unsigned long long)ring, (unsigned long long)suffix);
