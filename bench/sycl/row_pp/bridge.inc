// Inside bind_cache, after checking all physical slot owners. Leave the
// original plan intact unless the whole window can read host USM.
if (const char* bridge = std::getenv("STRATA_ROW_PP_BRIDGE"); bridge && *bridge=='1' && valid) {
    std::vector<PrefillSpans> plans;
    plans.reserve(40);
    std::size_t extra = 0;
    bool eligible = true;
    for (int l=0;l<40;++l) {
        const auto& b = s.cache[l];
        plans.emplace_back(b.misses,b.count);
        extra += plans.back().extra*s.format.stride(l);
        if (!prefill_host_layer(ctx,bases[l],tails[l],s.format.stride(l))) {
            eligible = false;
            break;
        }
    }
    if (eligible && extra) {
        for (int l=0;l<40;++l) {
            if (!plans[l].extra) continue;
            auto& b = s.cache[l];
            const auto stride = s.format.stride(l);
            plans[l].pack(b,s.weights,stride);
            if (s.check_copy) {
                // The sweep checks the new slab. Also compare any bypassed
                // resident copy to the mapped oracle before starting.
                std::vector<uint8_t> back(stride);
                for (int i=0;i<b.count;++i) {
                    const int e = b.misses[i];
                    if (const auto* slot = kept[l*256+e]) {
                        s.q.memcpy(back.data(),slot,stride).wait_and_throw();
                        if (std::memcmp(back.data(),s.map+s.format.offset(l)+e*stride,stride))
                            throw std::runtime_error("PP bypassed slot mismatch");
                    }
                }
            }
        }
    }
    std::fprintf(stderr,"ROWBRIDGE %d %zu\n",int(eligible),eligible?extra:0);
}
