// Layer-local weight views in the layer-major prompt pass. These expire
// before the MoE sweep. The first 32 MiB of Gemm scratch remain available
// to the PLE key and every unselected native projection.
struct PrefillLayerWeights {
    enum Role { GdnQkv, GdnGate, GdnOut, Query, Key, Value, AttentionOut, SharedGate, SharedUp, SharedDown };
    struct Slot {
        uint16_t *base;
        int64_t k, n;
        unsigned selector;
        int64_t calls = 0, expanded = 0, reused = 0, ordinary = 0;
        const void *blocks = nullptr;
        int type = -1;
    };
    Slot entries[10];
    unsigned mask;
    int64_t chunks;
    sycl::queue *q;

    PrefillLayerWeights(uint16_t *upper, uint16_t *ws, uint16_t *gu, uint16_t *down,
                        sycl::queue *queue, unsigned requested, int64_t nc)
        : entries{
            {upper, 2048,8192,1}, {ws,2048,4096,1}, {ws + (8u << 20),4096,2048,1},
            {upper, 2048,8192,2}, {ws,2048,512,2},  {ws + (1u << 20) + 128,2048,512,2},
            {ws + (8u << 20),4096,2048,2},
            {gu,2048,512,4}, {gu + (1u << 20),2048,512,4}, {down,512,2048,4}},
          mask(nc > 1 ? requested : 0u), chunks(nc), q(queue) {}

    bool project(Role id, int64_t chunk, Gemm& gm, const core::WeightRef* w, const uint16_t* x,
                 float* y, int64_t t, const std::string& name, std::string& err,
                 int64_t ldy = 0, int64_t ldx = 0) {
        Slot& slot = entries[id];
        if (!w || !w->native_data || !slot.base || !x || !y || ldy != 0 ||
            slot.calls != chunk || chunk >= chunks ||
            w->ne0 != slot.k || w->ne1 != slot.n || (ldx && ldx != slot.k) ||
            t < 1 || t > 2048 || slot.n * slot.k > (16u << 20))
            throw std::runtime_error("PP projection shape or order " + name);
        ++slot.calls;
        if (!(mask & slot.selector)) {
            ++slot.ordinary;
            return native_proj(gm, w, x, y, t, name, err, ldy, ldx);
        }
        if (chunk == 0) {
            slot.type = w->native_type;
            slot.blocks = w->native_data;
            strata::kernels::dequant_f16(slot.type, slot.blocks, 0, slot.n, slot.k, slot.base, q);
            ++slot.expanded;
        } else if (slot.type != w->native_type || slot.blocks != w->native_data) {
            throw std::runtime_error("PP projection identity " + name);
        } else {
            ++slot.reused;
        }
        gm.f16(x, slot.base, y, t, slot.n, slot.k, ldy, 0.0f);
        return true;
    }

    void finish(bool qsa, uint64_t (&counts)[4]) const {
        for (const auto& slot : entries) {
            const bool active = slot.selector == 4 || slot.selector == (qsa ? 2u : 1u);
            const bool cache = active && (mask & slot.selector);
            if (slot.calls != (active ? chunks : 0) || slot.expanded != int(cache) ||
                slot.reused != (cache ? chunks - 1 : 0) ||
                slot.ordinary != (active && !cache ? chunks : 0) || bool(slot.blocks) != cache)
                throw std::runtime_error("PP projection coverage");
            if (!active) continue;
            uint64_t bytes = 2 * slot.n * slot.k;
            counts[0] += slot.calls;
            counts[1] += slot.calls * bytes;
            counts[2] += slot.reused;
            counts[3] += slot.reused * bytes;
        }
    }
};
