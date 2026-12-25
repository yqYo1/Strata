#pragma once
#include "prefill.hpp"
#include "strata/core/weights.hpp"
#include <stdexcept>
#include <cstdlib>
#include <cstdio>

namespace row_hc {
// Private, serial row-v1 trial. The main session owns the source and
// two destinations. Graph capture must never bind a PP loan address.
struct Storage {
    static constexpr int tiles = prefill::elements / 512;
    prefill::Tile* source = nullptr;
    std::uint16_t* pp = nullptr;
    std::uint16_t* tg = nullptr;

    prefill::Layer layer(int l) const {
        if (l < 0 || l >= 40) throw std::logic_error("HC layer");
        prefill::Layer view{};
        for (int m = 0; m < 4; ++m) view.matrix[m] = source + (4*l + m)*tiles;
        return view;
    }
};

inline const Storage* live = nullptr;

// Keep the original table entries nonresident. The copied views live
// through submission only. Commands capture their USM values by value.
struct Views {
    using Ref = strata::core::WeightRef;
    Ref down{}, up{};
    void bind(const Ref*& wd, const Ref*& wu, const std::uint16_t* data, int half) {
        if (!wd || !wu || !data || half < 0 || half > 1 ||
            wd->data || wu->data || wd->resident || wu->resident ||
            wd->ne0 != 8192 || wd->ne1 != 256 || wu->ne0 != 256 || wu->ne1 != 8192)
            throw std::logic_error("HC canonical weights not skipped");
        down = *wd;
        up = *wu;
        down.data = data + 2*half*prefill::elements;
        up.data = data + (2*half+1)*prefill::elements;
        down.resident = up.resident = true;
        wd = &down;
        wu = &up;
    }
};

namespace prefill {
struct LayerExpansion {};
inline void prepare_layer(sycl::queue& q, int layer) {
    if (!q.is_in_order()) throw std::logic_error("HC PP queue");
    const auto* mode = std::getenv("STRATA_ROW_HC_PP_STORE");
    if (layer==0 && mode) std::fprintf(stderr,"ROWHCPPSTORE %s\n",mode);
    if (mode && *mode=='1') {
        if (reinterpret_cast<std::uintptr_t>(live->pp)%64) throw std::logic_error("HC PP alignment");
        expand<LayerExpansion,false,false,true>(q, live->layer(layer), live->pp);
    } else expand<LayerExpansion>(q, live->layer(layer), live->pp);
}
}

namespace decode {
struct VerifyExpansion {};
// Reference for storage-only experiments. Keep the full restoration
// separate from the direct packed reads used in the TG load trial.
inline void prepare_layer(sycl::queue& q, int layer, bool packed_up, bool packed_down) {
    if (!q.is_in_order()) throw std::logic_error("HC TG queue");
    if (packed_up && packed_down) return;
    if (packed_down) prefill::expand<VerifyExpansion,false,true>(q, live->layer(layer), live->tg);
    else if (packed_up) prefill::expand<VerifyExpansion,true>(q, live->layer(layer), live->tg);
    else prefill::expand<VerifyExpansion>(q, live->layer(layer), live->tg);
}
}
}
