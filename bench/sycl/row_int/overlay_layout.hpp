#pragma once
#include "../../../include/strata/sycl/qwen4_row_layout.hpp"
#include <cstdlib>
#include <fstream>

namespace row_engine {
// One overlay per private engine process. Select it before publishing any
// slots or capturing a graph. Both readers validate their own file handles.
struct OverlayLayout {
    using Base = strata::sycl_backend::qwen4_row::Layout;
    using Mixed = strata::sycl_backend::qwen4_row::MixedLayout;
    const bool mixed;
    bool compact(int l) const { return mixed && Mixed::compact(l); }
    size_t stride(int l) const { return mixed ? Mixed::stride(l) : Base::stride(l); }
    size_t offset(int l) const { return mixed ? Mixed::offset(l) : Base::offset(l); }
    size_t bytes() const { return mixed ? Mixed::total_bytes : Base::total_bytes; }
    void validate(std::istream& header,size_t extent,std::span<const float> signs) const {
        if(mixed) Mixed::validate(header,extent,signs);
        else Base::validate(header,extent,signs);
    }
    auto projection(std::span<const uint8_t> record,int l,int part) const {
        return mixed ? Mixed::projection(record,l,part) : Base::projection(record,l,part);
    }
};

inline const OverlayLayout& overlay_layout() {
    static const OverlayLayout format=[] {
        auto root=std::getenv("STRATA_ROW_OVERLAY");
        if(!root || !*root) throw std::runtime_error("missing row overlay");
        std::ifstream header(std::string(root)+"/native_experts.txt");
        std::string marker;
        if(!std::getline(header,marker)) throw std::runtime_error("missing row header");
        if(marker=="row-v1 40 256 2048 512") return OverlayLayout{false};
        if(marker=="row-lut-v1 40 256 2048 512") return OverlayLayout{true};
        throw std::runtime_error("unknown row format");
    }();
    return format;
}
}
