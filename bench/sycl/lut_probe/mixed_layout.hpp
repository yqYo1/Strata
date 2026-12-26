#pragma once
#include "qwen4_row_layout.hpp"
#include <algorithm>

namespace strata::sycl_backend::qwen4_row {

// Separate reader: a compact projection has no tags and must never reach
// a row-v1 decoder. Only mid_both has a physical export at this point.
struct MixedLayout {
    static constexpr int layers=Layout::layers, experts=Layout::experts;
    static constexpr int hidden=Layout::hidden, ff=Layout::ff;
    static constexpr size_t weights=Layout::weights, sign_count=Layout::sign_count;

    static constexpr bool compact(int l) { return l>=16 && l<32; }
    static constexpr size_t gate_bytes(int l) {
        return Layout::gate_bytes-(compact(l)?Layout::tag_bytes:0);
    }
    static constexpr size_t stride(int l) {
        return Layout::stride(l)-(compact(l)?2*Layout::tag_bytes:0);
    }
    static constexpr size_t offset(int l) {
        size_t result=0;
        for(int i=0;i<l;i++) result+=experts*stride(i);
        return result;
    }
    static constexpr size_t total_bytes=19256049664ULL;

    static void validate(std::istream& header,size_t bytes,std::span<const float> signs) {
        std::string line;
        if(bytes!=total_bytes || signs.size()!=sign_count ||
           !std::getline(header,line) || line!="row-lut-v1 40 256 2048 512")
            throw std::invalid_argument("mixed header");
        for(int l=0;l<layers;l++) {
            auto want=std::to_string(l)+" "+std::to_string(offset(l))+" "+
                std::to_string(stride(l))+(l<5?" 4":" 6")+(compact(l)?" 3":" 0");
            if(!std::getline(header,line) || line!=want)
                throw std::invalid_argument("mixed layer "+std::to_string(l));
        }
        if(std::getline(header,line) || !header.eof() || header.bad() ||
           !std::all_of(signs.begin(),signs.end(),[](float s){return s==1.f || s==-1.f;}))
            throw std::invalid_argument("mixed signs or trailing data");
    }

    static std::span<const uint8_t> expert(std::span<const uint8_t> file,int l,int e) {
        if(file.size()!=total_bytes || l<0 || l>=layers || e<0 || e>=experts)
            throw std::out_of_range("mixed expert");
        return file.subspan(offset(l)+stride(l)*e,stride(l));
    }

    static Projection projection(std::span<const uint8_t> record,int l,int part) {
        if(l<0 || l>=layers || part<0 || part>2 || record.size()!=stride(l) ||
           reinterpret_cast<uintptr_t>(record.data())%64)
            throw std::invalid_argument("mixed record");
        if(!compact(l)) return Layout::projection(record,l,part);
        auto low=record.data()+part*gate_bytes(l);
        auto high=low+weights/2;
        bool down=part==2;
        auto tags=down?high+weights/4:nullptr;
        auto unit=down?tags+Layout::tag_bytes:high;
        return {reinterpret_cast<const uint32_t*>(low),
                down?reinterpret_cast<const uint32_t*>(high):nullptr,tags,
                reinterpret_cast<const uint16_t*>(unit),
                down?ff:hidden,down?hidden:ff,down?6:4};
    }
};
static_assert(MixedLayout::offset(40)==MixedLayout::total_bytes);
static_assert(MixedLayout::stride(16)%256==0);
}
