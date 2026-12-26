#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <span>
#include <stdexcept>
#include <string>

// Unbound row-v1 overlay for the contiguous expert source. All offsets are
// in bytes except for sign vectors. This format has no GGML type numbers.
namespace strata::sycl_backend::qwen4_row {

struct Projection {
    const std::uint32_t* low;
    const std::uint32_t* high;
    const std::uint8_t* tags;
    const std::uint16_t* unit;
    int k, n, bits;
};

struct Layout {
    static constexpr int layers = 40, experts = 256, hidden = 2048, ff = 512;
    static constexpr std::size_t weights = hidden * ff;
    static constexpr std::size_t tag_bytes = weights / 32;
    static constexpr std::size_t gate_bytes = weights / 2 + tag_bytes + 2 * ff;
    static constexpr std::size_t sign_count = layers * (hidden + ff);
    static constexpr std::size_t total_bytes = 19524485120ULL;

    static constexpr std::size_t stride(int layer) {
        return gate_bytes * 2 + weights / 2 + (layer >= 5 ? weights / 4 : 0)
               + tag_bytes + 2 * hidden;
    }

    static constexpr std::size_t offset(int layer) {
        return experts * (stride(0) * (layer < 5 ? layer : 5)
                          + stride(5) * (layer > 5 ? layer - 5 : 0));
    }

    static void validate(std::istream& header, std::size_t bytes, std::span<const float> signs) {
        std::string line;
        if (bytes != total_bytes || signs.size() != sign_count ||
            !std::getline(header, line) || line != "row-v1 40 256 2048 512")
            throw std::invalid_argument("Unbound row-v1 header or payload extent");
        for (int i = 0; i < layers; ++i) {
            auto expected = std::to_string(i) + " " + std::to_string(offset(i)) + " "
                          + std::to_string(stride(i)) + (i < 5 ? " 4" : " 6");
            if (!std::getline(header, line) || line != expected)
                throw std::invalid_argument("Unbound row-v1 layer " + std::to_string(i));
        }
        if (std::getline(header, line) || !header.eof() || header.bad())
            throw std::invalid_argument("Unbound row-v1 layout end");
        for (float v : signs)
            if (v != 1.f && v != -1.f) throw std::invalid_argument("Unbound row-v1 sign");
    }

    static std::span<const std::uint8_t> expert(std::span<const std::uint8_t> file, int layer, int id) {
        if (file.size() != total_bytes || layer < 0 || layer >= layers || id < 0 || id >= experts)
            throw std::out_of_range("Unbound row-v1 expert");
        return file.subspan(offset(layer) + id * stride(layer), stride(layer));
    }

    // Also valid for a single expert copied to an aligned host or device slot.
    static Projection projection(std::span<const std::uint8_t> record, int layer, int part) {
        if (layer < 0 || layer >= layers || record.size() != stride(layer) ||
            part < 0 || part > 2 || reinterpret_cast<std::uintptr_t>(record.data()) % 64)
            throw std::invalid_argument("Unbound row-v1 record");
        const bool down = part == 2, six = down && layer >= 5;
        const auto* low = record.data() + gate_bytes * part;
        const auto* high = low + weights / 2;
        const auto* tags = high + (six ? weights / 4 : 0);
        return {reinterpret_cast<const std::uint32_t*>(low),
                six ? reinterpret_cast<const std::uint32_t*>(high) : nullptr, tags,
                reinterpret_cast<const std::uint16_t*>(tags + tag_bytes),
                down ? ff : hidden, down ? hidden : ff, six ? 6 : 4};
    }
};

static_assert(Layout::offset(Layout::layers) == Layout::total_bytes);
static_assert(Layout::stride(0) % 256 == 0 && Layout::stride(5) % 256 == 0);

// Separate reader: a compact projection has no tags and must never reach
// a row-v1 decoder. Only mid_both has a physical export at this point.
struct MixedLayout {
    static constexpr int layers=Layout::layers, experts=Layout::experts;
    static constexpr int hidden=Layout::hidden, ff=Layout::ff;
    static constexpr size_t weights=Layout::weights, sign_count=Layout::sign_count;
    static constexpr size_t compact_gate_bytes=Layout::gate_bytes-Layout::tag_bytes;

    static constexpr bool compact(int l) { return l>=16 && l<32; }
    static constexpr size_t gate_bytes(int l) {
        return compact(l)?compact_gate_bytes:Layout::gate_bytes;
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

}  // namespace strata::sycl_backend::qwen4_row
