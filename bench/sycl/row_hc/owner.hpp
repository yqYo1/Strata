#pragma once
#include "storage.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <cstring>
#include <set>
#include <vector>

namespace row_hc {
struct Owner {
    sycl::queue& q;
    Storage bank;
    explicit Owner(sycl::queue& queue) : q(queue) {}
    Owner(const Owner&) = delete;
    Owner& operator=(const Owner&) = delete;
    ~Owner() {
        if (live == &bank) live = nullptr;
        if (bank.pp) sycl::free(bank.pp, q);
        if (bank.tg) sycl::free(bank.tg, q);
        if (bank.source) sycl::free(bank.source, q);
    }

    static std::string name(int l, int m) {
        return "blk." + std::to_string(l) + (m < 2 ? ".hc_attn_" : ".hc_ffn_")
            + (m % 2 ? "up.weight" : "down.weight");
    }
    static void skip(std::set<std::string>& names) {
        for (int l = 0; l < 40; ++l)
            for (int m = 0; m < 4; ++m)
                if (!names.insert(name(l,m)).second) throw std::logic_error("duplicate HC skip");
    }

    void load(const std::string& path, const strata::core::WeightTable& table) {
        using namespace prefill;
        constexpr std::size_t count = Storage::tiles * 160;
        constexpr std::size_t bytes = count * sizeof(Tile);
        constexpr std::size_t workspace = 4 * elements * sizeof(std::uint16_t);
        static_assert(bytes == (340u << 20) && workspace == (16u << 20));
        if (live || q.get_device().get_info<sycl::info::device::max_mem_alloc_size>() < bytes)
            throw std::runtime_error("HC allocation limit");
        bank.source = sycl::aligned_alloc_device<Tile>(64, count, q);
        bank.pp = sycl::aligned_alloc_device<std::uint16_t>(64, 4 * elements, q);
        bank.tg = sycl::aligned_alloc_device<std::uint16_t>(64, 4 * elements, q);
        if (!bank.source || !bank.pp || !bank.tg) throw std::bad_alloc();
        strata::GgufFile gguf(path);
        std::vector<Tile> staging(Storage::tiles);
        for (int i = 0; i < 160; ++i) {
            const auto key = name(i / 4, i % 4);
            const auto* t = gguf.find(key);
            const auto* w = table.find(key);
            const unsigned cols = i % 2 ? 256 : 8192;
            if (!w || w->data || w->resident || w->ne0 != cols || w->ne1 != elements / cols ||
                w->kind != strata::core::WeightKind::Bf16InF32 || w->bytes != elements * 2 ||
                !t || t->type != 8 || t->shape.size() != 2 || t->shape[0] != cols ||
                t->shape[1] != elements / cols || gguf.data_start() > gguf.file_size() ||
                t->offset > gguf.file_size() - gguf.data_start() ||
                bytes / 160 > gguf.file_size() - gguf.data_start() - t->offset)
                throw std::runtime_error("invalid Q8 HC tensor " + key);
            const auto* data = gguf.tensor_data(*t);
            const int stride = cols / 32;
            for (int k = 0; k < elements / 32; ++k) {
                const auto* p = data + 34*k;
                const int row = k / stride;
                auto& tile = staging[(row / 16)*stride + k % stride];
                if ((p[1] & 0x7c) == 0x7c) throw std::runtime_error("nonfinite HC scale");
                std::memcpy(&tile.scale[row % 16], p, 2);
                for (int j = 0; j < 8; ++j)
                    std::memcpy(tile.values[j][row % 16], p + 2 + 4*j, 4);
            }
            q.memcpy(bank.source + i*Storage::tiles, staging.data(), bytes/160).wait_and_throw();
        }
        live = &bank;
        std::fprintf(stderr, "ROWHCLOAD 160 %zu %zu %zu\n", bytes, workspace, workspace);
    }
};
}
