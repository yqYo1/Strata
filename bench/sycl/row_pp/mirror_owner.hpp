#pragma once

#include "mirror_view.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <numeric>
#include <vector>

namespace row_tg {

// Diagnostic modes are fixed for the lifetime of the worker.
// 0 control, 1 storage only, 2 profile, 3 demand only,
// 4 demand and uploads with no hits, 5 demand with hits.
// 6 and 7 repeat 4 and 5, omitting current main owners before ranking.
class Mirror {
    static constexpr int count = 80, stride = 1939456, keys = MirrorView::keys;
    static constexpr std::size_t extent = count * stride;
    sycl::queue queue;
    std::uint8_t *bank = nullptr;
    int mode = 0;
    bool audit, have_demand = false, begun = false;
    MirrorView view;
    MirrorView::Passes now{}, last{};
    MirrorView::Records active{};
    std::array<int, count> owner{};
    using Clock = std::chrono::steady_clock;

    static int bytes(int key) { return key < 5 * 256 ? 1677312 : stride; }

    void sample(const char *label) {
        if (!audit) return;
        auto device = queue.get_device();
        auto free = device.get_info<sycl::ext::intel::info::device::free_memory>();
        auto max = device.get_info<sycl::info::device::max_mem_alloc_size>();
        std::fprintf(stderr, "MIRRORROOM %s %d %zu %llu %llu\n", label, mode,
                     bank ? extent : 0, (unsigned long long)free, (unsigned long long)max);
    }

    template<class Source>
    void install(Source &src, const std::vector<int> &chosen) {
        const auto start = Clock::now();
        std::array<bool, count> keep{};
        MirrorView::Records next{};
        std::size_t copied = 0;
        int uploads = 0;
        if (!bank || chosen.size() > count || MirrorView::current)
            throw std::logic_error("invalid TG mirror load");
        for (int key : chosen) {
            if (unsigned(key) >= keys) throw std::logic_error("TG mirror key");
            if (!active[key]) continue;
            auto slot = (active[key] - bank) / stride;
            if (slot < 0 || slot >= count || owner[slot] != key || keep[slot])
                throw std::logic_error("TG mirror ownership");
            keep[slot] = true;
        }
        int next_free = 0;
        for (int key : chosen) {
            if (next[key]) throw std::logic_error("duplicate TG mirror key");
            if (active[key]) {
                next[key] = active[key];
                continue;
            }
            while (next_free < count && keep[next_free]) ++next_free;
            if (next_free == count) throw std::logic_error("TG mirror full");
            auto *dst = bank + std::size_t(next_free) * stride;
            const auto *from = src.device_alias(key / 256, key % 256);
            if (!from || from != src.blob(key / 256, key % 256))
                throw std::runtime_error("TG mirror needs the host arena");
            queue.memcpy(dst, from, bytes(key));
            ++uploads;
            copied += bytes(key);
            owner[next_free++] = key;
            next[key] = dst;
        }
        if (uploads) queue.wait_and_throw();
        if (audit) {
            std::vector<std::uint8_t> back(stride);
            for (int key : chosen) {
                queue.memcpy(back.data(), next[key], bytes(key)).wait_and_throw();
                if (std::memcmp(back.data(), src.blob(key / 256, key % 256), bytes(key)))
                    throw std::runtime_error("TG mirror bytes");
            }
            std::fprintf(stderr, "MIRRORIDS %d %zu", mode, chosen.size());
            for (int key : chosen) std::fprintf(stderr, " %d", key);
            std::fprintf(stderr, "\n");
        }
        active = next;
        const auto time = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start);
        std::fprintf(stderr, "MIRRORLOAD %d %zu %d %zu %lld\n",
                     mode, chosen.size(), uploads, copied, (long long)time.count());
    }

public:
    explicit Mirror(sycl::queue &q) : queue(q), audit(std::getenv("STRATA_ROW_CHECK_SLOTS") != nullptr) {
        auto *m = std::getenv("STRATA_ROW_TG_MIRROR");
        if (!m || m[0] < '0' || m[0] > '7' || m[1])
            throw std::logic_error("select TG mirror trial");
        mode = m[0] - '0';
        owner.fill(-1);
    }
    Mirror(const Mirror&) = delete;
    ~Mirror() noexcept {
        if (bank) {
            try {
                queue.wait_and_throw();
                sycl::free(bank, queue);
            } catch (...) {
                std::fprintf(stderr, "FATAL TG mirror release\n");
                std::terminate();
            }
        }
    }

    template<class Source, class Layout, class Profile>
    void open(Source &src, const Layout &layout, const Profile &profile) {
        auto gpu = queue.get_device();
        if (!queue.is_in_order() || !gpu.is_gpu() || profile.size() != keys ||
            !gpu.has(sycl::aspect::ext_intel_free_memory) ||
            extent > gpu.get_info<sycl::info::device::max_mem_alloc_size>())
            throw std::logic_error("unsupported TG mirror");
        for (int l = 0; l < 40; ++l)
            if (layout.blob_bytes(l) != std::size_t(bytes(l * 256)))
                throw std::logic_error("unexpected TG mirror stride");
        sample("before");
        if (mode) {
            bank = static_cast<std::uint8_t *>(sycl::aligned_alloc_device(256, extent, queue));
            if (!bank || std::uintptr_t(bank) % 256) throw std::bad_alloc();
            queue.memset(bank, 0, extent).wait_and_throw();
        }
        if (mode == 2) {
            std::vector<int> chosen;
            for (int j = 0; j < count; ++j) {
                auto [layer, expert] = profile[2018 + j];
                if (unsigned(layer) >= 40 || unsigned(expert) >= 256)
                    throw std::logic_error("TG mirror profile");
                chosen.push_back(layer * 256 + expert);
            }
            install(src, chosen);
        }
        sample("open");
    }

    template<class Source>
    MirrorView *begin(Source &src, const int32_t *main_slots) {
        if (!main_slots || begun || MirrorView::current) throw std::logic_error("overlapping TG mirror");
        begun = true;
        view = {};
        view.audit = audit;
        if (mode >= 3) {
            now.fill(0);
            view.passes = &now;
            if (mode >= 4 && have_demand) {
                std::vector<int> chosen;
                chosen.reserve(keys);
                for (int key = 0; key < keys; ++key) {
                    if (last[key] && (mode < 6 || main_slots[key] < 0))
                        chosen.push_back(key);
                }
                auto score = [&](int key) { return std::uint64_t(last[key]) * bytes(key); };
                auto limit = std::min<std::size_t>(count, chosen.size());
                std::partial_sort(chosen.begin(), chosen.begin() + limit, chosen.end(),
                    [&](int a, int b) { return score(a) != score(b) ? score(a) > score(b) : a < b; });
                chosen.resize(limit);
                install(src, chosen);
            }
        }
        if (mode == 2 || ((mode == 5 || mode == 7) && have_demand)) view.records = &active;
        return mode >= 2 || audit ? &view : nullptr;
    }

    void end(bool success) {
        if (!begun || MirrorView::current) throw std::logic_error("live TG mirror");
        begun = false;
        if (success && view.windows && view.passes) {
            last = now;
            have_demand = true;
        }
        if (audit) {
            std::uint64_t n = view.passes ? std::accumulate(now.begin(), now.end(), std::uint64_t{}) : 0;
            std::fprintf(stderr, "MIRRORHITS %d %d %llu %llu %llu %llu %llu %llu %llu\n",
                         mode, int(success), (unsigned long long)view.windows, (unsigned long long)view.layers,
                         (unsigned long long)view.groups, (unsigned long long)view.entries,
                         (unsigned long long)view.avoided, (unsigned long long)view.bytes, (unsigned long long)n);
            sample("end");
        }
    }
};
} // namespace row_tg
