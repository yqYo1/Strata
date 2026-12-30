#pragma once

#include "mirror_view.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <sycl/sycl.hpp>

namespace row_tg {

// Serial decode only. Main keeps the same table and promotes the same
// keys. Save victims on the same in-order queue as their replacements.
// The request thread joins the exchange worker and waits for the usual
// publication event before a verifier can access these pointers.
class VictimLease {
    using Byte = std::uint8_t;
    using Clock = std::chrono::steady_clock;
    static constexpr int banks = 10, capacity = 600, per = capacity / banks;
    static constexpr int pitch = 1939456, start = 32768;
    static constexpr int steps = 64;
    static_assert(start * 512 + per * pitch + 255 < 128 * 1024 * 1024);

    struct Copy {
        int key, slot, size;
        const Byte *gold;
    };
    sycl::queue &q;
    const bool audit;
    const int mode;
    std::array<Byte *, banks> bases{};
    std::array<int, capacity> fifo{}, owner{};
    std::array<int, MirrorView::keys> where{};
    MirrorView::Records addresses{};
    MirrorView stats{};
    std::vector<Copy> copies;
    std::vector<Byte> back;
    int n = 0, windows = 0, issued = 0, checked = 0, batches = 0;
    bool enabled = false, pending = false, done = true;
    long long bytes = 0, clear_us = 0;

    static int selected() {
        const char *p = std::getenv("STRATA_ROW_TG_VICTIMS");
        if (!p || !p[0] || p[1] || p[0] < '0' || p[0] > '2')
            throw std::logic_error("TG victim mode");
        return p[0] - '0';
    }

    Byte *address(int i) const {
        return bases[i / per] + (i % per) * pitch;
    }

    void erase(int key) {
        int i = where[key];
        auto at = std::find(fifo.begin(), fifo.begin() + n, i);
        if (i < 0 || at == fifo.begin() + n || owner[i] != key || !addresses[key])
            throw std::logic_error("TG victim order");
        std::move(at + 1, fifo.begin() + n, at);
        --n;
        addresses[key] = nullptr;
        where[key] = -1;
    }

    void publish(const int *resident) {
        if (!pending) return;
        // Normal path has already waited for adapt_ev. On final release
        // there need not be a subsequent main-table publication.
        if (audit) {
            for (const auto &c : copies) {
                const auto *p = address(c.slot);
                if (addresses[c.key] != p || owner[c.slot] != c.key)
                    throw std::logic_error("TG victim batch reuse");
                q.memcpy(back.data(), p, c.size).wait_and_throw();
                if (std::memcmp(c.gold, back.data(), c.size))
                    throw std::runtime_error("TG victim bytes");
                ++checked;
            }
            copies.clear();
            for (int k = 0; k < n; ++k) {
                int i = fifo[k], id = owner[i];
                if (where[id] != i || addresses[id] != address(i) || resident[id] >= 0)
                    throw std::logic_error("TG duplicate victim");
            }
        }
        pending = false;
    }

public:
    VictimLease(sycl::queue &queue, bool check) : q(queue), audit(check), mode(selected()) {
        if (!q.is_in_order() || (mode == 2 && !audit))
            throw std::logic_error("TG victim queue or boundary test");
        if (audit && mode) {
            back.resize(pitch);
            copies.reserve(96);
        }
    }
    VictimLease(const VictimLease &) = delete;
    // Normal returns clear before handoff. A fatal request failure
    // terminates the worker. Drain any remaining source/destination use
    // before those arrays can be destroyed on an exceptional return.
    ~VictimLease() {
        if (!done && mode) q.wait();
    }

    template<class Session> void begin(Session &ss, bool generate) {
        if (!done || pending || n || MirrorView::current)
            throw std::logic_error("TG victim lifetime");
        done = false;
        enabled = mode && generate;
        windows = issued = checked = batches = 0;
        bytes = clear_us = 0;
        stats = {};
        if (!enabled) return;
        if (ss.max_cells != 1048576 || ss.qsa_alloc != banks || ss.qsa_ord0 != 0)
            throw std::logic_error("TG victim geometry");
        for (int i = 0; i < banks; ++i) {
            const auto &st = ss.qsa_states[i];
            if (!st.idx_pooled || st.idx_pooled_rows != 262146 || st.kv_mode != 1)
                throw std::logic_error("TG victim index");
            static_assert(sizeof(*st.idx_pooled) == 4);
            auto *p = reinterpret_cast<Byte *>(st.idx_pooled + start * 128);
            bases[i] = p + ((-reinterpret_cast<std::uintptr_t>(p)) & 255);
        }
        where.fill(-1);
        stats.records = &addresses;
        stats.audit = audit;
    }

    bool covers(std::int64_t pos, int width) const {
        const int limit = mode == 2 ? 33024 : 130048;
        return pos >= 0 && width > 0 && width <= 8 && pos <= limit - width;
    }
    bool active() const { return enabled; }
    bool populated() const { return n != 0; }
    MirrorView *window(const int *resident) {
        if (pending) publish(resident);
        ++windows;
        return n ? &stats : nullptr;
    }

    // Only called in the exchange worker after the verifier has returned.
    template<class Swaps, class Cache, class Source, class Layout>
    void save(const Swaps &swaps, Cache &cache, Source &source, const Layout &layout,
              const int *resident, bool grouped) {
        if (!enabled || windows < steps || swaps.empty()) return;
        if (pending || !grouped || swaps.size() > 96)
            throw std::logic_error("TG victim publication");
        ++batches;
        pending = true;
        for (const auto &s : swaps) {
            int up = int(s.layer) * 256 + s.in;
            int id = int(s.victim_layer) * 256 + s.out;
            if (unsigned(up) >= MirrorView::keys || unsigned(id) >= MirrorView::keys ||
                resident[up] >= 0 || resident[id] < 0 || addresses[id])
                throw std::logic_error("TG victim keys");
            int slot = resident[id];
            int size = id < 5 * 256 ? 1677312 : pitch;
            if (slot >= cache.slots() || cache.slot_room(slot) != std::uint64_t(size) ||
                layout.blob_bytes(s.layer) != size || layout.blob_bytes(s.victim_layer) != size ||
                !cache.device_slot(slot))
                throw std::logic_error("TG victim geometry mismatch");
            // A promotion vacates its old lease before adding this victim.
            // Fixed slot IDs permit arbitrary removal from the FIFO.
            int i = where[up];
            if (i >= 0) erase(up);
            else if (n == capacity) {
                i = fifo[0];
                erase(owner[i]);
            } else i = n;
            Byte *dst = address(i);
            q.memcpy(dst, cache.device_slot(slot), size);
            fifo[n++] = i;
            owner[i] = id;
            where[id] = i;
            addresses[id] = dst;
            bytes += size;
            ++issued;
            if (audit) {
                const auto *gold = source.blob(s.victim_layer, s.out);
                if (!gold) throw std::logic_error("TG victim reference");
                copies.push_back({id, i, size, gold});
            }
        }
    }

    // Before the next window can touch this part of the index, and
    // before any PP, checkpoint, hash or subsequent request. The caller
    // drains the verifier first. Leave the main pending list intact.
    void release(const int *resident) {
        enabled = false;
        if (!n) return;
        auto begin = Clock::now();
        if (pending) {
            q.wait_and_throw();
            publish(resident);
        }
        for (int i = 0; i < n; i += per)
            q.memset(address(i), 0, std::min(per, n - i) * pitch);
        q.wait_and_throw();
        addresses.fill(nullptr);
        n = 0;
        clear_us += std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - begin).count();
    }
    void finish(const int *resident) {
        release(resident);
        if (pending || done || !copies.empty() || (audit && checked != issued) ||
            MirrorView::current || stats.layers != 40 * stats.windows)
            throw std::logic_error("TG victim completion");
        done = true;
        std::fprintf(stderr, "ROWVICTIMS %d %d %d %d %d %lld %llu %llu %llu %llu %llu %lld\n",
                     mode, windows, batches, issued, checked, bytes,
                     (unsigned long long)stats.windows, (unsigned long long)stats.groups,
                     (unsigned long long)stats.entries, (unsigned long long)stats.avoided,
                     (unsigned long long)stats.bytes, clear_us);
    }
};
} // namespace row_tg
