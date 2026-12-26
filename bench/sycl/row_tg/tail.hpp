#pragma once

#include <array>
#include <algorithm>
#include <cstring>
#include <vector>
#include <cstdint>
#include <stdexcept>

namespace row_tg {
// Only the serial verifier callback reads this table. Device plans contain
// absolute pointers, never slot numbers in the adaptive cache.
struct Tail {
    static constexpr int layers = 10, count = 600, per_layer = count / layers;
    static constexpr int entry_count = 40 * 256;
    static constexpr int cutoff = 130048; // reserve 1024 tokens before row 32768
    static constexpr int start_row = 32768;
    static constexpr int stride = 1939456;
    static_assert(start_row*128*4 + per_layer*stride + 255 < 128*1024*1024);

    std::array<const std::uint8_t*,entry_count> records{};
    std::array<std::uint8_t*,layers> base{};
    long long hits = 0, bytes = 0;
    int windows = 0, active = 0;
    bool filled = false;
    struct Copy { const std::uint8_t* from; std::uint8_t* to; int size, id; };
    std::array<Copy,count> copies{};
    int submitted = 0, visible = 0;

    static inline thread_local Tail* live = nullptr;
    Tail() = default;
    Tail(const Tail&) = delete;
    ~Tail() { if (live == this) live = nullptr; }

    static constexpr bool covers(std::int64_t pos, int width, int end) {
        return pos >= 0 && width > 0 && width <= 8 && end > 0 &&
               end <= cutoff && pos <= end - width;
    }

    template<class Session, class Source, class Profile, class Layout>
    void prepare(Session& ss, Source& src, const Profile& profile, const Layout& layout,
                 const int* resident, const bool* initial) {
        if (live || filled || !resident || ss.max_cells != 1048576 ||
            ss.qsa_alloc != layers || ss.qsa_ord0 != 0 || profile.size() != entry_count)
            throw std::logic_error("decode tail geometry");
        for (int i=0; i<layers; ++i) {
            const auto& state = ss.qsa_states[i];
            if (!state.idx_pooled || state.idx_pooled_rows != 262146 || state.kv_mode != 1)
                throw std::logic_error("decode tail index");
            auto p = reinterpret_cast<std::uint8_t*>(state.idx_pooled + start_row*128);
            base[i] = p + ((256 - (reinterpret_cast<std::uintptr_t>(p) & 255)) & 255);
        }
        std::array<bool,entry_count> seen{};
        int n = 0;
        for (auto [l,e] : profile) {
            if (unsigned(l)>=40 || unsigned(e)>=256) throw std::logic_error("decode tail ID");
            const int id = l*256 + e;
            if (resident[id]>=0 || (initial && initial[id])) continue;
            const int size = l<5 ? 1677312 : stride;
            const auto* from = src.device_alias(l,e);
            if (!from || src.blob(l,e)!=from) return; // no upload before the entire source is available
            if (seen[id] || layout.blob_bytes(l) != size)
                throw std::logic_error("decode tail layout");
            auto* to = base[n/per_layer] + (n%per_layer)*stride;
            seen[id] = true;
            copies[n++] = {from,to,size,id};
            if (n==count) break;
        }
        if (n!=count) throw std::logic_error("decode tail profile");
        filled = true;
    }

    template<class Queue, class List>
    void issue(Queue& q, List* list, int batch) {
        const int end = std::min(submitted + batch, count);
        for (; submitted < end; ++submitted) {
            const auto& c = copies[submitted];
            if (list) list->append(c.to,c.from,c.size);
            else q.memcpy(c.to,c.from,c.size);
            bytes += c.size;
        }
    }

    template<class Queue, class List>
    void publish(Queue& q, List* list, bool audit) {
        if (visible == submitted) return;
        if (list) list->wait();
        else q.wait_and_throw();
        if (audit) {
            std::vector<std::uint8_t> back(stride);
            for (int i = visible; i < submitted; ++i) {
                const auto& c = copies[i];
                q.memcpy(back.data(),c.to,c.size).wait_and_throw();
                if (std::memcmp(back.data(),c.from,c.size))
                    throw std::runtime_error("decode tail copy");
            }
        }
        for (; visible < submitted; ++visible) {
            const auto& c = copies[visible];
            records[c.id] = c.to;
        }
    }

    template<class Queue> void clear(Queue& q) {
        if (!filled || live || visible != submitted) throw std::logic_error("decode tail release");
        for (int i=0; i<submitted; i+=per_layer)
            q.memset(base[i/per_layer],0,std::min(per_layer,submitted-i)*stride);
        q.wait_and_throw();
        records.fill(nullptr);
        filled = false;
    }
};
static_assert(Tail::covers(Tail::cutoff-8,8,Tail::cutoff));
static_assert(!Tail::covers(Tail::cutoff-7,8,Tail::cutoff));
static_assert(!Tail::covers(Tail::cutoff,1,Tail::cutoff));
static_assert(!Tail::covers(0,1,Tail::cutoff+1));
} // namespace row_tg
