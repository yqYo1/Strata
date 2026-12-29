#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>

// Private to the two host translation units of the serial Unbound trial.
// Neither the main cache nor the indices used by PP can reference this pool.
namespace row_tg {
struct MirrorView {
    static constexpr int keys = 40 * 256;
    using Passes = std::array<std::uint32_t, keys>;
    using Records = std::array<const std::uint8_t *, keys>;
    static inline thread_local MirrorView *current = nullptr;
    const Records *records = nullptr;
    Passes *passes = nullptr;
    std::uint64_t windows = 0, layers = 0, groups = 0, entries = 0;
    std::uint64_t avoided = 0, bytes = 0;
    int width = 0;
    bool audit = false;

    const std::uint8_t *find(int key) const {
        return records ? (*records)[key] : nullptr;
    }
    void observe(int key, int uses, bool hit) {
        // Count against the unchanged main cache even if the mirror won.
        // row_pool=4 runs two rows in a pass and one more for an odd tail.
        unsigned work = (uses + 1) / 2;
        if (passes) (*passes)[key] += work;
        if (hit && audit) {
            ++groups;
            entries += uses;
            avoided += work;
            bytes += work * std::uint64_t(key < 5 * 256 ? 1677312 : 1939456);
        }
    }
};

class MirrorWindow {
    MirrorView *v;

public:
    MirrorWindow(MirrorView *p, int n) : v(p) {
        if (MirrorView::current || n < 1 || n > 8)
            throw std::logic_error("invalid TG mirror window");
        if (v) {
            v->width = n;
            MirrorView::current = v;
        }
    }
    MirrorWindow(const MirrorWindow&) = delete;
    ~MirrorWindow() { if (v) MirrorView::current = nullptr; }
    void complete() {
        if (!v) return;
        ++v->windows;
        if (v->layers != 40 * v->windows)
            throw std::logic_error("incomplete TG mirror window");
    }
};
} // namespace row_tg
