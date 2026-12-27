#pragma once
#include "strata/core/conversation_snapshot.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <sycl/sycl.hpp>
#include <unistd.h>
#include <vector>

// Serial DF2 prefill only. The caller brackets a single complete
// layer-major invocation. Never infer current session state at row 16384
// by examining all 40 layers after a longer invocation.
namespace row_engine::prefill_mid {
using Checkpoint = strata::core::ConversationCheckpoint;
using Session = strata::core::SessionState;
using Geometry = strata::core::ModelGeometry;
using Sizes = strata::core::ConversationStateSizes;

constexpr int64_t split = 16384;

inline unsigned mode() {
    static const unsigned value = [] {
        const char *v = std::getenv("STRATA_ROW_PP_MID");
        if (!v)
            return 0u;
        if (v[0] < '0' || v[0] > '2' || v[1])
            throw std::logic_error("invalid PP checkpoint trial");
        return unsigned(v[0] - '0');
    }();
    return value;
}

inline bool eligible(bool serial, int64_t begin, int64_t n, int64_t next, int64_t every) {
    return serial && begin == 0 && split < n && n <= 2 * split && next == split && every == split;
}

class Capture;
inline thread_local Capture *active = nullptr;

class Capture {
    std::vector<Checkpoint> parts;
    Sizes size;
    const Session *expected = nullptr;
    int layer = 0;
    unsigned action = 0;
    bool published = false;
    std::optional<sycl::event> pending;
    const sycl::queue *queue = nullptr;

    void copy(sycl::queue &q, uint8_t *dst, const void *src, size_t bytes) {
        if (!src || !bytes || !dst || (queue && queue != &q))
            throw std::logic_error("invalid PP state transfer");
        queue = &q;
        pending.emplace(q.memcpy(dst, src, bytes));
    }

  public:
    Capture(const Capture &) = delete;
    Capture &operator=(const Capture &) = delete;

    Capture(bool enable, int64_t width, int64_t n, int64_t tc, const Session &ss, const Geometry &g) {
        if (active)
            throw std::logic_error("nested PP checkpoint");
        if (!enable || !mode())
            return;
        action = mode();
        if (tc != 2048 || width != (action == 1 ? split : n) || ss.qsa_ord0 || ss.gdn_ord0 ||
            ss.qsa_alloc != 10 || ss.gdn_alloc != 30 || !ss.gdn_state || !ss.ple_hist || !ss.qsa_states ||
            g.n_layers != 40 || g.n_embd != 2048)
            throw std::logic_error("unsupported PP midpoint");
        std::string error;
        if (!strata::core::conversation_session_sizes(g, ss, size, error))
            throw std::logic_error(error);
        if (!size.gdn || size.gdn % 30 || !size.ple || !size.tail || !size.dead || !size.block_pos)
            throw std::logic_error("PP midpoint size");
        parts.resize(1);
        auto &c = parts[0];
        c.gdn.resize(size.gdn);
        c.ple.resize(size.ple);
        c.tails.resize(10 * size.tail);
        c.dead.resize(10 * size.dead);
        c.block_pos.resize(10 * size.block_pos);
        expected = &ss;
        active = this;
    }

    ~Capture() {
        if (!action)
            return;
        active = nullptr;
        // Queue completion is also required on early STOP and exceptions.
        // The last copy covers all earlier writes on the in-order stream.
        if (pending) {
            try {
                pending->wait_and_throw();
            } catch (...) {
                std::fputs("PP state copy failed during unwind\n", stderr);
            }
        }
    }

    // This opt-in diagnostic lets the driver send the real STOP between
    // two layers. No checkpoint or generation state is published here.
    void cancel_probe(int64_t l) const {
        if (action == 2 && l == 16 && std::getenv("STRATA_ROW_PP_MID_INTERRUPT")) {
            if (layer != 16 || published)
                throw std::logic_error("late PP interrupt probe");
            std::fputs("MIDPOINT 16\n", stdout);
            std::fflush(stdout);
        }
    }

    void at_split(sycl::queue &q, const Session &ss, int l, bool is_qsa, int gi, int qi, size_t recurrence,
                  bool ple) {
        if (published || &ss != expected || layer != l || l >= 40 || !q.is_in_order() || qi != l / 4 ||
            gi != l - l / 4 || is_qsa != (l % 4 == 3) || !ple ||
            recurrence * sizeof(float) != size.gdn / 30)
            throw std::logic_error("incorrect PP layer or queue at midpoint");
        auto &state = parts[0];
        if (l == 1)
            copy(q, state.ple.data(), ss.ple_hist, size.ple);
        if (is_qsa) {
            const auto &st = ss.qsa_states[qi];
            copy(q, state.tails.data() + qi * size.tail, st.idx_tail, size.tail);
            copy(q, state.dead.data() + qi * size.dead, st.idx_dead, size.dead);
            copy(q, state.block_pos.data() + qi * size.block_pos, st.idx_block_pos, size.block_pos);
        } else {
            const size_t bytes = size.gdn / 30;
            copy(q, state.gdn.data() + gi * bytes, ss.gdn_state + gi * recurrence, bytes);
        }
        ++layer;
    }

    // On a normal 16K window the live state is available as an oracle.
    // A wider window instead passes the captured bytes to checkpoint_at.
    std::vector<Checkpoint> *consume(bool middle) {
        if (published || layer != 40 || middle != (action == 2) || !pending)
            throw std::logic_error("incomplete PP midpoint");
        pending->wait_and_throw();
        pending.reset();
        published = true;
        return middle ? &parts : nullptr;
    }

    void audit(const std::vector<Checkpoint> &saved) const {
        if (!published)
            throw std::logic_error("missing PP midpoint");
        const Checkpoint *target = nullptr;
        for (const auto &c : saved)
            if (c.ids.size() == split) {
                if (target)
                    throw std::logic_error("duplicate PP midpoint");
                target = &c;
            }
        if (!target)
            throw std::logic_error("PP midpoint not published");
        const auto &a = parts[0];
        const auto &b = *target;
        if (action == 1 && (a.gdn != b.gdn || a.ple != b.ple || a.tails != b.tails || a.dead != b.dead ||
                            a.block_pos != b.block_pos))
            throw std::logic_error("split state does not match normal save");
        if (b.gdn.size() != size.gdn || b.ple.size() != size.ple || b.tails.size() != 10 * size.tail ||
            b.dead.size() != 10 * size.dead || b.block_pos.size() != 10 * size.block_pos)
            throw std::logic_error("invalid PP saved state sizes");
        if (const char *target_fd = std::getenv("STRATA_ROW_PP_MID_FD")) {
            const int fd = std::atoi(target_fd);
            if (fd < 3)
                throw std::logic_error("invalid PP midpoint FD");
            for (const auto *part : {&b.gdn, &b.ple, &b.tails, &b.dead, &b.block_pos}) {
                if (::write(fd, part->data(), part->size()) != ssize_t(part->size()))
                    throw std::runtime_error("short PP state dump");
            }
        }
        std::fprintf(stderr, "ROWMID %u %d %zu %zu %zu %zu %zu\n", action, layer, b.gdn.size(),
                     b.ple.size(), b.tails.size(), b.dead.size(), b.block_pos.size());
    }

    void end(bool ok) const {
        if (action && ok && !published)
            throw std::logic_error("skipped PP midpoint");
    }
};
} // namespace row_engine::prefill_mid
