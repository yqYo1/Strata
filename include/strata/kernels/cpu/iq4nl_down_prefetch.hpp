#pragma once

#include <cstddef>

namespace strata::kernels::cpu {

inline constexpr std::size_t iq4nl_down_cache_line = 64;

// The strips are visited in ascending byte order. Emit the same first hint
// for each cache line in either comparison arm, with both hints confined to
// the caller's strip. The callback forms the pointer only after this check.
template <bool Deduplicate, class Emit>
inline void iq4nl_down_prefetch_offsets(std::size_t block, std::size_t end, std::size_t lead,
                                      std::size_t alignment, std::size_t& next_line, Emit emit) {
    if (lead == 0 || block >= end || lead >= end - block) return;
    const std::size_t first = block + lead;
    const auto hint = [&](std::size_t offset) {
        if constexpr (Deduplicate) {
            const std::size_t line = (alignment + offset) / iq4nl_down_cache_line;
            if (line < next_line) return;
            next_line = line + 1;
        }
        emit(offset);
    };
    hint(first);
    if (end - first > iq4nl_down_cache_line) hint(first + iq4nl_down_cache_line);
}

} // namespace strata::kernels::cpu
