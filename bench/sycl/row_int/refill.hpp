#pragma once
#include "strata/sycl/native_copy_list.hpp"
#include <chrono>

namespace row_trial {
// Only the serial handoff owns this scope. All other callers of the
// cache API retain synchronous copies, including decode exchanges.
namespace copy = strata::sycl_backend::native_copy;

struct Handoff {
    using Clock = std::chrono::steady_clock;
    copy::NativeCopyList* list;
    unsigned copies=0;
    size_t bytes=0;
    long long drain_ns=0;

    void drain(sycl::queue& queue) {
        const auto start=Clock::now();
        if (list) list->wait();
        else queue.wait_and_throw();
        drain_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    }
};
inline thread_local Handoff* handoff=nullptr;
}
