// Check lifetime and error propagation without a device or a driver fault.
#include "strata/prefill/qwen4_prefill_queues.hpp"

#include <array>
#include <stdexcept>
#include <string_view>

namespace {
struct Queue {
    std::atomic<bool>* delivered = nullptr;
    int attempts = 0;
    int retries = 0;
    bool first_failure = false;
    bool retry_failure = false;

    void wait_and_throw() {
        ++attempts;
        if (first_failure) throw std::runtime_error("injected completion error");
        if (delivered) delivered->store(true);
    }
    void wait() {
        ++retries;
        if (retry_failure) throw std::runtime_error("injected ownership error");
    }
};

using Queues = strata::prefill::qwen4::PrefillQueues<Queue>;
void require(bool ok) {
    if (!ok) throw std::runtime_error("unexpected prefill handoff");
}
}  // namespace

int main(int argc, char** argv) {
    std::atomic<bool> failed{false};
    if (argc == 2 && std::string_view(argv[1]) == "undrainable") {
        Queue q;
        q.first_failure = q.retry_failure = true;
        Queues owner(&q, nullptr, nullptr, failed);
        return 1;  // the destructor must terminate with 87
    }
    require(argc == 1);
    for (int mode = 0; mode != 3; ++mode) {
        Queue compute, copy, kv;
        try {
            Queues owner(&compute, &copy, &kv, failed);
            if (mode == 0) require(owner.finish() && owner.finish());
            if (mode == 2) throw 17;
        } catch (int n) {
            require(n == 17);
        }
        require(!failed && compute.attempts == 1 && copy.attempts == 1 && kv.attempts == 1);
    }
    for (int place = 0; place != 3; ++place) {
        std::array<Queue, 3> q{};
        Queues owner(&q[0], &q[1], &q[2], failed);
        require(owner.compute_ready());
        require(q[0].attempts == 1 && !q[1].attempts && !q[2].attempts);
        require(owner.sweep_ready());
        q[place].delivered = &failed;
        if (place == 0) require(!owner.compute_ready());
        require(!owner.sweep_ready());
        require(!owner.finish());
        require(q[0].attempts == 4 + (place == 0) && q[1].attempts == 3 && q[2].attempts == 3);
        failed.store(false);
    }
    Queue same;
    {
        Queues owner(&same, &same, &same, failed);
    }
    require(!failed && same.attempts == 1 && !same.retries);
    for (int place = 0; place != 3; ++place) {
        for (bool injected : {false, true}) {
            std::array<Queue, 3> q{};
            failed.store(false);
            if (injected) q[place].first_failure = true;
            else q[place].delivered = &failed;
            {
                Queues owner(&q[0], &q[1], &q[2], failed);
                require(!owner.finish());
            }
            require(failed.load());
            for (int i = 0; i < 3; ++i)
                require(q[i].attempts == 1 && q[i].retries == (injected && i == place));
            Queue next;
            Queues subsequent(&next, nullptr, nullptr, failed);
            require(!subsequent.finish() && next.attempts == 1);
        }
    }
}
