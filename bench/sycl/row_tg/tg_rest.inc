// One active serial caller. No modification to ExpertPool, phase
// publication, work descriptors or the ordinary 20 ms idle threshold.
namespace strata::kernels::cpu::tg_gap {
namespace {
struct Gate {
    alignas(64) std::atomic<const ExpertPool*> active{nullptr};
    alignas(64) std::mutex lock;
    std::condition_variable event;
    unsigned long long generation=0;
    unsigned mask=0;
};
Gate state;
}

void begin(ExpertPool& pool) {
    std::lock_guard<std::mutex> g(state.lock);
    if(state.active.load(std::memory_order_relaxed))
        throw std::logic_error("nested TG worker gap");
    ++state.generation;
    state.mask=0;
    state.active.store(&pool,std::memory_order_release);
}

unsigned finish(ExpertPool& pool) noexcept {
    unsigned mask;
    {
        std::lock_guard<std::mutex> g(state.lock);
        if(state.active.load(std::memory_order_relaxed)!=&pool) return interrupted;
        state.active.store(nullptr,std::memory_order_release);
        mask=state.mask;
    }
    if(mask) state.event.notify_all();
    return mask;
}

// The gate is visible only inside a parked worker's existing timed
// spin check. A late wake must never attach to the next interval.
static bool rest(const ExpertPool* pool,int id) {
    if(state.active.load(std::memory_order_acquire)!=pool) return false;
    std::unique_lock<std::mutex> g(state.lock);
    if(state.active.load(std::memory_order_relaxed)!=pool) return false;
    const auto ticket=state.generation;
    state.mask|=id>=0 && id<5 ? 1u<<id : interrupted;
    state.event.wait(g,[&] {
        return state.generation!=ticket || state.active.load(std::memory_order_relaxed)!=pool;
    });
    return true;
}

// Fail closed if a future callback publishes inside the interval.
// End the rest before handing off. Its owner will report interruption.
static void release_for_work(ExpertPool& pool) noexcept {
    if(state.active.load(std::memory_order_acquire)==&pool) (void)finish(pool);
}
}
