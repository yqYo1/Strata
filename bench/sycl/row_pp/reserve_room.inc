// Sample after the checked PP drain, before any sweep allocation is freed.
// Polluting the decode hot loop with device queries would change the schedule.
static void prefill_reserve_headroom(Sweep &s) {
    auto gpu = s.q.get_device();
    if (s.format.mixed || !s.direct || !s.q.is_in_order() ||
        !gpu.is_gpu() || !gpu.has(sycl::aspect::ext_intel_free_memory))
        throw std::runtime_error("unavailable PP headroom");
    const auto room = gpu.get_info<sycl::ext::intel::info::device::free_memory>();
    const auto total = gpu.get_info<sycl::info::device::global_mem_size>();
    const auto limit = gpu.get_info<sycl::info::device::max_mem_alloc_size>();
    if (room == 0 || room > total || !limit || limit > total || !s.allocated)
        throw std::runtime_error("invalid PP device memory report");
    std::fprintf(stderr, "ROWROOM %d %zu %llu %llu %llu\n", int(s.n), s.allocated,
                 (unsigned long long)room, (unsigned long long)total, (unsigned long long)limit);

    // Linux xe reports per DRM client. Keep each tuple separate. Several
    // descriptors can belong to the same client. Unknown units stay unknown.
    std::string line;
    std::ifstream status("/proc/self/status");
    while (std::getline(status, line)) {
        long long rss;
        if (std::sscanf(line.c_str(), "VmRSS: %lld", &rss) == 1 && line.ends_with(" kB"))
            std::fprintf(stderr, "ROOMRSS %lld\n", rss);
    }
    for (const auto &item : std::filesystem::directory_iterator("/proc/self/fdinfo")) {
        std::ifstream data(item.path());
        long long client = -1, resident = -1, objects = -1;
        bool xe = false;
        while (std::getline(data, line)) {
            if (line.rfind("drm-driver:", 0) == 0 && line.ends_with("xe")) xe = true;
            if (std::sscanf(line.c_str(), "drm-client-id: %lld", &client) == 1) continue;
            if (line.ends_with(" KiB")) {
                if (std::sscanf(line.c_str(), "drm-resident-vram0: %lld", &resident) == 1) continue;
                std::sscanf(line.c_str(), "drm-total-vram0: %lld", &objects);
            }
        }
        if (xe) std::fprintf(stderr, "ROOMXE %lld %lld %lld\n", client, resident, objects);
    }
    std::fprintf(stderr,"ROOMEND\n");
}
