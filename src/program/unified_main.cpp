// SPDX-FileCopyrightText: 2026 yayoi
// SPDX-License-Identifier: MIT
#include "strata/unified/model_detect.hpp"

#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

extern "C" {
extern const unsigned char strata_embedded_flash_next_start[] __attribute__((weak));
extern const unsigned char strata_embedded_flash_next_end[] __attribute__((weak));
extern const unsigned char strata_embedded_q4_lite_start[] __attribute__((weak));
extern const unsigned char strata_embedded_q4_lite_end[] __attribute__((weak));
}

namespace {

using EngineEntryFn = int (*)(int, char**);

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s --model <gguf-or-dir> [engine options...]\n"
                 "       %s --native <gguf> --pack <dir> [engine options...]\n"
                 "       %s --detect-only --model <gguf-or-dir>\n"
                 "       %s --version\n"
                 "\n"
                 "Unified single-binary Strata SYCL engine.\n"
                 "Inspects the supplied model file at startup and dispatches to the matching\n"
                 "optimized engine module (flash_next or q4_lite) in-process.\n",
                 argv0, argv0, argv0, argv0);
}

bool load_embedded_module(const char* name, const unsigned char* start, const unsigned char* end,
                          void*& handle_out, int& fd_out, std::string& err) {
    if (!start || !end || end <= start) {
        err = std::string("embedded engine module '") + name + "' is not linked into this binary";
        return false;
    }
    const size_t total = static_cast<size_t>(end - start);
    const int fd = memfd_create(name, MFD_CLOEXEC);
    if (fd < 0) {
        err = std::string("memfd_create failed for '") + name + "': " + std::strerror(errno);
        return false;
    }
    size_t off = 0;
    while (off < total) {
        const ssize_t n = write(fd, start + off, total - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            err = std::string("write(memfd) failed for '") + name + "': " + std::strerror(errno);
            close(fd);
            return false;
        }
        off += static_cast<size_t>(n);
    }
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
    void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        const char* de = dlerror();
        err = std::string("dlopen(") + name + ") failed: " + (de ? de : "unknown error");
        close(fd);
        return false;
    }
    handle_out = h;
    fd_out = fd;
    return true;
}

bool load_companion_module(const char* argv0, const char* filename, void*& handle_out, std::string& err) {
    std::error_code ec;
    std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec || self.empty()) self = std::filesystem::path(argv0 ? argv0 : ".");
    const std::filesystem::path mod = self.parent_path() / filename;
    if (!std::filesystem::is_regular_file(mod, ec)) {
        err = "companion engine module not found: " + mod.string();
        return false;
    }
    void* h = dlopen(mod.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        const char* de = dlerror();
        err = std::string("dlopen(") + mod.string() + ") failed: " + (de ? de : "unknown error");
        return false;
    }
    handle_out = h;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const strata::unified::UnifiedCliPlan plan = strata::unified::plan_unified_cli(argc, argv);
    if (plan.show_help) {
        print_usage(argc > 0 ? argv[0] : "strata");
        return 0;
    }
    if (plan.show_version) {
        std::printf("strata-unified (flash_next + q4_lite)\n");
        return 0;
    }
    if (!plan.error.empty()) {
        std::fprintf(stderr, "strata unified: %s\n", plan.error.c_str());
        return 2;
    }

    const auto& d = plan.detection;
    const char* fname = strata::unified::family_name(d.family);
    if (plan.detect_only) {
        std::printf("family=%s arch=%s n_embd=%lld trunk_layers=%lld block_count=%lld n_expert=%lld source=%s\n",
                    fname, d.architecture.c_str(), (long long) d.n_embd, (long long) d.trunk_layers,
                    (long long) d.block_count, (long long) d.n_expert, d.source_path.c_str());
        if (!d.resolved_pack.empty()) std::printf("pack=%s\n", d.resolved_pack.c_str());
        if (!d.resolved_native.empty()) std::printf("native=%s\n", d.resolved_native.c_str());
        if (!d.resolved_ple.empty()) std::printf("ple=%s\n", d.resolved_ple.c_str());
        return 0;
    }

    std::fprintf(stderr,
                 "strata unified: selected engine '%s' from %s (n_embd=%lld, layers=%lld, experts=%lld)\n",
                 fname, d.source_path.c_str(), (long long) d.n_embd, (long long) d.trunk_layers,
                 (long long) d.n_expert);
    std::fflush(stderr);

    const unsigned char* mod_start = nullptr;
    const unsigned char* mod_end = nullptr;
    const char* mod_name = nullptr;
    const char* mod_file = nullptr;
    if (d.family == strata::unified::ModelFamily::FlashNext) {
        mod_start = strata_embedded_flash_next_start;
        mod_end = strata_embedded_flash_next_end;
        mod_name = "strata_engine_flash_next";
        mod_file = "libstrata_engine_flash_next.so";
    } else if (d.family == strata::unified::ModelFamily::Qwen4Lite) {
        mod_start = strata_embedded_q4_lite_start;
        mod_end = strata_embedded_q4_lite_end;
        mod_name = "strata_engine_q4_lite";
        mod_file = "libstrata_engine_q4_lite.so";
    } else {
        std::fprintf(stderr, "strata unified: internal error: unmapped family\n");
        return 2;
    }

    void* handle = nullptr;
    int memfd = -1;
    std::string err;
    const bool has_embedded = (mod_start != nullptr && mod_end != nullptr && mod_end > mod_start);
    const bool loaded = has_embedded
                            ? load_embedded_module(mod_name, mod_start, mod_end, handle, memfd, err)
                            : load_companion_module(argc > 0 ? argv[0] : "strata", mod_file, handle, err);
    if (!loaded) {
        std::fprintf(stderr, "strata unified: %s\n", err.c_str());
        return 1;
    }

    dlerror();
    auto entry = reinterpret_cast<EngineEntryFn>(dlsym(handle, "strata_engine_main"));
    if (!entry) {
        const char* de = dlerror();
        std::fprintf(stderr, "strata unified: missing strata_engine_main in %s: %s\n",
                     mod_name, de ? de : "unknown");
        dlclose(handle);
        if (memfd >= 0) close(memfd);
        return 1;
    }

    std::vector<char*> fwd_argv;
    fwd_argv.reserve(plan.forward_args.size() + 1);
    std::vector<std::string> storage = plan.forward_args;
    for (std::string& s : storage) fwd_argv.push_back(s.data());
    fwd_argv.push_back(nullptr);

    const int rc = entry(static_cast<int>(storage.size()), fwd_argv.data());
    // Intentionally exit before dlclose if engine left SYCL runtime threads/atexit hooks;
    // normal return unwinds cleanly once engine_main returns.
    if (memfd >= 0) close(memfd);
    return rc;
}
