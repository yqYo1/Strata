            // This lambda runs only on launch::async threads. Their nested
            // RAM gather workers inherit the submitter's single CPU otherwise.
            static const bool distribute = std::getenv("STRATA_ROW_PP_PLE_WORKERS") != nullptr;
            static const bool observe = std::getenv("STRATA_ROW_PP_PLE_OBSERVE") != nullptr;
            if (row_trial && (distribute || observe)) {
                cpu_set_t mask;
                CPU_ZERO(&mask);
                if (distribute) {
                    auto& topology = strata::aux_cpus::detail::state();
                    std::lock_guard<std::mutex> lock(topology.mu);
                    for (int cpu : topology.workers) {
                        if (cpu >= 0 && cpu < CPU_SETSIZE && cpu != topology.host_cpu &&
                            std::find(topology.allowed.begin(), topology.allowed.end(), cpu) != topology.allowed.end())
                            CPU_SET(cpu, &mask);
                    }
                    if (!CPU_COUNT(&mask) || sched_setaffinity(0, sizeof mask, &mask)) {
                        e = "prefill PLE worker placement";
                        return false;
                    }
                }
                if (observe) {
                    cpu_set_t actual;
                    if (sched_getaffinity(0, sizeof actual, &actual) ||
                        (distribute && !CPU_EQUAL(&actual, &mask))) {
                        e = "prefill PLE affinity mismatch";
                        return false;
                    }
                    std::fprintf(stderr, "ROWPLE %lld %d %d\n", (long long)c,
                                 CPU_COUNT(&actual), CPU_ISSET(0, &actual) ? 1 : 0);
                }
            }
