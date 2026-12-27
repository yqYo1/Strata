    // A dot and the prior output share a fence. Read both after
    // publishing this token's dot. Partial slots alternate so no writer
    // can reuse a plane until all readers pass the next barrier.
    constexpr int width = RG * CB;
    static_assert(RG == 4 && RPG == 32 && CB == 32 && S == 128);
    auto emit = [&](int64_t token, int plane) {
        if (rg == 0) {
            const int j = (2 + plane) * width + c;
            out[(token * HV + head) * S + col] =
                (partial[j] + partial[CB + j] + partial[2 * CB + j] + partial[3 * CB + j]) *
                sycl::rsqrt(float(S));
        }
    };
    static_assert(Policy >= 1 && Policy <= 3);
    auto project = [&](const Inputs& input) {
        float dot = 0.f;
#pragma unroll
        for (int r = 0; r < RPG; ++r)
            dot = sycl::fma(st[r], sycl::group_broadcast(sg, input.k[r / 16], r % 16), dot);
        return dot;
    };
    auto update = [&](int64_t t, const Inputs& input, float dot, const Inputs& next) {
        const int plane = int(t & 1);
        if constexpr (Policy != 3) dot = project(input);
        partial[plane * width + tid] = dot;
        it.barrier(sycl::access::fence_space::local_space);
        const int i = plane * width + c;
        const float sum = partial[i] + partial[CB + i] + partial[2 * CB + i] + partial[3 * CB + i];
        const float delta = (input.value - input.decay * sum) * input.beta;
        if (t != 0) emit(t - 1, plane ^ 1);

        float value = 0.f, next_dot = 0.f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            const float key = sycl::group_broadcast(sg, input.k[r / 16], r % 16);
            const float query = sycl::group_broadcast(sg, input.q[r / 16], r % 16);
            st[r] = sycl::fma(input.decay, st[r], key * delta);
            value = sycl::fma(st[r], query, value);
            if constexpr (Policy == 3) {
                const float k = sycl::group_broadcast(sg, next.k[r / 16], r % 16);
                next_dot = sycl::fma(st[r], k, next_dot);
            }
        }
        partial[(2 + plane) * width + tid] = value;
        return next_dot;
    };

    // Policy 1 changes the fence schedule alone. Policy 2 tests
    // a rolling one-step lookahead. Only policy 3 uses that next key
    // inside the current state-update loop, without changing FMA order.
    int64_t t = 0;
    if constexpr (Policy == 1) {
        for (; t + 1 < T; t += 2) {
            const Inputs first = load(t);
            const Inputs second = load(t + 1);
            update(t, first, 0.f, first);
            update(t + 1, second, 0.f, second);
        }
        if (t < T) {
            const Inputs last = load(t);
            update(t, last, 0.f, last);
        }
    } else {
        Inputs current = load(0);
        float dot = 0.f;
        if constexpr (Policy == 3) dot = project(current);
        for (; t + 1 < T; ++t) {
            const Inputs next = load(t + 1);
            dot = update(t, current, dot, next);
            current = next;
        }
        // There is no lookahead at the last token. The return is dead.
        update(t, current, dot, current);
    }
    it.barrier(sycl::access::fence_space::local_space);
    emit(T - 1, int((T - 1) & 1));
#pragma unroll
    for (int r = 0; r < RPG; ++r) column[r * stride] = st[r];
}
