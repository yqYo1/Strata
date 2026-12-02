// Main-authored exact-math GDN scheduling fixture; repository LICENSE.
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/sycl/checked_cleanup.hpp"
#include "strata/sycl/runtime.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <sycl/ext/oneapi/experimental/graph.hpp>

namespace {
namespace sb = strata::sycl_backend;
namespace p = strata::prefill;
constexpr int C = 10240, HV = 48, V = HV * 128, ST = 128 * V;
constexpr size_t Pad = 32;
constexpr std::array<int, 5> Arms{0, 1, 2, 4, 8};
using Clock = std::chrono::steady_clock;
std::shared_ptr<sb::Runtime> rt;
void need(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}
void admission(const char *phase) {
  const char *setting = std::getenv("STRATA_TEST_MAIN_GATES");
  if (setting && std::string(setting) == "1") {
    std::cout << "COMPONENT_READY " << phase << '\n' << std::flush;
    need(std::cin.get() == 'X', "Main component admission gate");
  }
}
template <class T> T sentinel();
template <> float sentinel<float>() { return -731.25f; }
template <> uint16_t sentinel<uint16_t>() { return 0x5a5a; }
template <> int32_t sentinel<int32_t>() { return 0x5a5a5a5a; }
template <class T> struct Buffer {
  sb::Allocation owner;
  size_t n;
  explicit Buffer(size_t count)
      : owner(rt, (count + 2 * Pad) * sizeof(T), sb::MemoryKind::Device), n(count) {
    reset();
  }
  T *data() { return owner.as<T>() + Pad; }
  void reset() {
    std::vector<T> values(n + 2 * Pad, sentinel<T>());
    rt->wait(rt->compute().memcpy(owner.data(), values.data(), values.size() * sizeof(T)));
  }
  void set(const std::vector<T> &input) {
    need(input.size() == n, "fixture input extent");
    rt->wait(rt->compute().memcpy(data(), input.data(), n * sizeof(T)));
  }
  std::vector<T> get() {
    std::vector<T> values(n + 2 * Pad);
    rt->wait(rt->compute().memcpy(values.data(), owner.data(), values.size() * sizeof(T)));
    for (size_t i = 0; i < Pad; ++i)
      need(values[i] == sentinel<T>() && values[Pad + n + i] == sentinel<T>(), "fixture guard changed");
    return values;
  }
  void immutable(const std::vector<T> &input) {
    auto values = get();
    need(input.size() == n && std::memcmp(values.data() + Pad, input.data(), n * sizeof(T)) == 0,
         "read-only fixture input changed");
  }
};
template <class T> void equal(Buffer<T> &a, Buffer<T> &b) {
  auto x = a.get(), y = b.get();
  need(x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(T)) == 0,
       "partitioned GDN differs bit for bit");
}
struct Trial {
  Buffer<float> state, y;
  Buffer<uint16_t> y16;
  explicit Trial(int tokens) : state(ST), y(size_t(tokens) * V), y16(size_t(tokens) * V) {}
};
struct Case {
  int capacity;
  std::vector<float> h, gate, beta, z, gamma, initial;
  Buffer<float> H, G, B, Z, N;
  std::vector<std::unique_ptr<Trial>> trials;
  explicit Case(int tokens, int arms = 2)
      : capacity(tokens), h(size_t(tokens) * C), gate(size_t(tokens) * HV), beta(gate.size()),
        z(size_t(tokens) * V), gamma(128), initial(ST), H(h.size()), G(gate.size()),
        B(beta.size()), Z(z.size()), N(gamma.size()) {
    for (size_t i = 0; i < h.size(); ++i)
      h[i] = float(int((i * 37 + i / 101 + 17) % 127) - 63) / 512.f;
    for (size_t i = 0; i < gate.size(); ++i) {
      gate[i] = -float((i * 7 + i / HV) % 31) / 32.f;
      beta[i] = float((i * 13 + i / HV) % 17) / 16.f;
    }
    for (size_t i = 0; i < z.size(); ++i)
      z[i] = float(int((i * 19 + i / 131) % 257) - 128) / 8.f;
    for (size_t i = 0; i < gamma.size(); ++i) gamma[i] = .5f + float(i % 17) / 32.f;
    for (size_t i = 0; i < initial.size(); ++i)
      initial[i] = float(int((i * 23 + i / 19) % 61) - 30) / 1024.f;
    H.set(h); G.set(gate); B.set(beta); Z.set(z); N.set(gamma);
    for (int i = 0; i < arms; ++i) {
      trials.push_back(std::make_unique<Trial>(tokens));
      trials.back()->state.set(initial);
    }
  }
  void run(Trial &trial, int partitions, int tokens, int offset = 0, bool barriers3 = false) {
    need(tokens > 0 && offset >= 0 && offset + tokens <= capacity, "fixture run extent");
    if (barriers3)
      p::gdn_recurrence_barriers3(trial.state.data(), H.data() + size_t(offset) * C,
          G.data() + size_t(offset) * HV, B.data() + size_t(offset) * HV, Z.data() + size_t(offset) * V,
          N.data(), 1e-6f, trial.y.data() + size_t(offset) * V, trial.y16.data() + size_t(offset) * V,
          tokens, &rt->compute());
    else if (partitions)
      p::gdn_recurrence_partitioned(trial.state.data(), H.data() + size_t(offset) * C,
          G.data() + size_t(offset) * HV, B.data() + size_t(offset) * HV, Z.data() + size_t(offset) * V,
          N.data(), 1e-6f, trial.y.data() + size_t(offset) * V, trial.y16.data() + size_t(offset) * V,
          tokens, partitions, &rt->compute());
    else
      p::gdn_recurrence(trial.state.data(), H.data() + size_t(offset) * C,
          G.data() + size_t(offset) * HV, B.data() + size_t(offset) * HV, Z.data() + size_t(offset) * V,
          N.data(), 1e-6f, trial.y.data() + size_t(offset) * V, trial.y16.data() + size_t(offset) * V,
          tokens, &rt->compute());
  }
  void compare(Trial &a, Trial &b, int active_tokens = -1) {
    if (active_tokens < 0) active_tokens = capacity;
    equal(a.state, b.state); equal(a.y, b.y); equal(a.y16, b.y16);
    auto values = b.y.get();
    auto image = b.y16.get();
    for (size_t i = 0; i < size_t(active_tokens) * V; ++i)
      need(std::isfinite(values[Pad + i]) &&
           image[Pad + i] == strata::kernels::f16_from_f32(values[Pad + i]), "finite output or FP16 image");
    for (size_t i = size_t(active_tokens) * V; i < size_t(capacity) * V; ++i)
      need(values[Pad + i] == sentinel<float>() && image[Pad + i] == sentinel<uint16_t>(),
           "output tail beyond requested tokens changed");
    auto state = b.state.get();
    need(std::all_of(state.begin(), state.end(), [](float v) { return std::isfinite(v); }), "nonfinite state");
  }
  void immutable() { H.immutable(h); G.immutable(gate); B.immutable(beta); Z.immutable(z); N.immutable(gamma); }
};
void correctness(int tokens, bool split) {
  Case c(tokens);
  c.run(*c.trials[0], 0, tokens);
  for (int partitions : {1, 2, 4, 8}) {
    auto &candidate = *c.trials[1];
    candidate.state.set(c.initial); candidate.y.reset(); candidate.y16.reset();
    if (split) {
      c.run(candidate, partitions, 5);
      c.run(candidate, partitions, tokens - 5, 5);
    } else c.run(candidate, partitions, tokens);
    rt->wait(); c.compare(*c.trials[0], candidate);
    std::cout << "{\"kind\":\"validation\",\"tokens\":" << tokens
              << ",\"partitions\":" << partitions << ",\"split\":" << (split ? "true" : "false")
              << ",\"exact_output_state_fp16\":true,\"guards\":true,\"status\":\"PASS\"}\n";
  }
  c.immutable();
}
void rejection() {
  Case c(1); auto &v = *c.trials[1]; int rejected = 0;
  for (int mode = 0; mode < 6; ++mode) {
    try {
      float host = 0;
      p::gdn_recurrence_partitioned(v.state.data(), mode == 5 ? &host : c.H.data(),
          c.G.data(), c.B.data(), c.Z.data(), c.N.data(), mode == 3 ? NAN : 1e-6f,
          mode == 4 ? v.state.data() : v.y.data(), v.y16.data(), mode == 1 ? 0 : mode == 2 ? 8193 : 1,
          mode == 0 ? 3 : 4, &rt->compute());
    } catch (const std::invalid_argument &) { ++rejected; }
      catch (const std::out_of_range &) { ++rejected; }
  }
  need(rejected == 6, "invalid partition/extent/epsilon/alias/host pointer accepted");
  std::cout << "{\"kind\":\"rejection\",\"cases\":6,\"status\":\"PASS\"}\n";
}
void barriers3_correctness(int tokens, bool split) {
  Case c(tokens, 3);
  c.run(*c.trials[0], 0, tokens);
  for (int arm = 1; arm < 3; ++arm) {
    if (split) {
      c.run(*c.trials[arm], 4, 5, 0, arm == 2);
      c.run(*c.trials[arm], 4, tokens - 5, 5, arm == 2);
    } else c.run(*c.trials[arm], 4, tokens, 0, arm == 2);
  }
  rt->wait();
  c.compare(*c.trials[0], *c.trials[1]);
  c.compare(*c.trials[0], *c.trials[2]);
  c.immutable();
  std::cout << "{\"kind\":\"validation\",\"schedule\":\"barriers3\",\"tokens\":" << tokens
            << ",\"split\":" << (split ? "true" : "false")
            << ",\"exact_vs_fused_and_columns4\":true,\"guards\":true,\"status\":\"PASS\"}\n";
}
void barriers3_rejection() {
  Case c(1); auto &v = *c.trials[1]; int rejected = 0;
  for (int mode = 0; mode < 7; ++mode) {
    try {
      float host = 0;
      p::gdn_recurrence_barriers3(v.state.data(), mode == 5 ? &host : mode == 6 ? nullptr : c.H.data(),
          c.G.data(), c.B.data(), c.Z.data(), c.N.data(), mode == 3 ? NAN : 1e-6f,
          mode == 4 ? v.state.data() : v.y.data(), v.y16.data(),
          mode == 0 ? -1 : mode == 1 ? 0 : mode == 2 ? 8193 : 1, &rt->compute());
    } catch (const std::invalid_argument &) { ++rejected; }
      catch (const std::out_of_range &) { ++rejected; }
    rt->wait();
    equal(c.trials[0]->state, v.state);
    equal(c.trials[0]->y, v.y);
    equal(c.trials[0]->y16, v.y16);
  }
  need(rejected == 7, "invalid barriers3 geometry/epsilon/alias/host/null pointer accepted");
  c.immutable();
  std::cout << "{\"kind\":\"rejection\",\"schedule\":\"barriers3\",\"cases\":7,"
               "\"no_write\":true,\"status\":\"PASS\"}\n";
}
void context(int partitions, bool barriers3 = false) {
  Case c(8192); auto &reference = *c.trials[0], &candidate = *c.trials[1];
  int total = 0;
  for (int chunk = 0; chunk < 32; ++chunk) {
    const int tokens = chunk == 31 ? 8191 : 8192;
    if (chunk == 31) {
      reference.y.reset(); reference.y16.reset(); candidate.y.reset(); candidate.y16.reset();
    }
    c.run(reference, 0, tokens); c.run(candidate, partitions, tokens, 0, barriers3);
    rt->wait(); c.compare(reference, candidate, tokens); total += tokens;
    if (chunk == 15) {
      auto snapshot = candidate.state.get();
      candidate.state.set(c.initial);
      candidate.state.set(std::vector<float>(snapshot.begin() + Pad, snapshot.end() - Pad));
      equal(reference.state, candidate.state);
    }
  }
  need(total == 262143, "context extent");
  // Check both the unchanged decode consumer and partitioned prefill at the
  // final physical position, starting from the same saved262143-token carry.
  const auto snapshot = candidate.state.get();
  c.run(reference, 0, 1, 8191);
  const size_t row = 8191;
  strata::kernels::fused_gdn_step_norm(candidate.state.data(), c.H.data() + row * C,
      c.H.data() + row * C + 16 * 128, c.H.data() + row * C + 32 * 128,
      c.G.data() + row * HV, c.B.data() + row * HV, c.Z.data() + row * V,
      c.N.data(), 1e-6f, candidate.y.data() + row * V, 16, HV, &rt->compute());
  rt->wait(); equal(reference.state, candidate.state); equal(reference.y, candidate.y);
  candidate.state.set(std::vector<float>(snapshot.begin() + Pad, snapshot.end() - Pad));
  c.run(candidate, partitions, 1, 8191, barriers3);
  rt->wait(); c.compare(reference, candidate);
  c.immutable();
  std::cout << "{\"kind\":\"context\",\"tokens\":262144,\"partitions\":" << partitions
            << (barriers3 ? ",\"schedule\":\"barriers3\"" : "")
            << ",\"state_restore\":true,\"existing_decode_tail\":true,\"status\":\"PASS\"}\n";
}
void benchmark(int process) {
  Case c(8192, 5); auto &queue = rt->compute();
  struct Sample { int round, partitions; sycl::event begin, end; double submit_ms; };
  std::vector<Sample> samples;
  for (int round = -1; round < 6; ++round)
    for (int slot = 0; slot < 5; ++slot) {
      const int arm = (slot + round + 1 + process) % 5;
      auto begin = queue.ext_oneapi_submit_barrier();
      const auto start = Clock::now();
      c.run(*c.trials[arm], Arms[arm], 8192);
      const double submit = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      auto end = queue.ext_oneapi_submit_barrier();
      samples.push_back({round, Arms[arm], begin, end, submit});
    }
  rt->wait();
  for (int arm = 1; arm < 5; ++arm) c.compare(*c.trials[0], *c.trials[arm]);
  c.immutable();
  for (auto &s : samples) {
    need(s.begin.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete &&
         s.end.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete,
         "incomplete marker");
    const auto start = s.begin.get_profiling_info<sycl::info::event_profiling::command_end>();
    const auto end = s.end.get_profiling_info<sycl::info::event_profiling::command_start>();
    need(end > start && std::isfinite(s.submit_ms) && s.submit_ms >= 0, "invalid timing interval");
    std::cout << "{\"kind\":\"sample\",\"process\":" << process << ",\"round\":" << s.round
              << ",\"partitions\":" << s.partitions << ",\"queue_interval_ms\":" << double(end - start) / 1e6
              << ",\"host_submit_ms\":" << s.submit_ms << ",\"status\":\"PASS\"}\n";
  }
}
void barriers3_benchmark(int process) {
  constexpr std::array<const char *, 3> names{"fused", "columns4", "barriers3"};
  Case c(8192, 3); auto &queue = rt->compute();
  const auto resolution = queue.get_device().get_info<sycl::info::device::profiling_timer_resolution>();
  need(resolution > 0, "unknown device profiling timer resolution");
  for (int control = 0; control < 8; ++control) {
    auto begin = queue.ext_oneapi_submit_barrier();
    auto end = queue.ext_oneapi_submit_barrier();
    rt->wait(end);
    const auto a = begin.get_profiling_info<sycl::info::event_profiling::command_end>();
    const auto b = end.get_profiling_info<sycl::info::event_profiling::command_start>();
    need(b >= a, "invalid empty marker clock");
    std::cout << "{\"kind\":\"timer_control\",\"process\":" << process << ",\"control\":" << control
              << ",\"resolution_ns\":" << resolution << ",\"empty_marker_gap_ns\":" << b - a
              << ",\"status\":\"PASS\"}\n";
  }
  struct Sample { int round, arm; sycl::event begin, end; double submit_ms; };
  std::vector<Sample> samples;
  for (int round = -1; round < 6; ++round)
    for (int slot = 0; slot < 3; ++slot) {
      const int arm = (slot + round + 1 + process) % 3;
      auto begin = queue.ext_oneapi_submit_barrier();
      const auto start = Clock::now();
      c.run(*c.trials[arm], arm == 0 ? 0 : 4, 8192, 0, arm == 2);
      const double submit = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      auto end = queue.ext_oneapi_submit_barrier();
      samples.push_back({round, arm, begin, end, submit});
    }
  rt->wait();
  c.compare(*c.trials[0], *c.trials[1]); c.compare(*c.trials[0], *c.trials[2]); c.immutable();
  std::cout << "{\"kind\":\"train_validation\",\"process\":" << process
            << ",\"tokens_per_call\":8192,\"updates_per_arm\":7,"
               "\"final_state_output_fp16_exact\":true,\"guards\":true,\"inputs_immutable\":true,"
               "\"status\":\"PASS\"}\n";
  for (auto &s : samples) {
    need(s.begin.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete &&
         s.end.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete,
         "incomplete barriers3 marker");
    const auto start = s.begin.get_profiling_info<sycl::info::event_profiling::command_end>();
    const auto end = s.end.get_profiling_info<sycl::info::event_profiling::command_start>();
    need(end > start && end - start >= 1000000 && double(end - start) / double(resolution) >= 1000 &&
         std::isfinite(s.submit_ms) && s.submit_ms >= 0, "invalid/sub-millisecond/coarse barriers3 interval");
    std::cout << "{\"kind\":\"sample\",\"process\":" << process << ",\"round\":" << s.round
              << ",\"schedule\":\"" << names[s.arm] << "\",\"queue_interval_ms\":" << double(end - start) / 1e6
              << ",\"host_submit_ms\":" << s.submit_ms << ",\"status\":\"PASS\"}\n";
  }
}

void decode_window4_benchmark(int process, bool smoke) {
  constexpr int tokens = 4, layers = 36, rounds = 5, repeats = 128;
  // The verifier stores three convolution-history rows after each recurrence state.
  constexpr size_t state_stride = ST + 3 * C;
  Case c(tokens);
  auto &queue = rt->compute();
  auto &reference = *c.trials[0], &candidate = *c.trials[1];
  const auto verify = [&](bool columns, float *state, float *output) {
    if (columns)
      strata::kernels::gdn_decode_window4_columns(state, c.H.data(), c.G.data(), c.B.data(),
          c.Z.data(), c.N.data(), 1e-6f, output, &queue);
    else
      strata::kernels::gdn_step_norm_multi(state, c.H.data(), C, c.G.data(), c.B.data(), c.Z.data(),
          c.N.data(), 1e-6f, output, 16, HV, tokens, nullptr, &queue);
  };
  verify(false, reference.state.data(), reference.y.data());
  verify(true, candidate.state.data(), candidate.y.data());
  rt->wait();
  reference.state.immutable(c.initial);
  candidate.state.immutable(c.initial);
  equal(reference.y, candidate.y);
  const auto output = reference.y.get();
  need(std::all_of(output.begin() + Pad, output.end() - Pad, [](float x) {
    return std::isfinite(x) && x != sentinel<float>();
  }), "missing or nonfinite decoder result");

  if (smoke) {
    int rejected = 0;
    std::array<float, 128> host_gamma{};
    for (int mode = 0; mode < 4; ++mode) {
      try {
        const float *state = candidate.state.data() + (mode == 3 ? 2 * Pad : 0);
        strata::kernels::gdn_decode_window4_columns(state, c.H.data(),
            c.G.data(), c.B.data(), c.Z.data(), mode == 0 ? host_gamma.data() : c.N.data(),
            mode == 1 ? NAN : 1e-6f, mode == 2 ? candidate.state.data() : candidate.y.data(), &queue);
      } catch (const std::invalid_argument &) {
        ++rejected;
      }
    }
    need(rejected == 4, "invalid decoder pointer, extent, epsilon or alias accepted");
    candidate.state.immutable(c.initial);
    equal(reference.y, candidate.y);
    c.immutable();
    std::cout << "{\"kind\":\"decode_window4_smoke\",\"rejected\":4,\"state_read_only\":true,"
                 "\"bitwise_output\":true,\"guards\":true,\"status\":\"PASS\"}\n";
    return;
  }

  // Rotate the state across the 36 GDN layers. All inputs and the two FP32
  // output buffers are resident before the timing samples begin.
  Buffer<float> states(size_t(layers) * state_stride);
  std::vector<float> original_state(size_t(layers) * state_stride, sentinel<float>());
  for (int layer = 0; layer < layers; ++layer) {
    const float scale = 1.f + float(layer) / 64.f;
    std::transform(c.initial.begin(), c.initial.end(), original_state.begin() + size_t(layer) * state_stride,
                   [scale](float value) { return value * scale; });
  }
  states.set(original_state);
  using namespace sycl::info::event_profiling;
  const auto resolution = queue.get_device().get_info<sycl::info::device::profiling_timer_resolution>();
  need(resolution > 0, "unknown device timer resolution");
  for (int i = 0; i < 4; ++i) {
    const auto first = queue.ext_oneapi_submit_barrier();
    const auto last = queue.ext_oneapi_submit_barrier();
    rt->wait(last);
    const auto a = first.get_profiling_info<command_end>();
    const auto b = last.get_profiling_info<command_start>();
    need(a > 0 && b >= a, "invalid empty decode marker clock");
    std::cout << "{\"kind\":\"timer_control\",\"process\":" << process << ",\"resolution_ns\":" << resolution
              << ",\"empty_marker_gap_ns\":" << b - a << "}\n";
  }
  for (int round = -1; round < rounds; ++round) {
    for (int slot = 0; slot < 2; ++slot) {
      const bool columns = (process + round + 1 + slot) % 2 != 0;
      auto *destination = (columns ? candidate : reference).y.data();
      const auto wall_start = Clock::now();
      const auto begin = queue.ext_oneapi_submit_barrier();
      for (int rep = 0; rep < repeats; ++rep)
        for (int layer = 0; layer < layers; ++layer)
          verify(columns, states.data() + size_t(layer) * state_stride, destination);
      const auto end = queue.ext_oneapi_submit_barrier();
      rt->wait(end);
      const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall_start).count();
      const auto a = begin.get_profiling_info<command_end>(), b = end.get_profiling_info<command_start>();
      need(a > 0 && b >= a && b - a >= 100000000 && b - a >= 100 * resolution,
           "invalid or short decoder batch interval");
      std::cout << "{\"kind\":\"decode_window4_sample\",\"process\":" << process << ",\"round\":" << round
                << ",\"schedule\":\"" << (columns ? "columns4" : "fused")
                << "\",\"verifier_layers\":" << layers << ",\"repetitions\":" << repeats
                << ",\"queue_interval_ms\":" << double(b - a) / 1e6 << ",\"wall_ms\":" << wall_ms << "}\n";
    }
  }
  equal(reference.y, candidate.y);
  // Keep the timed output scratch shared, as it is in the verifier. Validate
  // every distinct state slice separately after measuring the batches.
  std::vector<float> prior_output;
  for (int layer = 0; layer < layers; ++layer) {
    auto *state = states.data() + size_t(layer) * state_stride;
    verify(false, state, reference.y.data());
    verify(true, state, candidate.y.data());
    rt->wait();
    auto expected = reference.y.get();
    auto actual = candidate.y.get();
    need(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0,
         "width-four recurrence differs for a verifier state slice");
    need(std::all_of(expected.begin() + Pad, expected.end() - Pad, [](float x) {
      return std::isfinite(x) && x != sentinel<float>();
    }), "missing or nonfinite state-slice output");
    need(prior_output.empty() ||
         std::memcmp(prior_output.data(), expected.data(), expected.size() * sizeof(float)) != 0,
         "distinct state slices produced indistinguishable output");
    prior_output.swap(expected);
  }
  states.immutable(original_state);
  c.immutable();
  std::cout << "{\"kind\":\"decode_window4_validation\",\"state_slices\":" << layers
            << ",\"state_read_only\":true,\"bitwise_output\":true,"
               "\"guards\":true,\"status\":\"PASS\"}\n";
}

void decode_commit_smoke() {
  constexpr int tokens = strata::kernels::kVerifyMaxT;
  Case c(tokens);
  Buffer<int32_t> keep(1);
  auto &queue = rt->compute();
  auto &reference = *c.trials[0], &candidate = *c.trials[1];
  for (int count = -1; count <= tokens + 1; ++count) {
    const std::vector<int32_t> accepted{count};
    keep.set(accepted);
    reference.state.set(c.initial);
    candidate.state.set(c.initial);
    strata::kernels::gdn_step_norm_multi(reference.state.data(), c.H.data(), C, c.G.data(), c.B.data(),
        c.Z.data(), c.N.data(), 1e-6f, reference.y.data(), 16, HV, tokens, keep.data(), &queue);
    strata::kernels::gdn_decode_commit_state(candidate.state.data(), c.H.data(), c.G.data(), c.B.data(),
        tokens, keep.data(), &queue);
    rt->wait();
    equal(reference.state, candidate.state);
    if (count <= 0) candidate.state.immutable(c.initial);
    keep.immutable(accepted);
    reference.y.get();
  }

  int rejected = 0;
  int32_t host_keep = 1;
  for (int mode = 0; mode < 4; ++mode) {
    try {
      const int rows = mode == 0 ? 0 : mode == 1 ? tokens + 1 : tokens;
      strata::kernels::gdn_decode_commit_state(candidate.state.data(),
          mode == 2 ? candidate.state.data() : c.H.data(), c.G.data(), c.B.data(),
          rows, mode == 3 ? &host_keep : keep.data(), &queue);
    } catch (const std::invalid_argument &) {
      ++rejected;
    }
  }
  need(rejected == 4, "invalid commit extent, alias or keep pointer accepted");
  equal(reference.state, candidate.state);
  c.immutable();
  std::cout << "{\"kind\":\"decode_commit_smoke\",\"keep_cases\":" << tokens + 3
            << ",\"rejected\":" << rejected << ",\"bitwise_state\":true,\"guards\":true,\"status\":\"PASS\"}\n";
}

void decode_commit_graph(int process, bool smoke) {
  namespace ex = sycl::ext::oneapi::experimental;
  constexpr int tokens = 4, rounds = 5, repeats = 256;
  const int layers = smoke ? 2 : 36;
  Case c(tokens, 0);
  auto &queue = rt->compute();
  Buffer<int32_t> keep(1);
  Buffer<float> output(tokens * V), reference(size_t(layers) * ST), candidate(size_t(layers) * ST);
  Buffer<float> reference_read(layers), candidate_read(layers);
  std::vector<float> initial(size_t(layers) * ST);
  for (int layer = 0; layer < layers; ++layer)
    std::copy(c.initial.begin(), c.initial.end(), initial.begin() + size_t(layer) * ST);
  reference.set(initial);
  candidate.set(initial);
  keep.set({1});
  std::unique_ptr<Buffer<float>> direct_reference;
  if (smoke) {
    direct_reference = std::make_unique<Buffer<float>>(initial.size());
    direct_reference->set(initial);
  }

  const auto submit = [&](bool state_only, float *state) {
    if (state_only)
      strata::kernels::gdn_decode_commit_state(state, c.H.data(), c.G.data(), c.B.data(), tokens, keep.data(), &queue);
    else
      strata::kernels::gdn_step_norm_multi(state, c.H.data(), C, c.G.data(), c.B.data(), c.Z.data(),
          c.N.data(), 1e-6f, output.data(), 16, HV, tokens, keep.data(), &queue);
  };
  const auto capture = [&](bool state_only, float *states) {
    ex::command_graph<ex::graph_state::modifiable> graph(queue.get_context(), queue.get_device());
    graph.begin_recording(queue);
    try {
      for (int layer = 0; layer < layers; ++layer) submit(state_only, states + size_t(layer) * ST);
    } catch (...) {
      sb::checked_cleanup([&] { graph.end_recording(queue); }, [] {}, "GDN commit capture retirement");
      throw;
    }
    graph.end_recording(queue);
    need(graph.get_nodes().size() == size_t(layers), "unexpected GDN commit graph topology");
    return graph.finalize();
  };
  const auto fused_graph = capture(false, reference.data());
  const auto state_graph = capture(true, candidate.data());
  const auto replay = [&](bool state_only, bool read_state, int replays) {
    const auto &graph = state_only ? state_graph : fused_graph;
    const float *state = (state_only ? candidate : reference).data();
    auto *read = (state_only ? candidate_read : reference_read).data();
    const auto started = Clock::now();
    for (int rep = 0; rep < replays; ++rep) {
      auto completion = queue.submit([&](sycl::handler &h) { h.ext_oneapi_graph(graph); });
      if (read_state)
        completion = queue.parallel_for(sycl::range<1>(layers), [=](sycl::id<1> i) {
          read[i[0]] = state[i[0] * ST + i[0]];
        });
      rt->wait(completion);
    }
    return std::chrono::duration<double, std::milli>(Clock::now() - started).count();
  };

  double clock_ms = 0;
  for (int i = 0; i < 16; ++i) {
    const auto first = Clock::now();
    const auto last = Clock::now();
    clock_ms = std::max(clock_ms, std::chrono::duration<double, std::milli>(last - first).count());
  }
  if (!smoke) std::cout << "{\"kind\":\"decode_commit_clock\",\"process\":" << process
                        << ",\"clock_pair_ms\":" << clock_ms << "}\n";

  try {
    for (int accepted : {1, 2, 4}) {
      keep.set({accepted});
      for (bool read_state : {false, true}) {
        for (int round = -1; round < (smoke ? 0 : rounds); ++round) {
          for (int slot = 0; slot < 2; ++slot) {
            const bool state_only = (process + round + 1 + slot) % 2 != 0;
            const double elapsed = replay(state_only, read_state, smoke ? 1 : repeats);
            if (smoke) continue;
            need(std::isfinite(elapsed) && elapsed >= 100 && elapsed >= 100 * clock_ms,
                 "short or invalid GDN commit replay batch");
            std::cout << "{\"kind\":\"decode_commit_sample\",\"process\":" << process << ",\"round\":" << round
                      << ",\"accepted\":" << accepted << ",\"endpoint\":\"" << (read_state ? "reader" : "commit")
                      << "\",\"schedule\":\"" << (state_only ? "state" : "fused") << "\",\"layers\":" << layers
                      << ",\"replays\":" << repeats << ",\"wall_ms\":" << elapsed << "}\n";
          }
        }
        const auto state = reference.get();
        const auto changed = candidate.get();
        need(std::memcmp(state.data(), changed.data(), state.size() * sizeof(float)) == 0 &&
             std::all_of(changed.begin() + Pad, changed.end() - Pad, [](float v) { return std::isfinite(v); }),
             "graph commit state differs or is nonfinite");
        if (smoke) {
          for (int layer = 0; layer < layers; ++layer) submit(false, direct_reference->data() + size_t(layer) * ST);
          rt->wait();
          const auto expected = direct_reference->get();
          need(std::memcmp(expected.data(), changed.data(), expected.size() * sizeof(float)) == 0,
               "graph replay differs from the current accepted prefix on the direct path");
        }
        if (read_state) {
          equal(reference_read, candidate_read);
          const auto read = candidate_read.get();
          for (size_t layer = 0; layer < size_t(layers); ++layer)
            need(read[Pad + layer] == changed[Pad + layer * ST + layer], "dependent reader saw stale state");
        }
      }
      keep.immutable({accepted});
    }
    c.immutable();
    output.get();
  } catch (...) {
    sb::checked_cleanup([&] { rt->wait(); }, [] {}, "GDN commit graph completion");
    throw;
  }
  std::cout << "{\"kind\":\"decode_commit_graph_validation\",\"layers\":" << layers
               << ",\"bitwise_state\":true,\"dependent_reader\":true,\"guards\":true,\"status\":\"PASS\"}\n";
}
} // namespace
int main(int argc, char **argv) {
  try {
    std::cout << std::setprecision(12);
    need(argc >= 2, "use --smoke|--validate|--bench PROCESS|--context PARTITIONS|"
                    "--barriers3-smoke|--barriers3-validate|--barriers3-context|--barriers3-bench PROCESS|"
                    "--decode-window4-smoke|--decode-window4-bench PROCESS|--decode-commit-smoke|"
                    "--decode-commit-graph-smoke|--decode-commit-graph PROCESS");
    admission("before-runtime");
    rt = sb::runtime_for();
    admission("runtime-ready");
    const std::string mode = argv[1];
    if (mode == "--smoke" && argc == 2) { correctness(17, false); correctness(17, true); rejection(); }
    else if (mode == "--barriers3-smoke" && argc == 2) {
      barriers3_correctness(17, false); barriers3_correctness(17, true); barriers3_rejection();
    } else if (mode == "--barriers3-validate" && argc == 2) {
      for (int tokens : {1, 33, 65, 129, 8191, 8192}) barriers3_correctness(tokens, false);
    } else if (mode == "--barriers3-context" && argc == 2) context(4, true);
    else if (mode == "--barriers3-bench" && argc == 3) {
      const int process = std::stoi(argv[2]); need(process >= 0 && process < 3, "process ordinal");
      barriers3_benchmark(process);
    }
    else if (mode == "--decode-window4-smoke" && argc == 2)
      decode_window4_benchmark(0, true);
    else if (mode == "--decode-commit-smoke" && argc == 2)
      decode_commit_smoke();
    else if (mode == "--decode-commit-graph-smoke" && argc == 2)
      decode_commit_graph(0, true);
    else if (mode == "--decode-commit-graph" && argc == 3) {
      const int process = std::stoi(argv[2]); need(process >= 0 && process < 3, "process ordinal");
      decode_commit_graph(process, false);
    }
    else if (mode == "--decode-window4-bench" && argc == 3) {
      const int process = std::stoi(argv[2]); need(process >= 0 && process < 3, "process ordinal");
      decode_window4_benchmark(process, false);
    }
    else if (mode == "--validate" && argc == 2)
      for (int tokens : {1, 33, 65, 129, 8191, 8192}) correctness(tokens, false);
    else if (mode == "--bench" && argc == 3) {
      const int process = std::stoi(argv[2]); need(process >= 0 && process < 3, "process ordinal"); benchmark(process);
    } else if (mode == "--context" && argc == 3) {
      const int partitions = std::stoi(argv[2]);
      need(partitions == 1 || partitions == 2 || partitions == 4 || partitions == 8, "context partitions");
      context(partitions);
    } else throw std::invalid_argument("invalid fixture arguments");
    rt->wait();
    admission("before-exit");
    std::cout << "fixture_status=PASS\n";
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
