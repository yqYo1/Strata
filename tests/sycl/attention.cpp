#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/sycl/checked_cleanup.hpp"
#include "strata/sycl/compat/cuda_runtime.h"
#include "strata/sycl/runtime.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>
using namespace strata;
using namespace strata::kernels;
namespace {
std::shared_ptr<sycl_backend::Runtime> runtime;
template <class T> struct Buffer {
  sycl_backend::Allocation mem;
  Buffer(size_t n)
      : mem(runtime, n * sizeof(T), sycl_backend::MemoryKind::Device) {}
  T *data() { return mem.as<T>(); }
  void put(const std::vector<T> &v) {
    runtime->wait(
        runtime->compute().memcpy(data(), v.data(), v.size() * sizeof(T)));
  }
  std::vector<T> get() {
    std::vector<T> v(mem.size() / sizeof(T));
    runtime->wait(runtime->compute().memcpy(v.data(), data(), mem.size()));
    return v;
  }
};
void check(bool c, const char *what) {
  if (!c)
    throw std::runtime_error(what);
}
void close(float a, double b, double tol, const char *what) {
  if (!std::isfinite(a) || std::abs(a - b) > tol * (1 + std::abs(b)))
    throw std::runtime_error(std::string(what) + ": " + std::to_string(a) +
                             " vs " + std::to_string(b));
}
uint16_t half(float x) { return std::bit_cast<uint16_t>(_Float16(x)); }
float decode(uint16_t x) { return float(std::bit_cast<_Float16>(x)); }
void attention(int heads, int kvheads, int dim, int count, bool large) {
  const int cap = count + 17, n = heads * dim;
  QsaShapes s = qsa_real_shapes();
  s.n_head = heads;
  s.n_head_kv = kvheads;
  s.head_dim = dim;
  std::vector<float> q(n);
  std::vector<uint16_t> k(cap * kvheads * dim), v(k.size());
  for (int i = 0; i < n; ++i)
    q[i] = float(std::sin(i * .13) * (large ? 30. : 1.));
  for (size_t i = 0; i < k.size(); ++i) {
    k[i] = half(float(std::cos(i * .093) * (large ? 10. : 1.)));
    v[i] = half(float(std::sin(i * .037) + .1 * (i / dim % kvheads)));
  }
  Buffer<float> dq(n), out(n + 16), weights(heads * cap + 16), scalar(n + 16);
  Buffer<uint16_t> dk(k.size()), dv(v.size());
  Buffer<int32_t> step(kStepCount);
  dq.put(q);
  dk.put(k);
  dv.put(v);
  step.put({0, count, 0, count});
  out.put(std::vector<float>(n + 16, 1234.f));
  scalar.put(std::vector<float>(n + 16, 1234.f));
  weights.put(std::vector<float>(heads * cap + 16, 1234.f));
  qsa_attend_step(dq.data(), dk.data(), dv.data(), step.data(), cap, s,
                  out.data(), weights.data(), &runtime->compute());
  const auto result = out.get(), actualw = weights.get();
  qsa_attend(dq.data(), dk.data(), dv.data(), count, s, scalar.data(), nullptr,
             &runtime->compute());
  check(scalar.get() == result, "scalar/step attention bit parity");
  double worst = 0;
  for (int h = 0; h < heads; ++h) {
    const int kvh = h / (heads / kvheads);
    std::vector<double> p(count);
    double mx = -INFINITY, z = 0;
    for (int j = 0; j < count; ++j) {
      double dot = 0;
      for (int d = 0; d < dim; ++d)
        dot +=
            double(q[h * dim + d]) * decode(k[(j * kvheads + kvh) * dim + d]);
      p[j] = dot / std::sqrt(double(dim));
      mx = std::max(mx, p[j]);
    }
    for (auto &a : p) {
      a = std::exp(a - mx);
      z += a;
    }
    for (auto &a : p)
      a /= z;
    for (int d = 0; d < dim; ++d) {
      double ref = 0;
      for (int j = 0; j < count; ++j)
        ref += p[j] * decode(v[(j * kvheads + kvh) * dim + d]);
      worst = std::max(worst, std::abs(result[h * dim + d] - ref));
      close(result[h * dim + d], ref, large ? 3e-4 : 4e-6,
            "attention double oracle");
    }
    double sum = 0;
    for (int j = 0; j < count; ++j) {
      close(actualw[h * count + j], p[j], large ? 3e-4 : 2e-6,
            "softmax weights");
      sum += actualw[h * count + j];
    }
    if (count)
      close(float(sum), 1., 2e-6, "softmax sum");
  }
  for (size_t i = n; i < result.size(); ++i)
    check(result[i] == 1234.f, "attention guard");
  for (size_t i = heads * count; i < actualw.size(); ++i)
    check(actualw[i] == 1234.f, "weight guard");
  step.put({0, 0, 0, 0});
  qsa_attend_step(dq.data(), dk.data(), dv.data(), step.data(), cap, s,
                  out.data(), nullptr, &runtime->compute());
  const auto empty = out.get();
  for (int i = 0; i < n; ++i)
    check(empty[i] == 0, "empty attention");
  std::cout << "attention heads=" << heads << " kv=" << kvheads
            << " dim=" << dim << " cells=" << count << " large=" << large
            << " max_abs=" << worst << "\n";
}
void check_graph(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

struct QueryCopyGraphs {
  cudaStream_t stream = nullptr;
  std::array<cudaGraphExec_t, 12> layers{};
  cudaGraph_t recording = nullptr;
  cudaEvent_t done = nullptr;
  bool capturing = false;

  ~QueryCopyGraphs() {
    sycl_backend::checked_cleanup([&] {
      if (capturing)
        check_graph(cudaStreamEndCapture(stream, &recording));
      if (stream) check_graph(cudaStreamSynchronize(stream));
    }, [&] {
      for (auto graph : layers)
        if (graph) check_graph(cudaGraphExecDestroy(graph));
      if (recording) check_graph(cudaGraphDestroy(recording));
      if (done) check_graph(cudaEventDestroy(done));
      if (stream) check_graph(cudaStreamDestroy(stream));
    }, "decode QSA query-copy graph retirement");
  }
};

bool same_float_bits(float a, float b) {
  return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

void query_copy_graph_cost(const float* from, Buffer<float>& output,
                           const std::vector<float>& expected, size_t padding,
                           bool packed, bool measure) {
  using Clock = std::chrono::steady_clock;
  const auto millis = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  constexpr size_t rows = 96, row_bytes = 256 * sizeof(float);
  constexpr int windows = 512, batches = 5;
  float* const to = output.data() + padding;
  QueryCopyGraphs owner;
  check_graph(cudaStreamCreate(&owner.stream));
  check_graph(cudaEventCreateWithFlags(&owner.done, cudaEventDisableTiming));
  const auto capture_start = Clock::now();
  for (auto& layer : owner.layers) {
    check_graph(cudaStreamBeginCapture(owner.stream, cudaStreamCaptureModeThreadLocal));
    owner.capturing = true;
    if (packed)
      decode_qsa_pack_queries(from, to, rows, owner.stream);
    else
      check_graph(cudaMemcpy2DAsync(to, row_bytes, from, 2 * row_bytes,
                                    row_bytes, rows, cudaMemcpyDeviceToDevice, owner.stream));
    check_graph(cudaStreamEndCapture(owner.stream, &owner.recording));
    owner.capturing = false;
    check_graph(cudaGraphInstantiate(&layer, owner.recording, 0));
    check_graph(cudaGraphDestroy(owner.recording));
    owner.recording = nullptr;
  }
  const double capture_ms = millis(capture_start);
  const auto launch = [&](cudaGraphExec_t layer) {
    check_graph(sycl_backend::compat::graph_launch_with_completion(layer, owner.stream, owner.done));
    check_graph(cudaEventSynchronize(owner.done));
  };
  const auto replay = [&] {
    for (auto layer : owner.layers)
      launch(layer);
  };
  if (measure) {
    const auto first_start = Clock::now();
    replay();
    const double first_ms = millis(first_start);
    replay();
    double timer_ms = 0;
    for (int sample = 0; sample < 128; ++sample)
      timer_ms += millis(Clock::now());
    timer_ms /= 128;
    const char* arm = packed ? "packed" : "pitched";
    std::cout << "query_copy_capture arm=" << arm << " rows=" << rows
              << " layers=" << owner.layers.size() << " ms=" << capture_ms
              << " first_replay_ms=" << first_ms << " timer_ms=" << timer_ms << '\n';
    for (int batch = 0; batch < batches; ++batch) {
      const auto start = Clock::now();
      for (int window = 0; window < windows; ++window)
        replay();
      std::cout << "query_copy_replay arm=" << arm << " batch=" << batch
                << " windows=" << windows << " ms=" << millis(start) << '\n';
    }
  }
  const std::vector<float> poison(expected.size(), 1234.f);
  for (auto layer : owner.layers) {
    output.put(poison);
    launch(layer);
    const auto actual = output.get();
    check(std::equal(expected.begin(), expected.end(), actual.begin(), same_float_bits),
          "decode QSA layer failed graph payload or guard parity");
  }
}

void decode_query_pack(std::string_view graph_arm = {}, bool measure = false) {
  constexpr int rows = 4 * 24, dim = 256, padding = 16;
  constexpr size_t count = rows * dim;
  std::vector<float> full(count * 2 + 2 * padding, -1234.f);
  std::vector<float> expected(count + 2 * padding, 1234.f);
  for (int row = 0; row < rows; ++row) {
    for (int channel = 0; channel < dim; ++channel) {
      const float query = channel == 0 ? -0.f : float(row * dim + channel);
      full[padding + row * 2 * dim + channel] = query;
      full[padding + row * 2 * dim + dim + channel] = -query - 0.5f;
      expected[padding + row * dim + channel] = query;
    }
  }
  Buffer<float> input(full.size()), output(expected.size());
  input.put(full);
  output.put(std::vector<float>(expected.size(), 1234.f));
  if (graph_arm.empty())
    decode_qsa_pack_queries(input.data() + padding, output.data() + padding,
                            rows, &runtime->compute());
  else
    query_copy_graph_cost(input.data() + padding, output, expected, padding, graph_arm == "packed", measure);
  const auto packed = output.get(), preserved = input.get();
  check(std::equal(expected.begin(), expected.end(), packed.begin(), same_float_bits),
        "decode QSA query packing or output guard changed");
  check(std::equal(full.begin(), full.end(), preserved.begin(), same_float_bits),
        "decode QSA query packing modified its input");
}

void gate_norm(int dim, int heads) {
  QsaShapes s = qsa_real_shapes();
  s.n_head = heads;
  s.head_dim = dim;
  const int n = heads * dim;
  std::vector<float> a(n), full(2 * n), gamma(dim);
  for (int i = 0; i < n; ++i)
    a[i] = float(std::sin(i * .01));
  for (int h = 0; h < heads; ++h)
    for (int d = 0; d < dim; ++d) {
      full[h * 2 * dim + d] = 999.f;
      full[h * 2 * dim + dim + d] = float((d % 11) - 5) * 20.f;
    }
  for (int d = 0; d < dim; ++d)
    gamma[d] = .8f + .01f * (d % 13);
  Buffer<float> da(n), df(2 * n), dg(dim), out(n + 16);
  Buffer<uint16_t> oh(n + 16);
  da.put(a);
  df.put(full);
  dg.put(gamma);
  out.put(std::vector<float>(n + 16, 1234.f));
  oh.put(std::vector<uint16_t>(n + 16, 0xa5a5));
  qsa_gate_apply_f32(da.data(), df.data(), s, out.data(), &runtime->compute());
  qsa_gate_apply(da.data(), df.data(), s, oh.data(), &runtime->compute());
  auto f = out.get();
  auto bits = oh.get();
  for (int i = 0; i < n; ++i) {
    double raw = full[(i / dim) * 2 * dim + dim + i % dim];
    float ref = float(double(a[i]) / (1. + std::exp(-raw)));
    close(f[i], ref, 1e-7, "double gate");
    check(bits[i] == half(ref), "FP16 gate bytes");
  }
  native_qsa_gate_apply(da.data(), df.data(), da.data(), heads, dim,
                        &runtime->compute());
  f = da.get();
  for (int i = 0; i < n; ++i) {
    float raw = full[(i / dim) * 2 * dim + dim + i % dim];
    close(f[i], a[i] / (1.f + std::exp(-raw)), 2e-7, "native gate");
  }
  da.put(a);
  native_qsa_rms_norm_weighted(da.data(), dg.data(), da.data(), dim, heads,
                               1e-6f, &runtime->compute());
  f = da.get();
  for (int h = 0; h < heads; ++h) {
    double ss = 0;
    for (int d = 0; d < dim; ++d)
      ss += double(a[h * dim + d]) * a[h * dim + d];
    double scale = 1 / std::sqrt(ss / dim + 1e-6f);
    for (int d = 0; d < dim; ++d)
      close(f[h * dim + d], a[h * dim + d] * scale * gamma[d], 2e-6,
            "native weighted RMS");
  }
  auto guards = out.get();
  for (size_t i = n; i < guards.size(); ++i)
    check(guards[i] == 1234.f && bits[i] == 0xa5a5, "gate guard");
}
} // namespace
int main(int argc, char** argv) {
  try {
    const std::string_view mode = argc == 2 ? argv[1] : "";
    check(argc == 1 || mode == "--decode-query-copy-pitched" ||
          mode == "--decode-query-copy-packed" || mode == "--decode-query-copy-smoke",
          "invalid attention fixture mode");
    runtime = sycl_backend::runtime_for();
    if (!mode.empty()) {
      if (mode == "--decode-query-copy-smoke") {
        decode_query_pack("pitched");
        decode_query_pack("packed");
      } else {
        decode_query_pack(mode == "--decode-query-copy-packed" ? "packed" : "pitched", true);
      }
      std::cout << "query_copy_parity=passed\n";
      return 0;
    }
    for (int n : {0, 1, 7, 257, 2051}) {
      attention(24, 2, 256, n, false);
      if (n)
        attention(6, 3, 68, n, false);
    }
    attention(24, 2, 256, 257, true);
    decode_query_pack();
    for (int dim : {66, 128, 256, 1024, 2560})
      gate_norm(dim, 3);
    Buffer<float> a(512), b(512), w(512);
    Buffer<uint16_t> k(512), v(512);
    Buffer<int32_t> step(4);
    auto reject = [](auto f) {
      bool caught = false;
      try {
        f();
      } catch (const std::invalid_argument &) {
        caught = true;
      }
      check(caught, "invalid attention accepted");
    };
    auto s = qsa_real_shapes();
    s.n_head = 2;
    s.n_head_kv = 2;
    reject([&] {
      qsa_attend(a.data(), k.data(), v.data(), 1, s, a.data(), nullptr,
                 nullptr);
    });
    reject([&] {
      qsa_attend_step(a.data(), k.data(), v.data(), nullptr, 1, s, b.data(),
                      nullptr, nullptr);
    });
    reject([&] {
      native_qsa_rms_norm_weighted(a.data(), w.data(), b.data(), 128, 2, 1e-6f,
                                   nullptr);
    });
    reject([&] {
      native_qsa_rms_norm_weighted(a.data(), w.data(), a.data() + 1, 128, 2,
                                   1e-6f, &runtime->compute());
    });
    reject([&] {
      decode_qsa_pack_queries(a.data(), a.data() + 1, 1, &runtime->compute());
    });
    reject([&] {
      decode_qsa_pack_queries(a.data() + 1, b.data(), 1, &runtime->compute());
    });
    runtime->wait();
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
