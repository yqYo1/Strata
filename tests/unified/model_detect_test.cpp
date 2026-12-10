// SPDX-FileCopyrightText: 2026 yayoi
// SPDX-License-Identifier: MIT
#include "strata/unified/model_detect.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

template <typename T>
void put_pod(std::ostream& out, T v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

void put_str(std::ostream& out, const std::string& s) {
    put_pod<uint64_t>(out, s.size());
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_synthetic_gguf(const fs::path& p, const std::string& arch, uint32_t embd, uint32_t blocks,
                          uint32_t experts, uint32_t nextn) {
    std::ofstream out(p, std::ios::binary);
    out.write("GGUF", 4);
    put_pod<uint32_t>(out, 3);
    put_pod<uint64_t>(out, 0);
    put_pod<uint64_t>(out, nextn > 0 ? 6 : 5);

    put_str(out, "general.architecture");
    put_pod<uint32_t>(out, 8);
    put_str(out, arch);

    // Include an array KV to verify array skipping.
    put_str(out, "tokenizer.ggml.scores");
    put_pod<uint32_t>(out, 9);
    put_pod<uint32_t>(out, 6);  // float32
    put_pod<uint64_t>(out, 4);
    for (int i = 0; i < 4; ++i) put_pod<float>(out, static_cast<float>(i));

    put_str(out, arch + ".embedding_length");
    put_pod<uint32_t>(out, 4);
    put_pod<uint32_t>(out, embd);

    put_str(out, arch + ".block_count");
    put_pod<uint32_t>(out, 4);
    put_pod<uint32_t>(out, blocks);

    put_str(out, arch + ".expert_count");
    put_pod<uint32_t>(out, 4);
    put_pod<uint32_t>(out, experts);

    if (nextn > 0) {
        put_str(out, arch + ".nextn_predict_layers");
        put_pod<uint32_t>(out, 4);
        put_pod<uint32_t>(out, nextn);
    }
}

void check_real_if_present(const fs::path& p, strata::unified::ModelFamily expected) {
    std::error_code ec;
    if (!fs::exists(p, ec)) return;
    const auto d = strata::unified::detect_model_path(p.string());
    if (!d.ok() || d.family != expected) {
        std::fprintf(stderr, "FAIL real path %s: expected=%s got=%s err=%s\n", p.c_str(),
                     strata::unified::family_name(expected), strata::unified::family_name(d.family), d.error.c_str());
        std::exit(1);
    }
    std::printf("PASS real: %s -> %s (embd=%lld layers=%lld experts=%lld)\n", p.filename().c_str(),
                strata::unified::family_name(d.family), (long long) d.n_embd, (long long) d.trunk_layers,
                (long long) d.n_expert);
}

}  // namespace

int main() {
    const fs::path tmp = fs::temp_directory_path() / "strata-unified-detect-test";
    fs::remove_all(tmp);
    fs::create_directories(tmp / "q4_dir/pack");
    fs::create_directories(tmp / "fn_pack");

    // 1. Synthetic Flash-Next GGUF
    const fs::path fn_gguf = tmp / "flash_next.gguf";
    write_synthetic_gguf(fn_gguf, "qwen4exp", 2560, 48, 512, 0);
    {
        const auto d = strata::unified::detect_model_path(fn_gguf.string());
        assert(d.ok() && d.family == strata::unified::ModelFamily::FlashNext);
        assert(d.n_embd == 2560 && d.trunk_layers == 48 && d.n_expert == 512);
    }

    // 2. Synthetic Qwen4 raw shard (41 blocks, nextn=1 -> trunk=40)
    const fs::path q4_raw = tmp / "q4_dir/Qwen4-00001-of-00002.gguf";
    write_synthetic_gguf(q4_raw, "qwen4exp", 2048, 41, 256, 1);
    {
        std::ofstream(tmp / "q4_dir/Qwen4-00002-of-00002.gguf") << "placeholder";
        std::ofstream(tmp / "q4_dir/pack/index.txt")
            << "# index\nblk.0.ffn_gate_inp.weight 0 4 0 1 0 1 2048 256 0 0 1 0 0 0 0 0 0 0\n";
        const auto d = strata::unified::detect_model_path(q4_raw.string());
        assert(d.ok() && d.family == strata::unified::ModelFamily::Qwen4Lite);
        assert(d.n_embd == 2048 && d.trunk_layers == 40 && d.n_expert == 256);
        assert(!d.resolved_pack.empty() && !d.resolved_ple.empty());
    }

    // 3. Synthetic Flash-Next pack dir
    {
        std::ofstream(tmp / "fn_pack/index.txt")
            << "# index\nblk.0.ffn_gate_inp.weight 0 4 0 1 0 1 2560 512 0 0 1 0 0 0 0 0 0 0\n"
            << "blk.47.ffn_gate_inp.weight 0 4 0 1 0 1 2560 512 0 0 1 0 0 0 0 0 0 0\n";
        const auto d = strata::unified::detect_model_path((tmp / "fn_pack").string());
        assert(d.ok() && d.family == strata::unified::ModelFamily::FlashNext);
    }

    // 4. Unsupported geometry must fail cleanly
    const fs::path bad_gguf = tmp / "bad.gguf";
    write_synthetic_gguf(bad_gguf, "llama", 4096, 32, 0, 0);
    {
        const auto d = strata::unified::detect_model_path(bad_gguf.string());
        assert(!d.ok() && d.family == strata::unified::ModelFamily::Unknown);
    }

    // 5. CLI planning with --model strips --model and populates companion args
    {
        std::string a0 = "strata", a1 = "--model", a2 = q4_raw.string(), a3 = "--serve", a4 = "--kv", a5 = "nvfp4";
        char* argv[] = {a0.data(), a1.data(), a2.data(), a3.data(), a4.data(), a5.data()};
        const auto plan = strata::unified::plan_unified_cli(6, argv);
        assert(plan.error.empty() && plan.detection.family == strata::unified::ModelFamily::Qwen4Lite);
        bool saw_model = false, saw_pack = false, saw_native = false, saw_ple = false, saw_kv = false;
        for (const auto& s : plan.forward_args) {
            if (s == "--model") saw_model = true;
            if (s == "--pack") saw_pack = true;
            if (s == "--native") saw_native = true;
            if (s == "--ple-gguf") saw_ple = true;
            if (s == "nvfp4") saw_kv = true;
        }
        assert(!saw_model && saw_pack && saw_native && saw_ple && saw_kv);
    }

    // 5b. Regression: existing file passed as value to another flag (--expert-profile) must NOT be consumed as positional model
    {
        const fs::path prof = tmp / "profile.bin";
        std::ofstream(prof) << "stub";
        std::string a0 = "strata", a1 = "--model", a2 = fn_gguf.string(), a3 = "--expert-profile", a4 = prof.string();
        char* argv[] = {a0.data(), a1.data(), a2.data(), a3.data(), a4.data()};
        const auto plan = strata::unified::plan_unified_cli(5, argv);
        assert(plan.error.empty() && plan.detection.family == strata::unified::ModelFamily::FlashNext);
        bool saw_prof = false;
        for (size_t i = 1; i + 1 < plan.forward_args.size(); ++i) {
            if (plan.forward_args[i] == "--expert-profile" && plan.forward_args[i + 1] == prof.string()) saw_prof = true;
        }
        assert(saw_prof);
    }

    // 6. Real downloaded models on this workstation (if present)
    if (const char* home = std::getenv("HOME")) {
        const fs::path base = fs::path(home) / ".local/share/strata-sycl";
        check_real_if_present(base / "models/qwen3.8-flash-next-iq3_s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
                              strata::unified::ModelFamily::FlashNext);
        check_real_if_present(base / "models/qwen3.8-flash-next-q2_0/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf",
                              strata::unified::ModelFamily::FlashNext);
        check_real_if_present(base / "packs/qwen3.8-flash-next-iq3_s", strata::unified::ModelFamily::FlashNext);
        check_real_if_present(base / "models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                              strata::unified::ModelFamily::Qwen4Lite);
        check_real_if_present(base / "models/qwen4-35b-a3b/UD-Q4_K_XL/strata-v0229/trunk40.gguf",
                              strata::unified::ModelFamily::Qwen4Lite);
        check_real_if_present(base / "models/qwen4-35b-a3b/UD-Q4_K_XL/strata-v0229/pack",
                              strata::unified::ModelFamily::Qwen4Lite);
        check_real_if_present(base / "models/qwen4-35b-a3b/Unbound-Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf",
                              strata::unified::ModelFamily::Qwen4Lite);
        check_real_if_present(base / "models/qwen4-35b-a3b/Unbound-Q4_K_M/strata-v0229/trunk40.gguf",
                              strata::unified::ModelFamily::Qwen4Lite);
    }

    fs::remove_all(tmp);
    std::printf("ALL model_detect_test CHECKS PASSED\n");
    return 0;
}
