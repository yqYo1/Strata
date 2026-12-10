// SPDX-FileCopyrightText: 2026 yayoi
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::unified {

enum class ModelFamily {
    Unknown = 0,
    FlashNext,  // Qwen3.8-Flash-Next: n_embd=2560, trunk_layers=48, n_expert=512
    Qwen4Lite,  // Qwen4-35B-A3B (q4_lite): n_embd=2048, trunk_layers=40, n_expert=256
};

struct ModelDetection {
    ModelFamily family = ModelFamily::Unknown;
    std::string source_path;      // Concrete file inspected (GGUF or pack index/native_experts)
    std::string architecture;     // GGUF general.architecture or "pack"
    int64_t n_embd = 0;
    int64_t block_count = 0;
    int64_t nextn_layers = 0;
    int64_t trunk_layers = 0;
    int64_t n_expert = 0;
    int64_t n_head = 0;
    // Optional companion paths discovered when the user passes --model <path>.
    std::string resolved_pack;
    std::string resolved_native;
    std::string resolved_ple;
    std::string error;

    bool ok() const { return family != ModelFamily::Unknown && error.empty(); }
};

const char* family_name(ModelFamily f);

/// Inspect a GGUF file, Strata pack directory, or model root directory and classify the model family.
ModelDetection detect_model_path(const std::string& path);

struct UnifiedCliPlan {
    bool detect_only = false;
    bool show_help = false;
    bool show_version = false;
    std::string model_arg;
    ModelDetection detection;
    std::vector<std::string> forward_args;  // Full argv (including argv[0]) for the selected engine
    std::string error;
};

/// Parse startup CLI arguments, inspect the model file, and prepare engine argv.
UnifiedCliPlan plan_unified_cli(int argc, char** argv);

}  // namespace strata::unified
