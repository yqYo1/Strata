// SPDX-FileCopyrightText: 2026 yayoi
// SPDX-License-Identifier: MIT
#include "strata/unified/model_detect.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace strata::unified {

const char* family_name(ModelFamily f) {
    switch (f) {
        case ModelFamily::FlashNext: return "flash_next";
        case ModelFamily::Qwen4Lite: return "q4_lite";
        default: return "unknown";
    }
}

namespace {

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    const size_t off = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i])))
            return false;
    }
    return true;
}

ModelFamily classify_geometry(int64_t n_embd, int64_t trunk_layers, int64_t block_count, int64_t n_expert) {
    const int64_t layers = trunk_layers > 0 ? trunk_layers : block_count;
    if (n_embd == 2560 && (layers == 48 || block_count == 48) && (n_expert == 512 || n_expert == 0))
        return ModelFamily::FlashNext;
    if (n_embd == 2048 && (layers == 40 || block_count == 40) && (n_expert == 256 || n_expert == 0))
        return ModelFamily::Qwen4Lite;
    return ModelFamily::Unknown;
}

template <typename T>
bool read_pod(std::istream& in, T& out) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&out), sizeof(T)));
}

bool read_gguf_string(std::istream& in, std::string& out, uint64_t max_len = (1ull << 24)) {
    uint64_t len = 0;
    if (!read_pod(in, len) || len > max_len) return false;
    out.resize(static_cast<size_t>(len));
    if (len > 0 && !in.read(out.data(), static_cast<std::streamsize>(len))) return false;
    return true;
}

size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;  // UINT8, INT8, BOOL
        case 2: case 3: return 2;          // UINT16, INT16
        case 4: case 5: case 6: return 4;  // UINT32, INT32, FLOAT32
        case 10: case 11: case 12: return 8;  // UINT64, INT64, FLOAT64
        default: return 0;
    }
}

bool read_gguf_int(std::istream& in, uint32_t t, int64_t& val) {
    switch (t) {
        case 0: { uint8_t v = 0; if (!read_pod(in, v)) return false; val = v; return true; }
        case 1: { int8_t v = 0; if (!read_pod(in, v)) return false; val = v; return true; }
        case 2: { uint16_t v = 0; if (!read_pod(in, v)) return false; val = v; return true; }
        case 3: { int16_t v = 0; if (!read_pod(in, v)) return false; val = v; return true; }
        case 4: { uint32_t v = 0; if (!read_pod(in, v)) return false; val = v; return true; }
        case 5: { int32_t v = 0; if (!read_pod(in, v)) return false; val = v; return true; }
        case 10: { uint64_t v = 0; if (!read_pod(in, v)) return false; val = static_cast<int64_t>(v); return true; }
        case 11: { int64_t v = 0; if (!read_pod(in, v)) return false; val = v; return true; }
        default: return false;
    }
}

bool skip_gguf_value(std::istream& in, uint32_t t, int depth = 0) {
    if (depth > 4) return false;
    if (const size_t sz = gguf_scalar_size(t); sz > 0) {
        in.seekg(static_cast<std::streamoff>(sz), std::ios::cur);
        return static_cast<bool>(in);
    }
    if (t == 8) {  // STRING
        uint64_t len = 0;
        if (!read_pod(in, len) || len > (1ull << 30)) return false;
        in.seekg(static_cast<std::streamoff>(len), std::ios::cur);
        return static_cast<bool>(in);
    }
    if (t == 9) {  // ARRAY
        uint32_t elem_t = 0;
        uint64_t count = 0;
        if (!read_pod(in, elem_t) || !read_pod(in, count)) return false;
        if (const size_t sz = gguf_scalar_size(elem_t); sz > 0) {
            in.seekg(static_cast<std::streamoff>(count * sz), std::ios::cur);
            return static_cast<bool>(in);
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!skip_gguf_value(in, elem_t, depth + 1)) return false;
        }
        return true;
    }
    return false;
}

ModelDetection inspect_gguf(const fs::path& p) {
    ModelDetection d;
    d.source_path = p.string();
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        d.error = "cannot open GGUF file: " + p.string();
        return d;
    }
    char magic[4] = {};
    if (!in.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        d.error = "not a GGUF file (bad magic): " + p.string();
        return d;
    }
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!read_pod(in, version) || !read_pod(in, n_tensors) || !read_pod(in, n_kv)) {
        d.error = "truncated GGUF header: " + p.string();
        return d;
    }
    if (version < 2 || version > 3) {
        d.error = "unsupported GGUF version " + std::to_string(version) + " in " + p.string();
        return d;
    }
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!read_gguf_string(in, key) || !read_pod(in, vt)) {
            d.error = "malformed GGUF metadata entry in " + p.string();
            return d;
        }
        if (key == "general.architecture" && vt == 8) {
            if (!read_gguf_string(in, d.architecture)) {
                d.error = "malformed general.architecture in " + p.string();
                return d;
            }
            continue;
        }
        int64_t iv = 0;
        if (ends_with(key, ".embedding_length") && read_gguf_int(in, vt, iv)) {
            d.n_embd = iv;
        } else if (ends_with(key, ".block_count") && read_gguf_int(in, vt, iv)) {
            d.block_count = iv;
        } else if (ends_with(key, ".expert_count") && read_gguf_int(in, vt, iv)) {
            d.n_expert = iv;
        } else if (ends_with(key, ".attention.head_count") && read_gguf_int(in, vt, iv)) {
            d.n_head = iv;
        } else if (ends_with(key, ".nextn_predict_layers") && read_gguf_int(in, vt, iv)) {
            d.nextn_layers = iv;
        } else {
            if (!skip_gguf_value(in, vt)) {
                d.error = "failed to skip GGUF key '" + key + "' in " + p.string();
                return d;
            }
        }
    }
    d.trunk_layers = (d.nextn_layers > 0 && d.block_count > d.nextn_layers)
                         ? (d.block_count - d.nextn_layers)
                         : d.block_count;
    d.family = classify_geometry(d.n_embd, d.trunk_layers, d.block_count, d.n_expert);
    if (d.family == ModelFamily::Unknown) {
        std::ostringstream oss;
        oss << "unsupported GGUF model geometry in " << p.string()
            << " (arch=" << (d.architecture.empty() ? "?" : d.architecture)
            << ", n_embd=" << d.n_embd
            << ", block_count=" << d.block_count
            << ", nextn=" << d.nextn_layers
            << ", n_expert=" << d.n_expert
            << "; supported: flash_next [2560,48,512] and q4_lite [2048,40,256])";
        d.error = oss.str();
    }
    return d;
}

ModelDetection inspect_pack_dir(const fs::path& dir) {
    ModelDetection d;
    d.architecture = "pack";
    const fs::path idx = dir / "index.txt";
    const fs::path ne = dir / "native_experts.txt";
    if (fs::is_regular_file(ne)) {
        d.source_path = ne.string();
        std::ifstream in(ne);
        std::string line;
        int64_t max_layer = -1;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            if (line[0] == '#') {
                const size_t pos = line.find("n_expert ");
                if (pos != std::string::npos) {
                    d.n_expert = std::strtoll(line.c_str() + pos + 9, nullptr, 10);
                }
                continue;
            }
            char* endp = nullptr;
            const long long lay = std::strtoll(line.c_str(), &endp, 10);
            if (endp != line.c_str() && lay > max_layer) max_layer = lay;
        }
        if (max_layer >= 0) {
            d.block_count = max_layer + 1;
            d.trunk_layers = d.block_count;
        }
    }
    if (fs::is_regular_file(idx)) {
        if (d.source_path.empty()) d.source_path = idx.string();
        std::ifstream in(idx);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string name;
            iss >> name;
            // Format: name kind ... ne0 ne1 (fields 7 and 8 after name: 6 ints then ne0 ne1)
            // blk.0.ffn_gate_inp.weight 0 4 off sz off2 sz2 <n_embd> <n_expert> ...
            if (name == "blk.0.ffn_gate_inp.weight" || name == "blk.0.ffn_gate_inp_shexp.weight") {
                int64_t f1 = 0, f2 = 0, f3 = 0, f4 = 0, f5 = 0, f6 = 0, ne0 = 0, ne1 = 0;
                if (iss >> f1 >> f2 >> f3 >> f4 >> f5 >> f6 >> ne0 >> ne1) {
                    if (ne0 > 0) d.n_embd = ne0;
                    if (name == "blk.0.ffn_gate_inp.weight" && ne1 > 0 && d.n_expert == 0) d.n_expert = ne1;
                }
            }
            if (name.rfind("blk.", 0) == 0) {
                char* endp = nullptr;
                const long long lay = std::strtoll(name.c_str() + 4, &endp, 10);
                if (endp != name.c_str() + 4 && lay + 1 > d.block_count) {
                    d.block_count = lay + 1;
                    d.trunk_layers = d.block_count;
                }
            }
        }
    }
    d.family = classify_geometry(d.n_embd, d.trunk_layers, d.block_count, d.n_expert);
    if (d.family == ModelFamily::Unknown) {
        std::ostringstream oss;
        oss << "could not determine supported geometry from pack directory " << dir.string()
            << " (n_embd=" << d.n_embd << ", layers=" << d.trunk_layers << ", n_expert=" << d.n_expert << ")";
        d.error = oss.str();
    } else {
        d.resolved_pack = dir.string();
    }
    return d;
}

std::string find_shard(const fs::path& dir, const std::string& suffix) {
    if (!fs::is_directory(dir)) return {};
    std::vector<fs::path> matches;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (!e.is_regular_file(ec)) continue;
        const std::string fn = e.path().filename().string();
        if (ends_with_ci(fn, suffix)) matches.push_back(e.path());
    }
    std::sort(matches.begin(), matches.end());
    return matches.empty() ? std::string{} : matches.front().string();
}

void resolve_qwen4_companions(const fs::path& input, ModelDetection& d) {
    const fs::path base = fs::is_directory(input) ? input : input.parent_path();
    std::vector<fs::path> roots = {base, base / "strata-v0229"};
    if (base.has_parent_path()) roots.push_back(base.parent_path());
    for (const auto& r : roots) {
        if (d.resolved_pack.empty() && fs::is_regular_file(r / "pack/index.txt"))
            d.resolved_pack = (r / "pack").string();
        if (d.resolved_pack.empty() && fs::is_regular_file(r / "index.txt"))
            d.resolved_pack = r.string();
        if (d.resolved_native.empty() && fs::is_regular_file(r / "trunk40.gguf"))
            d.resolved_native = (r / "trunk40.gguf").string();
        if (d.resolved_ple.empty()) {
            std::string s2 = find_shard(r, "-00002-of-00002.gguf");
            if (!s2.empty()) d.resolved_ple = s2;
        }
    }
    if (d.resolved_native.empty() && fs::is_regular_file(input) && ends_with_ci(input.string(), ".gguf"))
        d.resolved_native = input.string();
}

void resolve_flash_next_companions(const fs::path& input, ModelDetection& d) {
    auto check_pack_dir = [&](const fs::path& cand) {
        std::error_code ec;
        if (d.resolved_pack.empty() && fs::is_regular_file(cand / "index.txt", ec))
            d.resolved_pack = cand.string();
    };
    if (fs::is_regular_file(input) && ends_with_ci(input.string(), ".gguf")) {
        d.resolved_native = input.string();
        const fs::path dir = input.parent_path();
        check_pack_dir(dir / "pack");
        if (dir.has_parent_path()) {
            const fs::path model_dir = dir.parent_path();
            check_pack_dir(model_dir / "pack");
            if (model_dir.has_parent_path() && model_dir.parent_path().has_parent_path()) {
                // Standard layout: <share>/models/<slug>/<QUANT>/<file>.gguf -> <share>/packs/<slug>
                const fs::path share_root = model_dir.parent_path().parent_path();
                check_pack_dir(share_root / "packs" / model_dir.filename());
            }
        }
    } else if (fs::is_directory(input)) {
        check_pack_dir(input);
        check_pack_dir(input / "pack");
        if (input.has_parent_path() && input.parent_path().has_parent_path()) {
            check_pack_dir(input.parent_path().parent_path() / "packs" / input.filename());
        }
        if (d.resolved_native.empty()) {
            std::string g = find_shard(input, "-00001-of-00002.gguf");
            if (g.empty()) g = find_shard(input / "IQ3_S", "-00001-of-00002.gguf");
            if (g.empty()) g = find_shard(input / "Q2_0", "-00001-of-00002.gguf");
            if (g.empty()) g = find_shard(input, ".gguf");
            if (!g.empty()) d.resolved_native = g;
        }
    }
}

}  // namespace

ModelDetection detect_model_path(const std::string& raw_path) {
    ModelDetection d;
    if (raw_path.empty()) {
        d.error = "empty model path";
        return d;
    }
    std::error_code ec;
    const fs::path p = fs::path(raw_path);
    if (!fs::exists(p, ec)) {
        d.error = "model path does not exist: " + raw_path;
        return d;
    }
    if (fs::is_regular_file(p, ec)) {
        d = inspect_gguf(p);
    } else if (fs::is_directory(p, ec)) {
        if (fs::is_regular_file(p / "trunk40.gguf", ec)) {
            d = inspect_gguf(p / "trunk40.gguf");
        } else if (fs::is_regular_file(p / "strata-v0229/trunk40.gguf", ec)) {
            d = inspect_gguf(p / "strata-v0229/trunk40.gguf");
        } else if (fs::is_regular_file(p / "native_experts.txt", ec) || fs::is_regular_file(p / "index.txt", ec)) {
            d = inspect_pack_dir(p);
        } else if (fs::is_regular_file(p / "pack/native_experts.txt", ec) || fs::is_regular_file(p / "pack/index.txt", ec)) {
            d = inspect_pack_dir(p / "pack");
        } else {
            std::string gguf = find_shard(p, "-00001-of-00002.gguf");
            if (gguf.empty()) gguf = find_shard(p / "IQ3_S", "-00001-of-00002.gguf");
            if (gguf.empty()) gguf = find_shard(p / "Q2_0", "-00001-of-00002.gguf");
            if (gguf.empty()) gguf = find_shard(p, ".gguf");
            if (gguf.empty()) {
                d.error = "no GGUF or Strata pack found in directory: " + raw_path;
                return d;
            }
            d = inspect_gguf(gguf);
        }
    } else {
        d.error = "model path is neither a file nor a directory: " + raw_path;
        return d;
    }
    if (d.family == ModelFamily::Qwen4Lite) resolve_qwen4_companions(p, d);
    else if (d.family == ModelFamily::FlashNext) resolve_flash_next_companions(p, d);
    return d;
}

UnifiedCliPlan plan_unified_cli(int argc, char** argv) {
    UnifiedCliPlan plan;
    if (argc > 0) plan.forward_args.emplace_back(argv[0]);

    std::string explicit_model;
    std::string native_arg;
    std::string dense_gguf_arg;
    std::string pack_arg;
    std::string ple_arg;
    std::string positional_model;
    int positional_idx = -1;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--detect-only" || a == "--print-geometry") {
            plan.detect_only = true;
            continue;
        }
        if (a == "--help" || a == "-h") {
            plan.show_help = true;
            return plan;
        }
        if ((a == "--version" || a == "-V") && argc <= 3) {
            plan.show_version = true;
            return plan;
        }
        if (a == "--model") {
            if (i + 1 >= argc) {
                plan.error = "--model requires a path";
                return plan;
            }
            explicit_model = argv[++i];
            continue;
        }
        if (a.rfind("--model=", 0) == 0) {
            explicit_model = a.substr(8);
            continue;
        }
        if (a == "--native" && i + 1 < argc) {
            native_arg = argv[i + 1];
            plan.forward_args.push_back(a);
            plan.forward_args.emplace_back(argv[++i]);
            continue;
        }
        if (a == "--native-dense-gguf" && i + 1 < argc) {
            dense_gguf_arg = argv[i + 1];
            plan.forward_args.push_back(a);
            plan.forward_args.emplace_back(argv[++i]);
            continue;
        }
        if (a == "--pack" && i + 1 < argc) {
            pack_arg = argv[i + 1];
            plan.forward_args.push_back(a);
            plan.forward_args.emplace_back(argv[++i]);
            continue;
        }
        if (a == "--ple-gguf" && i + 1 < argc) {
            ple_arg = argv[i + 1];
            plan.forward_args.push_back(a);
            plan.forward_args.emplace_back(argv[++i]);
            continue;
        }
        if (i == 1 && !a.empty() && a[0] != '-' && explicit_model.empty()) {
            std::error_code ec;
            if (fs::exists(a, ec)) {
                positional_model = a;
                positional_idx = static_cast<int>(plan.forward_args.size());
                continue;
            }
        }
        plan.forward_args.push_back(a);
    }

    // Priority: --model > --native > --native-dense-gguf > --pack > positional path.
    if (!explicit_model.empty()) plan.model_arg = explicit_model;
    else if (!native_arg.empty()) plan.model_arg = native_arg;
    else if (!dense_gguf_arg.empty()) plan.model_arg = dense_gguf_arg;
    else if (!pack_arg.empty()) plan.model_arg = pack_arg;
    else if (!positional_model.empty()) plan.model_arg = positional_model;
    else {
        plan.error = "no model file supplied; pass --model <gguf-or-dir>, --native <gguf>, or --pack <dir>";
        return plan;
    }

    (void) positional_idx;
    plan.detection = detect_model_path(plan.model_arg);
    if (!plan.detection.ok()) {
        plan.error = plan.detection.error;
        return plan;
    }

    // Populate missing native/pack/ple flags when launched with --model <path> or positional path.
    const bool from_model_flag = !explicit_model.empty() || !positional_model.empty();
    if (from_model_flag) {
        if (pack_arg.empty() && !plan.detection.resolved_pack.empty()) {
            plan.forward_args.emplace_back("--pack");
            plan.forward_args.push_back(plan.detection.resolved_pack);
        }
        if (native_arg.empty() && !plan.detection.resolved_native.empty()) {
            plan.forward_args.emplace_back("--native");
            plan.forward_args.push_back(plan.detection.resolved_native);
        }
        if (plan.detection.family == ModelFamily::Qwen4Lite) {
            if (dense_gguf_arg.empty() && !plan.detection.resolved_native.empty()) {
                plan.forward_args.emplace_back("--native-dense-gguf");
                plan.forward_args.push_back(plan.detection.resolved_native);
            }
            if (ple_arg.empty() && !plan.detection.resolved_ple.empty()) {
                plan.forward_args.emplace_back("--ple-gguf");
                plan.forward_args.push_back(plan.detection.resolved_ple);
            }
        }
    }
    return plan;
}

}  // namespace strata::unified
