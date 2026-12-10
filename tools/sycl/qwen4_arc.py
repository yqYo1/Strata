#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yayoi
# SPDX-License-Identifier: MIT
"""Prepare and launch the pinned upstream Qwen4 GGUF route on this PC."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile


STOCK_SHARDS = (
    ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144,
     "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"),
    ("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11520258240,
     "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
)
UNBOUND_SHARDS = (
    ("Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf", 23221838560,
     "fe484b6fa33a1e400ad4fc07b7c997a666137cb023dbd02de165f931754f625d"),
    ("Qwen4-35B-A3B-Unbound-Q4_K_M-00002-of-00002.gguf", 14080315584,
     "4efe6316660dd33f098820555c7f94b5c4d8c895421185b228314be08c8fd651"),
)
SHARDS = {"unsloth": STOCK_SHARDS, "unbound": UNBOUND_SHARDS}
DIRECTORY = {"unsloth": "UD-Q4_K_XL", "unbound": "Unbound-Q4_K_M"}
MODEL_IDS = {"unsloth": "qwen4-35b-a3b-ud-q4_k_xl", "unbound": "qwen4-35b-a3b-unbound-q4_k_m"}
# The trunk/pack commands and inputs have not changed for this receipt.
STOCK_PREPARE_RECIPE = "04689b1a83b1e1a7aa8bc2efc82089abe54bd3664195ef6d8b26518353e79d79"
PORT = 18084
CONTEXT = 2048
MAX_CONTEXT = 1048576
PREFILL_CHUNKS = (512, 1024, 2048, 4096, 8192)
KV_CHOICES = ("int8", "k8v4", "q4_0", "fp16", "nvfp4")
ENGINES = ("v0229", "0178", "0178-opt")
PREPARED = ("trunk40.gguf", "expert-profile.bin", "pack/dense.bin", "pack/index.txt",
            "pack/native_experts.txt", "pack/tokenizer/vocab.json")


def infer_engine(state: Path, explicit: str | None) -> str:
    if explicit is not None:
        return explicit
    name = state.name
    if name.endswith("-0178-opt"):
        return "0178-opt"
    if name.endswith("-0178"):
        return "0178"
    return "v0229"


def fast_prefill_chunk(mtp: bool, engram: str) -> int:
    return 8192 if not mtp and engram == "ssd" else 4096


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_shards(assets: Path, model: str) -> tuple[Path, Path]:
    paths = []
    for name, size, digest in SHARDS[model]:
        p = assets / name
        if not p.is_file() or p.stat().st_size != size:
            raise ValueError(f"missing or incomplete model shard: {p}")
        if sha(p) != digest:
            raise ValueError(f"unexpected model bytes: {p}")
        paths.append(p)
    return tuple(paths)


def prepared_hashes(root: Path) -> dict[str, str]:
    pack = root / "pack"
    rels = set(PREPARED)
    rels.update(f.relative_to(root).as_posix() for f in pack.rglob("*") if f.is_file())
    return {p: sha(root / p) for p in sorted(rels)}


def prepare(terminal: Path, assets: Path, shard1: Path, qwen4, recipe: str, converter: Path | None) -> None:
    root = assets / "strata-v0229"
    if root.exists():
        check_prepared(root, recipe)
        return
    if shutil.disk_usage(assets).free < 30_000_000_000:
        raise ValueError("30 GB free space is required for the trunk view and pack")
    # Keep pack's absolute source paths stable. Publish readiness last.
    root.mkdir()
    try:
        trunk = str(root / "trunk40.gguf")
        split = [sys.executable, "-B", "tools/qwen4_split_gguf.py", "--gguf", str(shard1), "--out", trunk]
        if converter:
            split = [sys.executable, "-B", str(converter), str(terminal), str(shard1), trunk]
        subprocess.run(split, cwd=terminal, check=True, timeout=900)
        subprocess.run([sys.executable, "-B", "tools/iq_pack.py", "--gguf", str(root / "trunk40.gguf"),
                        "--out", str(root / "pack"), "--compat-bf16"], cwd=terminal, check=True, timeout=900)
        qwen4.write_uniform_profile(root / "expert-profile.bin", backend="sycl")
        receipt = {"recipe": recipe, "sha256": prepared_hashes(root)}
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as f:
            json.dump(receipt, f, indent=2)
        Path(f.name).replace(root / "ready.json")
    except BaseException:
        # This invocation created root. Keep the original shards and never
        # leave a partial prepared directory eligible for launch.
        shutil.rmtree(root)
        raise


def check_prepared(root: Path, recipe: str) -> None:
    if not (root / "ready.json").is_file():
        raise ValueError(f"no completed preparation receipt under {root}")
    receipt = json.loads((root / "ready.json").read_text())
    if receipt.get("recipe") != recipe or receipt.get("sha256") != prepared_hashes(root):
        raise ValueError(f"prepared files or recipe changed under {root}")

MTP_FILES = ("dense.bin", "dense.txt", "experts.bin", "experts.txt")


def mtp_receipt(root: Path, model: str, terminal: Path) -> dict:
    tool = terminal / "tools/qwen4_mtp_rt.py"
    return {"source": SHARDS[model][0][2], "tool": sha(tool), "experts": "native",
            "sha256": {name: sha(root / name) for name in MTP_FILES}}


def check_mtp(root: Path, model: str, terminal: Path) -> None:
    ready = root / "ready.json"
    if not ready.is_file():
        raise ValueError(f"MTP is not prepared under {root}; run prepare with --mtp")
    if json.loads(ready.read_text()) != mtp_receipt(root, model, terminal):
        raise ValueError(f"MTP files or inputs changed under {root}")


def prepare_mtp(root: Path, model: str, terminal: Path, shard1: Path) -> None:
    if root.exists():
        check_mtp(root, model, terminal)
        return
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".mtp-") as tmp:
        packed = Path(tmp) / "runtime"
        subprocess.run([sys.executable, "-B", "tools/qwen4_mtp_rt.py", "--gguf", str(shard1),
                        "--out", str(packed), "--experts", "native"],
                       cwd=terminal, check=True, timeout=900)
        (packed / "ready.json").write_text(json.dumps(mtp_receipt(packed, model, terminal), indent=2))
        packed.rename(root)


def check_ram(shard: Path) -> None:
    need = shard.stat().st_size
    _, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if hard != resource.RLIM_INFINITY and hard < need:
        raise ValueError(f"Engram RAM needs a memlock limit of at least {need} bytes; use --engram ssd")
    with Path("/proc/meminfo").open() as f:
        available = next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:"))
    if available < need + (32 << 30):
        raise ValueError("Engram RAM needs room for the table plus 32 GiB for model and system; use --engram ssd")


def set_or_append_flag(args: list[str], flag: str, value: str) -> None:
    if flag in args:
        args[args.index(flag) + 1] = value
    else:
        args += [flag, value]


def main(opt) -> None:
    action, src, state = opt.action, opt.src, opt.state
    engine = infer_engine(state, opt.engine)
    assets = opt.assets / DIRECTORY[opt.model]
    terminal = src / "terminal"
    sys.path.insert(0, str(terminal))
    from strata_control import qwen4_family as qwen4

    shard1, shard2 = check_shards(assets, opt.model)
    converter = Path(__file__).with_name("qwen4_unbound_trunk.py") if opt.model == "unbound" else None
    recipe = STOCK_PREPARE_RECIPE if converter is None else "qwen4-trunk-pack-v2:" + sha(converter)
    root = assets / "strata-v0229"
    mtp = assets / "mtp-v0229"
    if action == "prepare":
        prepare(terminal, assets, shard1, qwen4, recipe, converter)
        if opt.mtp:
            prepare_mtp(mtp, opt.model, terminal, shard1)
        return

    if opt.kv == "nvfp4" and engine != "0178-opt":
        raise ValueError(f"--kv nvfp4 is only supported on --engine 0178-opt (not {engine})")
    if opt.kv_resident is not None and opt.kv_resident < 0:
        raise ValueError("--kv-resident must be >= 0")

    effective_kv = opt.kv
    if effective_kv is None:
        effective_kv = "nvfp4" if (engine == "0178-opt" and opt.context > 262144) else "int8"

    effective_kv_resident = opt.kv_resident
    if effective_kv_resident is None and engine == "0178-opt" and opt.context > 262144:
        # 20,480 resident cells in NVFP4 occupy ~112.5 MiB across 10 QSA layers.
        effective_kv_resident = 20480

    check_prepared(root, recipe)
    if opt.mtp:
        check_mtp(mtp, opt.model, terminal)
    if opt.engram == "ram":
        check_ram(shard2)
    exe = state / "build/strata"
    if opt.profile == "calibrated":
        profile = terminal / "data/qwen4_strp_ranks.bin"
        if not profile.is_file():
            raise ValueError(f"calibrated profile not found: {profile}")
    elif opt.profile_path is not None:
        profile = opt.profile_path
        if not profile.is_file():
            raise ValueError(f"expert profile not found: {profile}")
    else:
        profile = root / "expert-profile.bin"
    spec_k = opt.spec if opt.spec is not None else 3
    qwen4_kv = "int8" if effective_kv == "nvfp4" else effective_kv
    args = qwen4.gguf_engine_args(root / "trunk40.gguf", shard2, pack=root / "pack",
                                 profile=profile, ctx=opt.context, kv=qwen4_kv, backend="sycl",
                                 mtp_rt=mtp if opt.mtp else None, spec_k=spec_k)
    set_or_append_flag(args, "--kv", effective_kv)
    if effective_kv_resident is not None:
        set_or_append_flag(args, "--kv-resident", str(effective_kv_resident))
    if not opt.mtp and opt.spec is not None:
        args[args.index("--spec") + 1] = str(opt.spec)
    # The native GGUF worker requires a verify window >=2. Keep suffix drafting explicit.
    args += ["--suffix-draft", str(opt.suffix_draft), "--ple-io", {"ram": "ram", "ssd": "direct"}[opt.engram]]
    if opt.spec_min_p is not None:
        set_or_append_flag(args, "--spec-min-p", str(opt.spec_min_p))
    if opt.mtp and opt.mtp_q4 != "off":
        args += ["--mtp-q4", opt.mtp_q4]
    if opt.mtp and opt.mtp_hnorm != "pooled":
        args += ["--mtp-hnorm", opt.mtp_hnorm]
    if opt.mtp and opt.mtp_draft_vocab != "none":
        dv = terminal / "data" / {"multilingual": "draft_vocab.bin", "en": "draft_vocab_en.bin"}[opt.mtp_draft_vocab]
        if not dv.is_file():
            raise ValueError(f"draft vocab not found: {dv}")
        args += ["--mtp-draft-vocab", str(dv)]
    if os.getenv("STRATA_QWEN4_BENCH_FRESH") == "1":
        args += ["--prompt-cache", "0", "--conversation-cache-mib", "0"]
    args[args.index("--prefill") + 1] = str(opt.prefill_chunk)
    args[args.index("--vram-reserve-mib") + 1] = str(opt.vram_reserve_mib)
    cfg = {"exe": str(exe), "args": args, "cwd": str(terminal),
           "tokenizer": str(root / "pack/tokenizer"), "model_name": MODEL_IDS[opt.model],
           "arch": qwen4.ARCH, "backend": "sycl", "drafting": "manual" if opt.mtp else "off", "port": PORT,
           "log": "/dev/stderr",
           **qwen4.effort_keys("low")}
    user_args = []
    if opt.prefill_chunk >= 4096 or opt.vram_reserve_mib != 1024:
        # Keep the safety margin when the upstream server fits a large chunk.
        user_args += ["--vram-reserve-mib", str(opt.vram_reserve_mib)]
    if opt.spec is not None:
        user_args += ["--spec", str(opt.spec)]
    if user_args:
        cfg["user_args"] = user_args
    config = state / "serve.json"
    config.write_text(json.dumps(cfg, indent=2) + "\n")
    # The fork lock governs our processes. Never ask the upstream server
    # to terminate processes found in shared Strata state.
    os.environ["STRATA_KEEP_LEFTOVERS"] = "1"
    if opt.prefill_chunk > 512 and "STRATA_COPY_ENGINE" not in os.environ:
        # Larger prompt loans were qualified with the portable copy queue.
        os.environ["STRATA_COPY_ENGINE"] = "0"
    if opt.layer_major is True:
        os.environ["STRATA_QWEN4_LAYER_MAJOR"] = "1"
    elif opt.layer_major is False:
        os.environ["STRATA_QWEN4_LAYER_MAJOR"] = "0"
    if engine == "0178-opt" and opt.context > 262144:
        os.environ.setdefault("STRATA_ROPE_TABLE", "1")
    os.chdir(terminal)
    server_argv = [str(src / "engine/sycl/serve/server_intel.py"),
                   "--engine", "strata", "--config", str(config), "--host", "127.0.0.1",
                   "--port", str(PORT), "--offline"]
    if opt.mtp:
        # Upstream 0.1.78 strips explicit --mtp on partial-VRAM Arc cards for named
        # Qwen4 builds (sycl_drafter_cfg). Keep explicit --mtp active on Linux Arc
        # without modifying the upstream checkout.
        import importlib.util
        sys.argv = server_argv
        sys.path.insert(0, str(src / "engine/sycl/serve"))
        spec = importlib.util.spec_from_file_location("server_intel", server_argv[0])
        si = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(si)
        try:
            from serve import qwen4_kind as qk
            if hasattr(qk, "sycl_drafter_cfg"):
                qk.sycl_drafter_cfg = lambda c, *a, **kw: c
        except ImportError:
            pass
        si.install_two_card_spec()
        si.install_xe_reader()
        si.install_shared_embeddings()
        si.install_narrator()
        si.install_switcher(server_argv[1:])
        si.install_logprobs()
        sys.exit(si.S.main())
    os.execv(sys.executable, [sys.executable, "-B", *server_argv])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "serve"))
    for name in ("src", "state", "assets"):
        parser.add_argument(name, type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--engine", choices=ENGINES, default=None)
    parser.add_argument("--model", choices=SHARDS, default="unsloth")
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--engram", choices=("ssd", "ram"), default="ssd")
    parser.add_argument("--context", type=int)
    parser.add_argument("--profile", choices=("uniform", "calibrated"), default="uniform")
    parser.add_argument("--profile-path", type=Path, default=None)
    parser.add_argument("--kv", choices=KV_CHOICES, default=None)
    parser.add_argument("--kv-resident", type=int, default=None)
    lm_group = parser.add_mutually_exclusive_group()
    lm_group.add_argument("--layer-major", dest="layer_major", action="store_true", default=None,
                          help="enable Qwen4 Layer-Major prefill (STRATA_QWEN4_LAYER_MAJOR=1)")
    lm_group.add_argument("--no-layer-major", dest="layer_major", action="store_false",
                          help="disable Qwen4 Layer-Major prefill (STRATA_QWEN4_LAYER_MAJOR=0)")
    parser.add_argument("--spec", type=int, default=None)
    parser.add_argument("--spec-min-p", type=float, default=None)
    parser.add_argument("--suffix-draft", type=int, choices=(0, 1), default=0)
    parser.add_argument("--mtp-q4", choices=("off", "proj", "head", "all"), default="off")
    parser.add_argument("--mtp-hnorm", choices=("pooled", "stream"), default="pooled")
    parser.add_argument("--mtp-draft-vocab", choices=("none", "multilingual", "en"), default="none")
    parser.add_argument("--vram-reserve-mib", type=int, default=1024)
    prefill = parser.add_mutually_exclusive_group()
    prefill.add_argument("--prefill-chunk", type=int, choices=PREFILL_CHUNKS, default=512,
                         help="maximum prompt chunk in tokens")
    prefill.add_argument("--fast-prefill", action="store_true",
                         help="use the 65,536-context long-input profile")
    opt = parser.parse_args()
    if opt.fast_prefill:
        if opt.context not in (None, 65536):
            parser.error("--fast-prefill selects a 65,536-token context")
        opt.context = 65536
        opt.prefill_chunk = fast_prefill_chunk(opt.mtp, opt.engram)
    elif opt.context is None:
        opt.context = CONTEXT
    if not CONTEXT <= opt.context <= MAX_CONTEXT:
        parser.error(f"--context must be between {CONTEXT} and {MAX_CONTEXT}")
    if opt.action == "prepare" and (opt.context != CONTEXT or opt.engram != "ssd" or opt.prefill_chunk != 512
                                    or opt.fast_prefill or opt.kv is not None or opt.kv_resident is not None
                                    or opt.layer_major is not None):
        parser.error("--engram, --context, --kv, --kv-resident, --layer-major and the prefill options are serve options")
    try:
        main(opt)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Qwen4 Arc: {exc}")
