#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yayoi
# SPDX-License-Identifier: MIT
"""Prepare and launch the pinned upstream Qwen4 GGUF route on this PC."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ASSETS = (
    ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144,
     "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"),
    ("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11520258240,
     "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
)
MODEL = "UD-Q4_K_XL"
PORT = 18084
CONTEXT = 2048
PREPARED = ("trunk40.gguf", "expert-profile.bin", "pack/dense.bin", "pack/index.txt",
            "pack/native_experts.txt", "pack/tokenizer/vocab.json")


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_shards(assets: Path) -> tuple[Path, Path]:
    paths = []
    for name, size, digest in ASSETS:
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


def prepare(terminal: Path, assets: Path, shard1: Path, qwen4, recipe: str) -> None:
    root = assets / "strata-v0229"
    if root.exists():
        check_prepared(root, recipe)
        return
    if shutil.disk_usage(assets).free < 30_000_000_000:
        raise ValueError("30 GB free space is required for the trunk view and pack")
    # Keep pack's absolute source paths stable. Publish readiness last.
    root.mkdir()
    try:
        subprocess.run([sys.executable, "-B", "tools/qwen4_split_gguf.py", "--gguf", str(shard1),
                        "--out", str(root / "trunk40.gguf")], cwd=terminal, check=True, timeout=900)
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


def main(action: str, src: Path, state: Path, assets: Path) -> None:
    terminal = src / "terminal"
    sys.path.insert(0, str(terminal))
    from strata_control import qwen4_family as qwen4

    shard1, shard2 = check_shards(assets)
    recipe = sha(Path(__file__))
    if action == "prepare":
        prepare(terminal, assets, shard1, qwen4, recipe)
        return

    root = assets / "strata-v0229"
    check_prepared(root, recipe)
    exe = state / "build/strata"
    args = qwen4.gguf_engine_args(root / "trunk40.gguf", shard2, pack=root / "pack",
                                 profile=root / "expert-profile.bin", ctx=CONTEXT, kv="int8", backend="sycl")
    # The native GGUF worker requires a verify window >=2. Disable the
    # suffix proposal source as well as leaving out both learned drafters.
    args += ["--suffix-draft", "0"]
    args[args.index("--prefill") + 1] = "512"
    args[args.index("--vram-reserve-mib") + 1] = "1024"
    cfg = {"exe": str(exe), "args": args, "cwd": str(terminal),
           "tokenizer": str(root / "pack/tokenizer"), "model_name": qwen4.model_key(MODEL),
           "arch": qwen4.ARCH, "backend": "sycl", "drafting": "off", "port": PORT,
           "log": "/dev/stderr",
           **qwen4.effort_keys("low")}
    config = state / "serve.json"
    config.write_text(json.dumps(cfg, indent=2) + "\n")
    # The fork lock governs our processes. Never ask the upstream server
    # to terminate processes found in shared Strata state.
    os.environ["STRATA_KEEP_LEFTOVERS"] = "1"
    os.chdir(terminal)
    os.execv(sys.executable, [sys.executable, "-B", str(src / "engine/sycl/serve/server_intel.py"),
                             "--engine", "strata", "--config", str(config), "--host", "127.0.0.1",
                             "--port", str(PORT), "--offline"])


if __name__ == "__main__":
    action, *paths = sys.argv[1:]
    try:
        main(action, *map(Path, paths))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Qwen4 Arc: {exc}")
