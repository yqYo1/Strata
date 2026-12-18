#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 yayoi
# SPDX-License-Identifier: MIT
"""Prepare and launch the pinned upstream Qwen4 GGUF route on this PC."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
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


@dataclass(frozen=True)
class ServeDefaults:
    kv: str
    kv_resident: int | None
    prefill_chunk: int
    vram_reserve_mib: int
    layer_major: bool | None
    profile: str
    spec: int | None
    mtp_q4: str
    mtp_hnorm: str
    rope_table: bool


def infer_engine(state: Path, explicit: str | None) -> str:
    if explicit is not None:
        return explicit
    name = state.name
    if name.endswith(("-0178-opt", "-0178-opt-dflash2", "-0178-opt-panel")):
        return "0178-opt"
    if name.endswith("-0178"):
        return "0178"
    return "v0229"


def fast_prefill_chunk(mtp: bool, engram: str) -> int:
    return 8192 if not mtp and engram == "ssd" else 4096


def resolve_serve_defaults(
    *,
    engine: str,
    context: int,
    fast_prefill: bool,
    mtp: bool,
    engram: str,
    kv: str | None,
    kv_resident: int | None,
    prefill_chunk: int | None,
    vram_reserve_mib: int | None,
    layer_major: bool | None,
    profile: str | None,
    spec: int | None,
    mtp_q4: str | None,
    mtp_hnorm: str | None,
) -> ServeDefaults:
    if engine != "0178-opt":
        return ServeDefaults(
            kv=kv if kv is not None else "int8",
            kv_resident=kv_resident,
            prefill_chunk=fast_prefill_chunk(mtp, engram) if fast_prefill else (prefill_chunk if prefill_chunk is not None else 512),
            vram_reserve_mib=vram_reserve_mib if vram_reserve_mib is not None else 1024,
            layer_major=layer_major,
            profile=profile if profile is not None else "uniform",
            spec=spec,
            mtp_q4=mtp_q4 if mtp_q4 is not None else "off",
            mtp_hnorm=mtp_hnorm if mtp_hnorm is not None else "pooled",
            rope_table=False,
        )

    eff_profile = profile if profile is not None else "calibrated"
    eff_spec = spec if spec is not None else (8 if mtp else None)
    eff_mtp_q4 = mtp_q4 if mtp_q4 is not None else ("proj" if mtp else "off")
    eff_mtp_hnorm = mtp_hnorm if mtp_hnorm is not None else ("stream" if mtp else "pooled")

    if context <= 65536:
        eff_kv = kv if kv is not None else "int8"
        eff_kv_resident = kv_resident
        eff_chunk = fast_prefill_chunk(mtp, engram) if fast_prefill else (prefill_chunk if prefill_chunk is not None else 512)
        eff_reserve = vram_reserve_mib if vram_reserve_mib is not None else 1024
        eff_lm = layer_major if layer_major is not None else (True if (fast_prefill or context >= 8192) else None)
        rope_table = False
    elif context <= 262144:
        eff_kv = kv if kv is not None else "nvfp4"
        eff_kv_resident = kv_resident
        eff_chunk = prefill_chunk if prefill_chunk is not None else 4096
        eff_reserve = vram_reserve_mib if vram_reserve_mib is not None else 1024
        eff_lm = layer_major if layer_major is not None else True
        rope_table = False
    else:
        eff_kv = kv if kv is not None else "nvfp4"
        # 20,480 resident cells in NVFP4 occupy ~112.5 MiB across 10 QSA layers.
        eff_kv_resident = kv_resident if kv_resident is not None else 20480
        eff_chunk = prefill_chunk if prefill_chunk is not None else 2048
        eff_reserve = vram_reserve_mib if vram_reserve_mib is not None else 512
        eff_lm = layer_major if layer_major is not None else True
        rope_table = True

    return ServeDefaults(
        kv=eff_kv,
        kv_resident=eff_kv_resident,
        prefill_chunk=eff_chunk,
        vram_reserve_mib=eff_reserve,
        layer_major=eff_lm,
        profile=eff_profile,
        spec=eff_spec,
        mtp_q4=eff_mtp_q4,
        mtp_hnorm=eff_mtp_hnorm,
        rope_table=rope_table,
    )


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_shard(assets: Path, item: tuple[str, int, str]) -> Path:
    name, size, digest = item
    p = assets / name
    if not p.is_file() or p.stat().st_size != size:
        raise ValueError(f"missing or incomplete model shard: {p}")
    if sha(p) != digest:
        raise ValueError(f"unexpected model bytes: {p}")
    return p


def check_shards(assets: Path, model: str) -> tuple[Path, Path]:
    first, second = SHARDS[model]
    return check_shard(assets, first), check_shard(assets, second)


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


def check_launch_assets(assets: Path, model: str, recipe: str, *, parallel: bool) -> tuple[Path, Path]:
    root = assets / "strata-v0229"
    if not parallel:
        paths = check_shards(assets, model)
        check_prepared(root, recipe)
        return paths

    # Independent full-file digests. No cached approval. Close all files
    # and join even on the first failure, before model loading or exec.
    from concurrent.futures import ThreadPoolExecutor
    first, second = SHARDS[model]
    with ThreadPoolExecutor(max_workers=3) as workers:
        one = workers.submit(check_shard, assets, first)
        two = workers.submit(check_shard, assets, second)
        pack = workers.submit(check_prepared, root, recipe)
        paths = one.result(), two.result()
        pack.result()
    return paths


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


def add_draft_options(parser):
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--mtp", action="store_true")
    choice.add_argument("--dflash2", action="store_true", help="use the model-matched Qwen4 block drafter")
    parser.add_argument("--draft-selector", choices=("q4", "bf16"), default=None)
    parser.add_argument("--draft-conf", type=float, default=None)


def check_draft_options(parser, opt):
    if not opt.dflash2:
        if opt.draft_selector is not None or opt.draft_conf is not None:
            parser.error("--draft-selector and --draft-conf require --dflash2")
        return
    if opt.engine != "0178-opt":
        parser.error("--dflash2 requires the optimized Qwen4 Arc engine")
    if (opt.mtp_q4 is not None or opt.mtp_hnorm is not None or opt.mtp_draft_vocab != "none"
            or opt.spec_min_p is not None):
        parser.error("MTP options and --spec-min-p cannot configure the DFlash2 selector")
    if getattr(opt, "action", None) == "prepare" and (opt.spec is not None or opt.draft_conf is not None):
        parser.error("--spec and --draft-conf are serve options")
    if opt.spec is not None and not 2 <= opt.spec <= 8:
        parser.error("DFlash2 requires a verify window of 2 to 8 tokens")
    if opt.draft_conf is not None and not 0 < opt.draft_conf <= 1:
        parser.error("DFlash2 confidence must be greater than zero and at most one")
    if opt.model == "unbound" and opt.kv is None and getattr(opt, "action", None) != "prepare":
        opt.kv = "nvfp4"
    opt.spec = opt.spec or 8
    opt.draft_selector = opt.draft_selector or "q4"
    opt.draft_conf = opt.draft_conf or 0.6


def main(opt) -> None:
    action, src, state = opt.action, opt.src, opt.state
    engine = infer_engine(state, opt.engine)
    assets = opt.assets / DIRECTORY[opt.model]
    terminal = src / "terminal"
    sys.path.insert(0, str(terminal))
    from strata_control import qwen4_family as qwen4

    converter = Path(__file__).with_name("qwen4_unbound_trunk.py") if opt.model == "unbound" else None
    recipe = STOCK_PREPARE_RECIPE if converter is None else "qwen4-trunk-pack-v2:" + sha(converter)
    root = assets / "strata-v0229"
    mtp = assets / "mtp-v0229"
    if action == "prepare":
        shard1, _ = check_shards(assets, opt.model)
        prepare(terminal, assets, shard1, qwen4, recipe, converter)
        if opt.mtp:
            prepare_mtp(mtp, opt.model, terminal, shard1)
        elif opt.dflash2:
            from qwen4_dflash2 import prepare as prepare_draft
            prepare_draft(opt.assets, terminal, opt.draft_selector)
        return

    if opt.kv == "nvfp4" and engine != "0178-opt":
        raise ValueError(f"--kv nvfp4 is only supported on --engine 0178-opt (not {engine})")
    if opt.kv_resident is not None and opt.kv_resident < 0:
        raise ValueError("--kv-resident must be >= 0")

    d = resolve_serve_defaults(
        engine=engine,
        context=opt.context,
        fast_prefill=opt.fast_prefill,
        mtp=opt.mtp,
        engram=opt.engram,
        kv=opt.kv,
        kv_resident=opt.kv_resident,
        prefill_chunk=opt.prefill_chunk,
        vram_reserve_mib=opt.vram_reserve_mib,
        layer_major=opt.layer_major,
        profile=opt.profile,
        spec=opt.spec,
        mtp_q4=opt.mtp_q4,
        mtp_hnorm=opt.mtp_hnorm,
    )

    _, shard2 = check_launch_assets(assets, opt.model, recipe, parallel=opt.model == "unbound")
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
    elif d.profile == "calibrated":
        profile = terminal / "data/qwen4_strp_ranks.bin"
        if not profile.is_file():
            raise ValueError(f"calibrated profile not found: {profile}")
    else:
        profile = root / "expert-profile.bin"
    spec_k = d.spec if d.spec is not None else 3
    qwen4_kv = "int8" if d.kv == "nvfp4" else d.kv
    args = qwen4.gguf_engine_args(root / "trunk40.gguf", shard2, pack=root / "pack",
                                 profile=profile, ctx=opt.context, kv=qwen4_kv, backend="sycl",
                                 mtp_rt=mtp if opt.mtp else None, spec_k=spec_k)
    split_dir = os.environ.get("STRATA_QWEN4_SPLIT_PACK")
    if split_dir:
        overlay = Path(split_dir)
        regular = root / "pack"
        if (engine != "0178-opt" or opt.model != "unbound" or not opt.dflash2 or not d.layer_major
                or not overlay.is_absolute() or overlay.is_symlink()
                or {x.name for x in overlay.iterdir()} != {x.name for x in regular.iterdir()}):
            raise ValueError("invalid Unbound split overlay")
        for f in regular.iterdir():
            entry = overlay / f.name
            if f.name == "native_experts.txt":
                if entry.is_symlink() or sha(entry) != "1ebd4cc89eb906683c910c02c93dcbb99bd647b2abed7a6d0dbf8cc38f559c29":
                    raise ValueError("unexpected mixed expert descriptor")
            elif not entry.is_symlink() or entry.resolve(strict=True) != f.resolve(strict=True):
                raise ValueError("unexpected mixed pack entry")
        set_or_append_flag(args, "--pack", split_dir)
    set_or_append_flag(args, "--kv", d.kv)
    if opt.expert_cache is not None:
        set_or_append_flag(args, "--expert-cache", str(opt.expert_cache))
    if d.kv_resident is not None:
        set_or_append_flag(args, "--kv-resident", str(d.kv_resident))
    if not opt.mtp and d.spec is not None:
        args[args.index("--spec") + 1] = str(d.spec)
    # The native GGUF worker requires a verify window >=2. Keep suffix drafting explicit.
    args += ["--suffix-draft", str(opt.suffix_draft), "--ple-io", {"ram": "ram", "ssd": "direct"}[opt.engram]]
    if opt.dflash2:
        from qwen4_dflash2 import draft_model
        pack = draft_model(opt.assets, opt.draft_selector)
        args += ["--draft", "dflash2", "--draft-model", str(pack), "--draft-tap", "block-input",
                 "--draft-fallback", "none", "--draft-conf", str(opt.draft_conf), "--draft-cap", str(opt.spec)]
    if opt.spec_min_p is not None:
        set_or_append_flag(args, "--spec-min-p", str(opt.spec_min_p))
    if opt.mtp and d.mtp_q4 != "off":
        args += ["--mtp-q4", d.mtp_q4]
    if opt.mtp and d.mtp_hnorm != "pooled":
        args += ["--mtp-hnorm", d.mtp_hnorm]
    if opt.mtp and opt.mtp_draft_vocab != "none":
        dv = terminal / "data" / {"multilingual": "draft_vocab.bin", "en": "draft_vocab_en.bin"}[opt.mtp_draft_vocab]
        if not dv.is_file():
            raise ValueError(f"draft vocab not found: {dv}")
        args += ["--mtp-draft-vocab", str(dv)]
    if opt.check_layout:
        set_or_append_flag(args, "--adapt-every", "0")
        if opt.check_layout != "auto":
            args.append("--prefill-borrow" if opt.check_layout == "borrow" else "--no-prefill-borrow")
    if os.getenv("STRATA_QWEN4_BENCH_FRESH") == "1":
        cap = os.getenv("STRATA_QWEN4_BENCH_SWAPS")
        if cap is not None:
            if cap not in ("64", "96") or not opt.dflash2 or opt.model != "unbound":
                raise ValueError("invalid adaptive exchange trial")
            set_or_append_flag(args, "--adapt-swaps", cap)
        if (("STRATA_Q4_PREFILL_CPU" in os.environ and "STRATA_FOLLOW" in os.environ)
                or os.getenv("STRATA_QWEN4_BENCH_FIXED") == "1"):
            set_or_append_flag(args, "--adapt-every", "0")
        args += ["--prompt-cache", "0", "--conversation-cache-mib", "0"]
    args[args.index("--prefill") + 1] = str(d.prefill_chunk)
    args[args.index("--vram-reserve-mib") + 1] = str(d.vram_reserve_mib)
    cfg = {"exe": str(exe), "args": args, "cwd": str(terminal),
           "tokenizer": str(root / "pack/tokenizer"), "model_name": MODEL_IDS[opt.model],
           "arch": qwen4.ARCH, "backend": "sycl", "drafting": "manual" if opt.mtp or opt.dflash2 else "off", "port": PORT,
           "log": "/dev/stderr",
           **qwen4.effort_keys("low")}
    user_args = []
    if d.prefill_chunk >= 4096 or d.vram_reserve_mib != 1024:
        # Keep the safety margin when the upstream server fits a large chunk.
        user_args += ["--vram-reserve-mib", str(d.vram_reserve_mib)]
    if d.spec is not None:
        user_args += ["--spec", str(d.spec)]
    if user_args:
        cfg["user_args"] = user_args
    if opt.slot_save_path is not None:
        cfg["slot_save_path"] = str(opt.slot_save_path)
    if opt.check_context:
        # Same pinned assets and settings, private worker protocol with no HTTP listener.
        from qwen4_tail_probe import verify_probe
        exe = verify_probe()
        # A snapshot restores session data, not the adaptive expert cache.
        # Keep device residency fixed for bitwise replay across processes.
        set_or_append_flag(args, "--adapt-every", "0")
        args += ["--prompt-cache", "2", "--conversation-cache-mib", "0"]
        os.environ["STRATA_QWEN4_LAYER_MAJOR"] = "1"
        os.environ["STRATA_DF2_RING_LOG"] = "1"
        os.environ["STRATA_DF2_RING_STATS"] = "1"
        os.environ["STRATA_STATE_HASH"] = "1"
        os.environ["STRATA_STATE_HASH_GDN"] = "1"
        if d.rope_table:
            os.environ["STRATA_ROPE_TABLE"] = "1"
        os.chdir(terminal)
        os.execv(exe, [str(exe), "--serve", *args])
    config = state / "serve.json"
    config.write_text(json.dumps(cfg, indent=2) + "\n")
    # The fork lock governs our processes. Never ask the upstream server
    # to terminate processes found in shared Strata state.
    os.environ["STRATA_KEEP_LEFTOVERS"] = "1"
    if d.prefill_chunk > 512 and "STRATA_COPY_ENGINE" not in os.environ:
        # Larger prompt loans were qualified with the portable copy queue.
        os.environ["STRATA_COPY_ENGINE"] = "0"
    if d.layer_major is True:
        os.environ["STRATA_QWEN4_LAYER_MAJOR"] = "1"
    elif d.layer_major is False:
        os.environ["STRATA_QWEN4_LAYER_MAJOR"] = "0"
    if d.rope_table:
        os.environ.setdefault("STRATA_ROPE_TABLE", "1")
    os.chdir(terminal)
    server_argv = [str(src / "engine/sycl/serve/server_intel.py"),
                   "--engine", "strata", "--config", str(config), "--host", "127.0.0.1",
                   "--port", str(PORT), "--offline"]
    if opt.mtp or opt.dflash2:
        # Upstream 0.1.78 strips explicit draft settings on partial-VRAM Arc cards for named
        # Qwen4 builds (sycl_drafter_cfg). Keep the selected drafter on Linux Arc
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
    add_draft_options(parser)
    parser.add_argument("--check-layout", choices=("auto", "own", "borrow"), help=argparse.SUPPRESS)
    parser.add_argument("--check-context", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--engram", choices=("ssd", "ram"), default="ssd")
    parser.add_argument("--context", type=int)
    parser.add_argument("--slot-save-path", type=Path, help="enable the local server's session file API")
    parser.add_argument("--profile", choices=("uniform", "calibrated"), default=None)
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
    parser.add_argument("--mtp-q4", choices=("off", "proj", "head", "all"), default=None)
    parser.add_argument("--mtp-hnorm", choices=("pooled", "stream"), default=None)
    parser.add_argument("--mtp-draft-vocab", choices=("none", "multilingual", "en"), default="none")
    parser.add_argument("--vram-reserve-mib", type=int, default=None)
    parser.add_argument("--expert-cache", type=int, help="pin the native expert cache budget before slot sizing")
    prefill = parser.add_mutually_exclusive_group()
    prefill.add_argument("--prefill-chunk", type=int, choices=PREFILL_CHUNKS, default=None,
                         help="maximum prompt chunk in tokens")
    prefill.add_argument("--fast-prefill", action="store_true",
                         help="use the 65,536-context long-input profile")
    opt = parser.parse_args()
    opt.engine = infer_engine(opt.state, opt.engine)
    check_draft_options(parser, opt)
    if opt.expert_cache is not None and not 0 <= opt.expert_cache <= 40 * 256:
        parser.error("--expert-cache must be between 0 and 10240")
    if opt.expert_cache is not None and opt.action != "serve":
        parser.error("--expert-cache requires serve")
    if opt.check_layout:
        pci = Path("/sys/bus/pci/devices/0000:05:00.0")
        renders = list(Path("/sys/class/drm").glob("renderD*/device"))
        if not (opt.action == "serve" and opt.engine == "0178-opt" and opt.model == "unbound"
                and opt.context == 32768 and opt.kv == "nvfp4" and opt.kv_resident == 20480
                and opt.dflash2 and opt.draft_selector == "q4" and opt.profile == "calibrated"
                and not opt.check_context and opt.slot_save_path is None and opt.engram == "ram"
                and os.getenv("STRATA_QWEN4_BENCH_FRESH") == os.getenv("STRATA_QWEN4_PREFILL_REPORT") == "1"
                and len(renders) == 1 and renders[0].resolve() == pci.resolve()
                and (pci / "vendor").read_text().strip() == "0x8086"
                and (pci / "device").read_text().strip() == "0xe20c"):
            parser.error("the prefill layout screen requires the pinned B570 configuration")
    if opt.check_context and not (opt.action == "serve" and opt.engine == "0178-opt"
            and (opt.dflash2 or (opt.mtp and os.environ.get("STRATA_QWEN4_DECODE_BUDGET") is not None))
            and opt.kv == "nvfp4" and opt.engram == "ram" and opt.layer_major is True
            and opt.slot_save_path is None
            and (not opt.suffix_draft or os.environ.get("STRATA_QWEN4_DECODE_BUDGET") is not None)
            and os.environ.get("STRATA_QWEN4_BENCH_FRESH") != "1"
            and os.environ.get("STRATA_COPY_ENGINE") == "0" and os.environ.get("STRATA_ESIMD_LV") == "2"):
        parser.error("invalid physical context fixture configuration")
    if opt.slot_save_path is not None:
        if opt.action != "serve" or not opt.slot_save_path.is_dir():
            parser.error("--slot-save-path needs an existing directory and the serve action")
        opt.slot_save_path = opt.slot_save_path.resolve()
    if opt.fast_prefill:
        if opt.context not in (None, 65536):
            parser.error("--fast-prefill selects a 65,536-token context")
        opt.context = 65536
        opt.prefill_chunk = fast_prefill_chunk(opt.mtp, opt.engram)
    elif opt.context is None:
        opt.context = CONTEXT
    if not CONTEXT <= opt.context <= MAX_CONTEXT:
        parser.error(f"--context must be between {CONTEXT} and {MAX_CONTEXT}")
    if opt.action == "prepare" and (opt.context != CONTEXT or opt.engram != "ssd" or opt.prefill_chunk is not None
                                    or opt.fast_prefill or opt.kv is not None or opt.kv_resident is not None
                                    or opt.layer_major is not None or opt.vram_reserve_mib is not None
                                    or opt.profile is not None or opt.mtp_q4 is not None or opt.mtp_hnorm is not None):
        parser.error("--engram, --context, --kv, --kv-resident, --layer-major, --profile, --mtp-q4, --mtp-hnorm, --vram-reserve-mib and the prefill options are serve options")
    try:
        main(opt)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Qwen4 Arc: {exc}")
