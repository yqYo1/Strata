"""Pinned RadixArk Qwen4 DFlash2 assets for the SYCL GGUF worker."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REVISION = "e2d573467f835d61d460885e34eb2b0fdd52f187"
BASE = f"https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/{REVISION}"
# Niko1221/Strata 3c18849d, terminal/strata_control/drafting.py (QWEN4_*).
# Only the auxiliary draft network is packed. The target and its KV remain unchanged.
CONFIG = ("config.json", 2072, "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f")
LICENSE = ("LICENSE", 11539, "233865af62bb52d7674c43c1478f1744c9022aee9561085296fdfbc7d1b384ea")
MODEL = ("model.safetensors", 790326352, "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d")
PACKS = {
    "bf16": ("qwen4-35b-a3b-dflash2.q4_0.pack", 405419008,
             "0396fbc9a0569ec33e3890408491ccb1dc7e5c2fc5e771a58763293beed21d29"),
    "q4": ("qwen4-35b-a3b-dflash2.q4_0-selq4.pack", 222655488,
           "5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b"),
}
PACKER = "f3073947802bda586a90f8369f37a1cc1c2d3669978a46d2ebb702b88ab1f2b7"


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root: Path, item: tuple[str, int, str]) -> Path:
    name, size, sha = item
    path = root / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size or digest(path) != sha:
        raise ValueError(f"Missing or mismatched Qwen4 DFlash2 file {path}")
    return path


def draft_model(assets: Path, selector: str) -> Path:
    root = assets / "dflash2"
    if root.is_symlink():
        raise ValueError(f"Expected a dedicated Qwen4 directory at {root}")
    verify(root, LICENSE)
    verify(root, CONFIG)
    return verify(root, PACKS[selector])


def prepare(assets: Path, terminal: Path, selector: str) -> Path:
    """Keep just the requested serving pack, license and model configuration."""
    root = assets / "dflash2"
    if root.is_symlink():
        raise ValueError(f"Expected a dedicated Qwen4 directory at {root}")
    root.mkdir(mode=0o700, exist_ok=True)
    for item in (LICENSE, CONFIG, PACKS[selector]):
        if (root / item[0]).exists():
            verify(root, item)
    if (root / PACKS[selector][0]).exists():
        return draft_model(assets, selector)
    packer = terminal / "tools/dflash2_pack.py"
    if digest(packer) != PACKER:
        raise ValueError("DFlash2 packer revision mismatch")
    with tempfile.TemporaryDirectory(prefix=".packing-", dir=root) as tmp:
        work = Path(tmp)

        def download(item):
            name, size, _ = item
            if (root / name).exists():
                return verify(root, item)
            subprocess.run(["curl", "-q", "--fail", "--silent", "--show-error", "--location",
                            "--proto", "=https", "--retry", "2", "--max-time", "480",
                            "--max-filesize", str(size), "--output", str(work / name),
                            f"{BASE}/{name}"], check=True, timeout=900)
            return verify(work, item)

        license_file = download(LICENSE)
        config = download(CONFIG)
        raw = PACKS["bf16"]
        if (root / raw[0]).exists():
            original = verify(root, raw)
        else:
            source = download(MODEL)
            subprocess.run([sys.executable, "-B", str(packer), str(source), str(config),
                            str(work / raw[0]), "--q4_0"], check=True, timeout=300)
            original = verify(work, raw)
        item = PACKS[selector]
        if selector == "q4":
            subprocess.run([sys.executable, "-B", str(packer), "--convert-selector",
                            str(original), str(work / item[0])], check=True, timeout=300)
        for path in (license_file, config, verify(work, item)):
            if path.parent == work:
                os.link(path, root / path.name)
    return draft_model(assets, selector)
