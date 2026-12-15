"""Download only the selected BF16 rows. Never create an incomplete model shard."""
import hashlib
import json
from pathlib import Path
import re
import argparse
import urllib.request

REV = "51d1db697eb4613ba5aa478d485f0df0feb06190"
MODEL = "nokeepai/Qwen4-35B-A3B-Unbound"
URL = f"https://huggingface.co/{MODEL}/resolve/{REV}/"
TARGET = Path("/data/llm_models") / MODEL / REV / "expert-rows-v1.bf16"
LAYERS = (0, 9, 10, 19, 28, 39)
ROWS = 32


def selections(held_out=False):
    layers = (3, 6, 14, 23, 31, 36) if held_out else LAYERS
    for layer in layers:
        for part in ("gate", "up", "down"):
            for expert in ((13, 84, 203) if held_out else (0, 127, 255)):
                yield layer, part, expert, 512 if part == "down" else 2048


def fetch(shard, start, size):
    stop = start + size - 1
    request = urllib.request.Request(URL + shard, headers={"Range": f"bytes={start}-{stop}"})
    with urllib.request.urlopen(request, timeout=30) as r:
        if r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{stop}/"):
            raise ValueError("server did not honor byte range")
        data = r.read(size+1)
        if len(data) != size:
            raise ValueError("range length changed")
        return data


def target(held_out):
    return TARGET.with_name("expert-rows-held-out-v1.bf16") if held_out else TARGET


def first_row(held_out):
    return 224 if held_out else 0


def collect(held_out):
    with urllib.request.urlopen(URL+"model.safetensors.index.json", timeout=30) as r:
        files = json.loads(r.read(4 << 20))["weight_map"]
    headers = {}
    result = bytearray()
    for layer, part, expert, k in selections(held_out):
        projection = "down_proj" if part == "down" else "gate_up_proj"
        key = f"model.language_model.layers.{layer}.mlp.experts.{projection}"
        shard = files[key]
        if not re.fullmatch(r"model-\d{5}-of-00033\.safetensors", shard):
            raise ValueError(shard)
        if shard not in headers:
            length = int.from_bytes(fetch(shard, 0, 8), "little")
            if not 0 < length <= 1 << 20:
                raise ValueError(length)
            headers[shard] = length+8, json.loads(fetch(shard, 8, length))
        base, info = headers[shard]
        spec = info[key]
        n = 2048 if part == "down" else 1024
        start, stop = spec["data_offsets"]
        if spec["dtype"] != "BF16" or spec["shape"] != [256, n, k] or stop-start != 512*n*k:
            raise ValueError(key)
        row = expert*n + (512 if part == "up" else 0) + first_row(held_out)
        result.extend(fetch(shard, base+start+row*k*2, ROWS*k*2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--held-out", action="store_true")
    hold = parser.parse_args().held_out
    path = target(hold)
    if path.exists():
        raise FileExistsError(path)
    data = collect(hold)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
    print(path, len(data), hashlib.sha256(data).hexdigest())
