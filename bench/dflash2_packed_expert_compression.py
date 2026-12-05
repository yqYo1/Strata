"""Bound secondary lossless compression on the retained IQ3_S expert pack."""

import ctypes as c
import fcntl
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
STATE = Path.home() / '.local/state/strata-sycl/post-reboot-tuning-20261007'
CONTROL = STATE / 'dflash2-decode-kv-compact-width2-speed-v3/record.json'
EXPERTS = (64, 192, 320, 448)
CAPS = (8192, 32768, 131072)
ASSETS = {
    '00001-of-00002.gguf': '4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3',
    '00002-of-00002.gguf': '316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113',
    'native_experts.txt': 'd9ac2dfa3ee63c55c9c6a6db26f72da0cec0ee41733f007e5cbbbba71617aa5d',
}
PYTHON_SHA = 'e50d468e8b0adfb05733f5b87b3cff34829c4a8c1aea50c865aa8bdfe4bb150f'
CODECS = {
    'lz4': ('liblz4.so.1', '40bffd0a098387368b16b992abd5f7cf43c0fa2f05cabe5a6d483719554adfda'),
    'zstd-1': ('libzstd.so.1', '0a2128bc10841fb29e76d08d945864dfb0b6a66da5df6df5d8299197439e54bb'),
}


def require(condition, error):
    if not condition:
        raise ValueError(error)


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git(*args):
    return subprocess.check_output(['git', '-C', ROOT, *args])


def bind(library, name, result_type, *arg_types):
    function = getattr(library, name)
    function.restype = result_type
    function.argtypes = arg_types
    return function


def codecs():
    libraries = {}
    for codec, (filename, expected) in CODECS.items():
        path = Path('/lib/x86_64-linux-gnu', filename).resolve(strict=True)
        require(file_digest(path) == expected, f'changed codec library: {path}')
        libraries[codec] = c.CDLL(str(path))
    lz4, zstd = libraries['lz4'], libraries['zstd-1']
    version = {'lz4': bind(lz4, 'LZ4_versionNumber', c.c_int)(),
               'zstd-1': bind(zstd, 'ZSTD_versionNumber', c.c_uint)()}
    lz4_bound = bind(lz4, 'LZ4_compressBound', c.c_int, c.c_int)
    lz4_args = (c.c_char_p, c.c_char_p, c.c_int, c.c_int)
    lz4_encode = bind(lz4, 'LZ4_compress_default', c.c_int, *lz4_args)
    lz4_decode = bind(lz4, 'LZ4_decompress_safe', c.c_int, *lz4_args)
    zstd_bound = bind(zstd, 'ZSTD_compressBound', c.c_size_t, c.c_size_t)
    zstd_args = (c.c_char_p, c.c_size_t, c.c_char_p, c.c_size_t)
    zstd_encode = bind(zstd, 'ZSTD_compress', c.c_size_t, *zstd_args, c.c_int)
    zstd_decode = bind(zstd, 'ZSTD_decompress', c.c_size_t, *zstd_args)

    def measure(data, codec):
        size = len(data)
        if codec == 'lz4':
            coded = c.create_string_buffer(lz4_bound(size))
            count = lz4_encode(data, coded, size, len(coded))
        else:
            coded = c.create_string_buffer(zstd_bound(size))
            count = zstd_encode(coded, len(coded), data, size, 1)
        require(0 < count <= len(coded), f'{codec}: encoding failed')
        restored = c.create_string_buffer(size)
        if codec == 'lz4':
            decoded = lz4_decode(coded, restored, count, size)
        else:
            decoded = zstd_decode(restored, size, coded, count)
        require(decoded == size and restored.raw == data, f'{codec}: round trip differs')
        return count

    return version, measure


def asset_stat(path):
    stat = path.stat()
    return dict(realpath=str(path.resolve()), dev=stat.st_dev, ino=stat.st_ino, bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)


def asset_paths():
    receipt = json.loads(CONTROL.read_text())
    require(receipt['processes'][0]['passed'] and receipt['processes'][0]['arm'] == 'long',
            'retained 33K control is unavailable')
    inventory = receipt['model_assets']
    paths = {}
    for suffix, expected_sha in ASSETS.items():
        entries = [(Path(path), record) for path, record in inventory.items() if path.endswith(suffix)]
        require(len(entries) == 1, f'ambiguous retained asset: {suffix}')
        path, record = entries[0]
        require(record['sha256'] == expected_sha and asset_stat(path) == record['identity'],
                f'changed asset since its full verification: {path}')
        paths[suffix] = path
    return paths


def projection_samples(paths):
    sys.path.insert(0, str(ROOT / 'tools'))
    from gguf_reader import BLOCK_GEOMETRY, GGUFFile

    first, second, manifest = (paths[name] for name in ASSETS)
    require(file_digest(manifest) == ASSETS[manifest.name], 'expert manifest changed')
    shards = (GGUFFile(first), GGUFFile(second))
    require([part.metadata.get('split.no') for part in shards] == [0, 1], 'wrong shard order')
    tensors = {part.path.name: {tensor.name: tensor for tensor in part.tensors} for part in shards}
    starts = {part.path.name: part.data_start for part in shards}
    rows = [line.split() for line in manifest.read_text().splitlines() if line and not line.startswith('#')]
    require(len(rows) == 48, 'expected all 48 native layers')
    pack_end = 0
    for layer, row in enumerate(rows):
        require(len(row) in (8, 9), 'expected retained v3 expert manifest')
        number, gu, down, offset, blob, *offsets = map(int, row[:8])
        require(number == layer and offset == pack_end, f'changed manifest layout for layer {layer}')
        shard = row[8] if len(row) == 9 else first.name
        shard_path = first.with_name(shard)
        projection_bytes = 0
        with shard_path.open('rb') as stream:
            for role, kind, location in zip(('gate', 'up', 'down'), (gu, gu, down), offsets):
                name = f'blk.{layer}.ffn_{role}_exps.weight'
                tensor = tensors[shard][name]
                inner, outer = (640, 2560) if role == 'down' else (2560, 640)
                elems, block = BLOCK_GEOMETRY[tensor.type_name]
                total = tensor.expected_bytes()
                require(tensor.shape == [inner, outer, 512] and inner % elems == 0 and tensor.type_id == kind
                        and location == starts[shard] + tensor.offset and location + total <= shard_path.stat().st_size,
                        f'unexpected projection extent: {name}')
                size = total // 512
                projection_bytes += size
                for expert in EXPERTS:
                    stream.seek(location + expert * size)
                    data = stream.read(size)
                    require(len(data) == size, f'short read: {name} expert {expert}')
                    yield role, tensor.type_name, block, data
        require(projection_bytes == blob, f'projection sizes do not match layer {layer}')
        pack_end += blob * 512
    require(pack_end == 50_292_326_400, 'unexpected packed expert total')


def scan(paths, measure):
    stats = defaultdict(lambda: dict(raw_bytes=0, stored_bytes=0, raw_restarts=0, restarts=0))
    sampled = hashlib.sha256()
    for role, kind, block, data in projection_samples(paths):
        sampled.update(data)
        group = 'down' if role == 'down' else 'gate/up'
        for cap in CAPS:
            step = cap // block * block
            for offset in range(0, len(data), step):
                raw = data[offset:offset + step]
                transposed = b''.join(raw[lane::block] for lane in range(block))
                inverse = bytearray(len(raw))
                blocks = len(raw) // block
                for lane in range(block):
                    inverse[lane::block] = transposed[lane * blocks:(lane + 1) * blocks]
                require(inverse == raw, 'block-byte transpose does not round trip')
                for layout, transformed in (('packed', raw), ('transposed', transposed)):
                    for codec in CODECS:
                        count = measure(transformed, codec)
                        row = stats[group, kind, cap, layout, codec]
                        row['raw_bytes'] += len(raw)
                        # 8-byte projection index, 4-byte length/raw flag per independent restart.
                        row['stored_bytes'] += min(count, len(raw)) + 4 + (8 if offset == 0 else 0)
                        row['raw_restarts'] += count >= len(raw)
                        row['restarts'] += 1
    return sampled.hexdigest(), [dict(group=group, type=kind, cap=cap, layout=layout, codec=codec, **row)
                                 for (group, kind, cap, layout, codec), row in sorted(stats.items())]


def main():
    require(sys.flags.isolated and sys.dont_write_bytecode, 'invoke the pinned interpreter with -I -B')
    revision = git('rev-parse', 'HEAD').decode().strip()
    for relative in (Path(__file__).resolve().relative_to(ROOT), Path('tools/gguf_reader.py')):
        require((ROOT / relative).read_bytes() == git('cat-file', 'blob', f'{revision}:{relative}'),
                f'changed benchmark input: {relative}')
    require(file_digest(Path(sys.executable)) == PYTHON_SHA, 'changed Python interpreter')
    with (STATE / 'owned-v0141-measurement.lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths = asset_paths()
        versions, measure = codecs()
        sample_sha, rows = scan(paths, measure)
        require(asset_paths() == paths, 'asset identities changed during scan')
    print(json.dumps(dict(source_commit=revision, sampled_sha256=sample_sha, expert_ids=EXPERTS,
                          codec_versions=versions, rows=rows), indent=2))


if __name__ == '__main__':
    main()
