"""Assemble checked row-v1 expert files for Strata's contiguous mmap source.

Use a new directory. This is an expert-only overlay, not a standalone model.
The leading non-numeric layout marker makes legacy GGML readers fail closed.
"""
import argparse
from array import array
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile


SIGN_BYTES = (2048 + 512) * 4
EXPERT_BYTES = 19_524_485_120
GATE_BYTES = 2048*512//2 + 2048*512//32 + 512*2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stride(layer):
    require(0 <= layer < 40, 'layer outside Unbound')
    down = 2048*512*(4 if layer < 5 else 6)//8 + 2048*512//32 + 2048*2
    return 2*GATE_BYTES + down


def inspect(source, expected, revision):
    header = (source/'manifest.json').read_bytes()
    require(hashlib.sha256(header).hexdigest() == expected, 'manifest hash')
    data = json.loads(header)
    require(data['format'] == 'row-v1' and data['revision'] == revision, 'source')
    require(len(data['layers']) == 40, 'layer count')
    for layer, info in enumerate(data['layers']):
        size = 256*stride(layer) + SIGN_BYTES
        name = f'layer-{layer:02d}.bin'
        require(info['file'] == name and info['stride'] == stride(layer)
                and info['size'] == size and (source/name).stat().st_size == size, name)
    return data['layers']


def copy_layer(layer, info, src, weights, signs):
    require(sys.byteorder == "little" and array('f').itemsize == 4, 'unsupported host')
    checksum = hashlib.sha256()
    start = weights.tell()
    values = src.read(SIGN_BYTES)
    require(len(values)==SIGN_BYTES and all(x in (-1.,1.) for x in array('f', values)), 'signs')
    checksum.update(values)
    signs.write(values)
    remaining = 256*stride(layer)
    while remaining:
        block = src.read(min(remaining, 4<<20))
        require(block, 'short layer')
        checksum.update(block)
        weights.write(block)
        remaining -= len(block)
    require(not src.read(1) and checksum.hexdigest()==info['sha256'], 'layer identity')
    return f'{layer} {start} {stride(layer)} {4 if layer<5 else 6}\n'


def assemble(source, expected, revision):
    layers = inspect(source, expected, revision)
    require(shutil.disk_usage(source).free > EXPERT_BYTES + 2**30, 'space')
    out = Path(tempfile.mkdtemp(prefix='row-mmap-', dir=source.parent))
    print('output', out, flush=True)
    # The marker is installed before experts.bin can be discovered as Q2_0.
    layout = out/'native_experts.txt'
    with layout.open('x') as fp:
        fp.write('row-v1 40 256 2048 512\n')
        with (out/'experts.bin').open('xb') as weights, (out/'row-signs.bin').open('xb') as signs:
            for layer, info in enumerate(layers):
                with (source/info['file']).open('rb') as src:
                    fp.write(copy_layer(layer, info, src, weights, signs))
            require(weights.tell()==EXPERT_BYTES and signs.tell()==40*SIGN_BYTES, 'total bytes')

    # Reconstruct the source hashes from the final files in the order the
    # loader will see. A successful write alone does not validate offsets.
    with (out/'experts.bin').open('rb') as weights, (out/'row-signs.bin').open('rb') as signs:
        for layer, info in enumerate(layers):
            checksum = hashlib.sha256(signs.read(SIGN_BYTES))
            for expert in range(256):
                block = weights.read(stride(layer))
                require(len(block)==stride(layer), 'short record')
                checksum.update(block)
            require(checksum.hexdigest()==info['sha256'], 'readback')
        require(not weights.read(1) and not signs.read(1), 'trailing bytes')
    record = dict(source=expected, revision=revision, files={
        name: digest(out/name) for name in ('experts.bin','row-signs.bin','native_experts.txt')})
    with (out/'ready.json').open('x') as fp:
        json.dump(record, fp, indent=2, sort_keys=True)
    print('ready', digest(out/'ready.json'), json.dumps(record), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('manifest_sha256')
    parser.add_argument('source_revision')
    opt = parser.parse_args()
    assemble(opt.source, opt.manifest_sha256, opt.source_revision)
