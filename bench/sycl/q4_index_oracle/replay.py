"""Exact rational model of the rounded prefill Indexer stress cases."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import sys

SOURCE = "aff6de7d22ac7a74560e3f536daba53206b01cb9"
HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
PERIOD = 257
LENGTHS = (33184, 262127)
UNIT = 1 << 28
SCALE = UNIT * UNIT
MODES = ("exact", "round-final", "split", "fma", "reverse", "tree", "reverse-heads",
         "packed-full", "packed-three", "full-final", "three-final")


def guard():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)
    if not sys.flags.isolated or not sys.dont_write_bytecode or not __debug__:
        raise RuntimeError("require Python -IB without optimization")
    assert sha256(Path(sys.executable).read_bytes()).hexdigest() == (
        "6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410")
    assert git("rev-parse", "HEAD").decode().strip() == sys.argv[1]
    assert git("show", "HEAD:" + str(HERE.relative_to(ROOT))) == HERE.read_bytes()
    data = git("show", SOURCE + ":bench/sycl/q4_prefill_index/reference.inc")
    assert sha256(data).hexdigest() == "0c9af78f1d1df87da726b7f81bed92db59da01780f86a46dc29a8e30484d9c2a"
    kernel = git("show", SOURCE + ":bench/sycl/q4_prefill_index/index_xmx.hpp")
    assert sha256(kernel).hexdigest() == "0294738a276dd65b8b8776a78c562ec3885cc85a751e2e6be0fe297f5f88bac6"


def rn(value):
    # Integer units of 2^-56. All nonzero data and products in this
    # fixture are normal in binary32. Retain 24 bits, ties to even.
    shift = abs(value).bit_length() - 24
    if shift <= 0:
        return value
    return ((value + (1 << (shift-1)) - 1 + ((value >> shift) & 1)) >> shift) << shift


def data():
    state = 0xcab43107
    def vector():
        nonlocal state
        result = []
        for _ in range(128):
            state ^= (state << 13) & 0xffffffff
            state ^= state >> 17
            state ^= (state << 5) & 0xffffffff
            f, = struct.unpack("<f", struct.pack("<f", (state % 31 - 15) / 29))
            value = int(f * UNIT)
            assert value / UNIT == f
            result.append(value)
        return result
    queries = [[vector() for _ in range(4)] for _ in range(256)]
    vector()  # dead key, +1e9 when live
    keys = [vector() for _ in range(PERIOD)]
    keys[0] = [0] * 128
    return queries, keys


def add(values):
    total = 0
    for x in values:
        total = rn(total + x)
    return total


def pack(x):
    def half(v):
        return struct.unpack("<e", struct.pack("<e", v))[0]
    high = half(x / UNIT)
    low = half((x / UNIT - high) * 2048) / 2048
    assert int(low * UNIT) == low * UNIT
    return int(high * UNIT) + int(low * UNIT), int(low * UNIT)


def score(query, key, packed):
    dots = []
    full = three = 0
    for head in query:
        # Exact accumulation of the represented operands isolates the missing
        # low-low product from packing and device accumulation order.
        total = omitted = 0
        for x, y in zip(head, key, strict=True):
            a, al = packed[x]
            b, bl = packed[y]
            total += a * b
            omitted += al * bl
        full += max(0, total)
        three += max(0, total - omitted)
        products = [x*y for x, y in zip(head, key, strict=True)]
        rounded = list(map(rn, products))
        exact, split, fused = sum(products), add(rounded), add(products)
        reverse = add(reversed(products))
        while len(rounded) > 1:
            rounded = [rn(x+y) for x, y in zip(rounded[::2], rounded[1::2], strict=True)]
        dots.append((exact, split, fused, reverse, rounded[0]))
    exact, split, fused, reverse, tree = [[max(x, 0) for x in v] for v in zip(*dots)]
    return (sum(exact), rn(sum(exact)), add(split), add(fused), add(reverse),
            add(tree), add(reversed(fused)), full, three, rn(full), rn(three))


def selected(scores, cells):
    # Last incomplete block wins its remainder. Rank complete blocks
    # by score then ascending token ID, including a partial cutoff.
    blocks, tail = divmod(cells, 4)
    order = sorted(range(PERIOD), key=lambda k: -scores[k])
    tokens = list(range(4 * blocks, cells))
    start = 0
    while len(tokens) < 2051:
        end = start + 1
        while end < PERIOD and scores[order[start]] == scores[order[end]]:
            end += 1
        for first in range(0, blocks, PERIOD):
            for k in order[start:end]:
                b = first + k
                if b < blocks:
                    tokens.extend(range(b*4, b*4+min(4, 2051-len(tokens))))
                    if len(tokens) == 2051:
                        return tuple(sorted(tokens))
        start = end
    raise AssertionError((blocks, tail))


def main():
    guard()
    for i in range(-96, 97):
        x = (1 << 48) + i * (1 << 23)
        for y in (x, -x):
            assert rn(y) == int(struct.unpack("<f", struct.pack("<f", y))[0])
    queries, keys = data()
    packed = {x: pack(x) for q in queries + [keys] for head in q for x in head}
    changed, added, worst, first = Counter(), Counter(), Counter(), {}
    for i, query in enumerate(queries):
        scores = list(zip(*(score(query, k, packed) for k in keys)))
        for mode, values in zip(MODES, scores):
            worst[mode] = max(worst[mode], max(abs(x-y) for x, y in zip(scores[0], values)))
        for length in LENGTHS:
            cells = length - 255 + i
            choices = [selected(values, cells) for values in scores]
            exact = set(choices[0])
            # Validate the periodic shortcut independently with a full stable sort.
            ranked = sorted(range(cells // 4), key=lambda b: -scores[0][b % PERIOD])
            plain = list(range(cells // 4 * 4, cells))
            for block in ranked[:513]:
                plain.extend(range(4 * block, 4 * block + 4))
            assert choices[0] == tuple(sorted(plain[:2051]))
            assert len(exact) == 2051 and min(exact) >= 0 and max(exact) < cells
            for mode, choice in zip(MODES, choices):
                key = (length, mode)
                extra = set(choice) - exact
                assert len(set(choice)) == 2051
                if extra:
                    changed[key] += 1
                    added[key] += len(extra)
                    a, b = min(exact - set(choice)) // 4 % PERIOD, min(extra) // 4 % PERIOD
                    assert scores[0][a] >= scores[0][b]
                    first.setdefault(key, (i, a, b, scores[0][a]-scores[0][b]))
            for a, b in ((2, 3), (3, 4), (2, 5), (3, 6), (7, 8), (9, 10), (1, 9)):
                key = (length, MODES[a], MODES[b])
                extra = set(choices[b]) - set(choices[a])
                changed[key] += bool(extra)
                added[key] += len(extra)
    guard()
    for m in MODES:
        print("max_abs", m, worst[m]/SCALE)
    for length in LENGTHS:
        for m in MODES:
            k = (length, m)
            print(*k, changed[k], added[k], first.get(k))
        for k in sorted(changed):
            if len(k) == 3 and k[0] == length:
                print("pair", *k, changed[k], added[k])


if __name__ == "__main__":
    main()
