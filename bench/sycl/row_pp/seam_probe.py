"""Diagnose selection and layer outputs around 2051. No performance or quality gate."""

import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seam_build as build
import suffix_trial as s
import suffix_replay as replay
from suffix_trial import check, BYTE, live, ROOT, LOCK, git

REVISION = "b9bcf6f0c319acac7a7abbf71a3071437366f4af"
PRODUCTS = {
    "generate.cpp": [1036624, "a34d6a641d9f6be398e5643ce92a6c9e8d5b817861dea34cb6aeaee57f1d5e41"],
    "generate.o": [2423400, "cc20251fba51d981ea148954b1a34f80d4698a7150a4e278d9a86cc78faa8299"],
    "prefill.cpp": [511237, "55083191227ef05bb6ea6e8223999fee76e1e731567a9b9be58dcf754d887eb9"],
    "prefill.o": [1438592, "8277cd2f4899880059d0b6030fbc1b91340b29dd469118392a99e289531821ff"],
    "strata": [167976056, "9ed2a0f650ded4aefd3b5569ee31706e8fcd312825755130786768c2f5045366"],
}

BASES = (3, 4, 12, 28)
KEYS = [(start, pattern) for pattern in range(2) for start in BASES]
LABELS = [17, 42, 7, 8]


def prompt(start, pattern):
    # Unique primer anchor across transitions. Vary pressure on equal and
    # near-equal scores with a period-7 sequence and a full-length ramp.
    primer = [83001 + 32 * pattern + start] + [1009 + j for j in range(start - 1)]
    body = [19 + ((j % 7) if pattern else (j * 41 + 3) % 81621) for j in range(2047)]
    return primer + [248045] + body + [248045] + [430 + j for j in range(15)]


def validate(work):
    check(sys.byteorder == "little" and work not in (build.BASE, build.pp_link.CAPACITY), "probe")
    build.identity(work, REVISION, PRODUCTS)
    for file in (__file__, s.__file__, replay.__file__, s.teacher.__file__, s.fixture.__file__):
        path = Path(file).resolve()
        check(git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))) == path.read_bytes(), path)
    fixture = json.dumps([[a, b, prompt(a, b), LABELS] for a, b in KEYS], separators=(",", ":")).encode()
    check(
        len(fixture) == 73519
        and BYTE(fixture) == "8a4c2569f24727a896e4798aa625cd79164a9d9c35c622aeef83fee35438aad7",
        "test vector",
    )


def expected(start):
    for l in range(41):
        for c in (0, 1):
            yield (l, c, 0, 32768)
            if l == 40:
                continue
            yield (l, c, 1, 4096)
            if l % 4 == 3:
                for j in range(32):
                    cells = start + 1024 * c + 993 + j
                    if cells > 2051:
                        yield (l, c, 200 + j, (cells + 3) // 4)
                for j in range(32):
                    yield (l, c, 100 + j, min(2051, start + 1024 * c + 993 + j))
                yield (l, c, 3, 16384)
            yield (l, c, 2, 4096)
            yield (l, c, 4, 1024)
        if l < 40:
            for c in (0, 1):
                yield (l, c, 5, 8192)


def rank_cells(scores, n):
    check(len(scores) == (n + 3) // 4 and all(map(math.isfinite, scores)), "bad score vector")
    ranked = sorted(range(n), key=lambda i: -scores[i // 4])
    return sorted(ranked[:2051])


def rank_self_check():
    # Explicit selected cell sets, independent of rank_cells sorting.
    # Scores are per block. Only real causal cells may be selected.
    zero = [-0.0, +0.0] * 257
    for n in (2051, 2052, 2053):
        check(rank_cells(zero[: (n + 3) // 4], n) == list(range(2051)), "signed-zero ties")
    check(rank_cells([0.0] * 512 + [1.0], 2052) == [*range(2047), *range(2048, 2052)], "last full block")
    check(
        rank_cells([0.0] * 513 + [1.0e9], 2053) == [*range(2050), 2052], "priority for one real tail cell"
    )
    check(
        rank_cells([-2.0] + [2.0] * 512 + [1.0e9], 2053) == [0, 1, *range(4, 2053)], "partial first block"
    )
    for n in range(2052, 2077, 4):
        check(
            rank_cells([-0.0] * (n // 4 - 1) + [1.0], n) == [*range(2047), *range(n - 4, n)],
            "priority for final full block",
        )


def boundary(data, start, baseline):
    pos = selected = records = 0
    first = None
    oracle = {}
    diff_count = 0
    check(not baseline or len(baseline) == len(data), "boundary size drift")
    for spec in expected(start):
        l, c, tag, width = spec
        check(struct.unpack_from("<4I", data, pos) == spec, ("capture order", spec))
        records += 1
        pos += 16
        size = width * (4 if tag >= 100 else 16)
        view = memoryview(data)[pos : pos + size]
        check(len(view) == size, "short record")
        if tag >= 200:
            n = start + 1024 * c + 993 + (tag - 200)
            scores = view.cast("f")
            # Python's stable largest-first order takes the lowest
            # original cell on ties. Each group shares one score.
            oracle[l, c, tag - 100] = rank_cells(scores, n)
        elif tag >= 100:
            n = start + 1024 * c + 993 + (tag - 100)
            ids = view.cast("i")
            check(
                0 <= ids[0] and ids[-1] < n and all(x < y for x, y in zip(ids, ids[1:])),
                ("selection range", spec),
            )
            if n <= 2051:
                check(len(ids) == n and ids[0] == 0 and ids[-1] == n - 1, "identity selection")
            else:
                check(list(ids) == oracle.pop((l, c, tag)), ("selection mismatch", spec))
                selected += 1
        if baseline and view != memoryview(baseline)[pos : pos + size]:
            diff_count += 1
            if first is None:
                other = memoryview(baseline)[pos : pos + size]
                byte = next(k for k in range(size) if view[k] != other[k])
                step = 2 if tag in (1, 2) else 4
                ofs = byte - byte % step
                fmt = "<i" if 100 <= tag < 200 else "<e" if step == 2 else "<f"
                row = tag % 100 if tag >= 100 else byte // width
                col = byte // 4 if tag >= 100 else (byte % width) // step
                first = (
                    spec,
                    start + c * 1024 + (992 if tag >= 100 else 1008) + row,
                    col,
                    struct.unpack_from(fmt, other, ofs)[0],
                    struct.unpack_from(fmt, view, ofs)[0],
                    other[ofs : ofs + step].hex(),
                    view[ofs : ofs + step].hex(),
                )
        pos += size
    check(
        records == 1062 + 10 * (start - 3)
        and pos == len(data)
        and selected == 10 * (start - 3)
        and not oracle,
        ("sampled selection coverage", records, pos, selected, len(data)),
    )
    return diff_count, first


def exercise(_, unused, overlay, *, work, capture, turn, anchors, images):
    check(overlay == live.packed.ORIGINAL, "overlay")
    validate(work)
    mismatches = 0
    with (
        os.fdopen(os.memfd_create("short-pp-observer"), "w+b", buffering=0) as dst,
        s.connect(work, 1, seam_fd=dst.fileno() if capture else None) as context,
    ):
        for key in KEYS + KEYS:
            start, pattern = key
            ids = prompt(*key)
            end = start + 2048
            dst.seek(0)
            dst.truncate()
            images_changed = 0
            for phase, (prefix, labels, resume, reads) in enumerate(
                (
                    (ids[:start], [42], 0, [(0, start - 1, "verify")]),
                    (ids, LABELS, start, [(start, end, "layer"), (end, end + 15, "verify")]),
                )
            ):
                fields = {}

                def inspect(frame, profile, spans):
                    s.dispatch(frame, profile, spans)
                    (summary,) = re.findall(rb"^strata serve: STATE_HASH L=\d+ (.*)$", frame, re.M)
                    (gdns,) = re.findall(rb"^strata serve: STATE_HASH_GDN (.*)$", frame, re.M)
                    fields.update(pair.split("=", 1) for pair in summary.decode().split())
                    fields.update(zip(replay.GDN, gdns.decode().split(), strict=True))

                result = s.step(context, prefix, labels, resume, reads, validate=inspect)
                logits, state, wins, proof = result
                check(all(map(math.isfinite, memoryview(logits).cast("f"))), "finite forced logits")
                image_size = os.fstat(dst.fileno()).st_size
                if phase and capture:
                    check(0 < image_size <= 96 << 20 and dst.tell() == image_size, "seam length")
                    data = os.pread(dst.fileno(), image_size, 0)
                    images_changed, first = boundary(data, start, images.get(key))
                    if key not in images:
                        images[key] = data
                        print("capture", turn, key, len(data), BYTE(data), flush=True)
                    if first:
                        print("first changed boundary", turn, key, images_changed, first, flush=True)
                else:
                    check(image_size == 0, "unexpected PP seam")
                k = key + (phase,)
                if k not in anchors:
                    anchors[k] = (result, fields)
                    print(
                        "reference",
                        turn,
                        k,
                        state,
                        BYTE(logits),
                        wins,
                        [replay.outcome(logits, j) for j in range(len(labels))],
                        flush=True,
                    )
                old, metadata = anchors[k]
                if old != result or images_changed:
                    mismatches += 1
                    why = [x for x in fields if fields[x] != metadata[x]]
                    print(
                        "repeat difference",
                        turn,
                        k,
                        why,
                        wins,
                        images_changed,
                        [replay.distance(old[0], logits, j) for j in range(len(labels))],
                        flush=True,
                    )
    validate(work)
    print("seam process", turn, capture, mismatches, flush=True)
    return mismatches


def main():
    work = Path(os.environ["STRATA_ROW_SEAM"]).resolve(strict=True)
    validate(work)
    if "STRATA_ROW_SEAM_VALIDATE" in os.environ:
        check(os.environ["STRATA_ROW_SEAM_VALIDATE"] == "1", "probe identity only")
        print("identity verified", REVISION, PRODUCTS, flush=True)
        return
    rank_self_check()

    def sessions(run):
        anchors = {}
        images = {}
        total = 0
        for i, mode in enumerate((0, 1, 1, 0)):
            total += run(
                live.packed.ORIGINAL,
                test=exercise,
                work=work,
                capture=mode,
                turn=i,
                anchors=anchors,
                images=images,
            )
        check(len(anchors) == 16 and len(images) == 8, "missing anchors")
        print("seam totals", 128, 64, 32, total, flush=True)
        check(not total, "boundary drift")

    live.main(sessions)


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("seam localizer")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(4800)
        main()
        signal.alarm(0)
