"""Score captured DPAS outputs while keeping the exact FP32 head controls."""

import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "tools")]
from verify_full import guard


def run():
    # The outer lock holder verified source, files and output digests before this call.
    guard()
    import numpy as np
    import torch
    from head_fit import TRUNKS, PROJECTIONS, N, K, B
    from full_weights import check
    from distributions import measures, summarize, gates
    from lut_refit import bootstrap_stats

    torch.set_num_threads(6)
    scope = sys.argv[-1]
    path = Path(os.environ["STRATA_HEAD_DATA"]).resolve(strict=True)
    check(
        scope in ("--head-ja", "--head-multi")
        and path.parent == Path("/tmp")
        and path.name.startswith("strata-head-input-")
        and path.stat().st_uid == os.getuid()
        and not path.stat().st_mode & 0o077,
        "quality scope",
    )
    choice = os.environ["STRATA_HEAD_TRUNK"]
    check(choice in (*TRUNKS, "aggregate"), "one output file")
    domains = ("narrative", "dialogue", "technical") if scope == "--head-ja" else ("ja", "en", "py")
    n = 24 if scope == "--head-ja" else 48
    count = n * 111
    size = n // 3

    def readonly(name, shape):
        file = path / name
        check(file.stat().st_size == 4 * int(np.prod(shape)), name)
        return np.memmap(file, mode="r", dtype="<f4", shape=shape)

    teacher = readonly("teacher", (count // 8, 8, N))
    labels = torch.from_numpy(np.fromfile(path / "labels", dtype="<i8").reshape(-1, 8))
    check(tuple(labels.shape) == (count // 8, 8) and labels.min() >= 0 and labels.max() < N, "head labels")
    control = np.load(path / "control.npy", allow_pickle=False)
    check(control.shape == (4, n, 111, 5) and control.dtype == np.float64, "reference extent")
    data = {name: torch.from_numpy(a) for name, a in zip(("teacher", *TRUNKS), control, strict=True)}
    trunk_bytes = dict(gguf=22724039168, ordered=22615396864, mid_both=22346961408)
    for a in TRUNKS:
        if choice == "aggregate":
            compact = np.load(path / (a + ".npy"), allow_pickle=False)
            check(compact.shape == (3, n, 111, 5) and compact.dtype == np.float64, "measurement extent")
            for b, s in zip(PROJECTIONS, compact, strict=True):
                data[f"{a}_{b}"] = torch.from_numpy(s)
            continue
        if choice != a:
            continue
        y = readonly("out", (count // 8, 3, 8, N))
        sums = {b: [] for b in PROJECTIONS}
        sharp = []
        for i in range(count // 8):
            ref = torch.from_numpy(teacher[i].copy())
            peaks = ref.double().topk(2).values
            sharp.append(peaks[:, 0] - peaks[:, 1] > 0.5)
            if a == TRUNKS[0]:
                self_scores = measures(ref, ref, labels[i])
                check(
                    torch.allclose(
                        self_scores, data["teacher"].reshape(-1, 8, 5)[i], rtol=1e-10, atol=1.0e-10
                    ),
                    ("teacher row alignment", i),
                )
            for j, b in enumerate(PROJECTIONS):
                pred = torch.from_numpy(y[i, j].copy())
                sums[b].append(measures(ref, pred, labels[i]))
        del y
        for b in PROJECTIONS:
            name = f"{a}_{b}"
            data[name] = torch.stack(sums[b]).reshape(n, 111, 5)
            total = trunk_bytes[a] - N * B * 34 + N * B * (4 * (8 if b == 8 else 6) + 2)
            print("payload", name, N * K, total, 8 * total / 35037607040, flush=True)
        valid = torch.cat(sharp).reshape(n, 111)
        old = data[a + "_8"][:, :, 2].bool()
        for name, block in [("all", slice(None))] + [
            (d, slice(i * size, (i + 1) * size)) for i, d in enumerate(domains)
        ]:
            focus = valid[block]
            diff = {}
            for w in ("cov6", "whole6"):
                new = data[f"{a}_{w}"][:, :, 2].bool()[block]
                diff[w] = [
                    int(((old[block] & ~new) & focus).sum()),
                    int(((~old[block] & new) & focus).sum()),
                ]
            print(
                "gap",
                choice,
                name,
                int(focus.sum()),
                int((~old[block] & focus).sum()),
                json.dumps(diff),
                flush=True,
            )
        with (path / (choice + ".npy")).open("xb") as stream:
            np.save(
                stream, torch.stack([data[f"{a}_{b}"] for b in PROJECTIONS]).numpy(), allow_pickle=False
            )
        guard()
        print("scored trunk", choice, count, flush=True)
        return
    check(choice == "aggregate" and len(data) == 13, "quality arms")
    for i in range(n):
        print("real document", i, json.dumps({a: summarize(v[i]) for a, v in data.items()}), flush=True)
    arms = [f"{a}_{b}" for a in TRUNKS for b in PROJECTIONS]
    for name, block in [("all", slice(None))] + [
        (d, slice(i * size, (i + 1) * size)) for i, d in enumerate(domains)
    ]:
        stats = {a: summarize(v[block]) for a, v in data.items()}
        print("real stats", name, json.dumps(stats), flush=True)
        for ref in ("gguf", "gguf_8"):
            print(
                "real gate",
                name,
                ref,
                json.dumps({a: gates(stats[ref], stats[a]) for a in arms}),
                flush=True,
            )
    draws = np.random.default_rng(570).integers(0, size, (10000, 3, size))
    draws = (draws + size * np.arange(3)[None, :, None]).reshape(len(draws), n)
    summaries = {a: bootstrap_stats(v.numpy(), draws) for a, v in data.items() if a != "teacher"}
    for trunk in TRUNKS:
        for b in PROJECTIONS:
            arm = f"{trunk}_{b}"
            paired = [trunk] if b == 8 else [trunk + "_8", "gguf"]
            if b == "whole6":
                paired.append(trunk + "_cov6")
            for base in dict.fromkeys([*paired, "gguf_8"]):
                if base == arm:
                    continue
                x, y = summaries[arm], summaries[base]
                check((y[:, :3] > 0).all(), "bootstrap ratio")
                delta = x - y
                delta[:, :3] = x[:, :3] / y[:, :3]
                delta[:, 5] = np.exp(delta[:, 5])
                check(np.isfinite(delta).all(), "bootstrap finite")
                print(
                    "real interval",
                    arm,
                    base,
                    json.dumps(np.quantile(delta, [0.025, 0.975], axis=0).tolist()),
                    flush=True,
                )
    guard()
    print("scored real heads", scope, count, flush=True)


if __name__ == "__main__":
    run()
