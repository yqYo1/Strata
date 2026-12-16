"""Measure the actual layer-major Qwen4 prefill dependency intervals."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

from compare import PROFILE, placement_profile
from extent import corpus, verify_worker
from qwen4_tail_probe import verify_probe
from screen import PYTHON, SHELL, STATE, admit, digest, git, require, run

# Configured context, actual fresh tokens, per-process deadline.
# GEN retains the last prompt token. The layer-major route needs
# count - 1 strictly above --prefill 4096.
CASES = {"edge": (65536, 4098, 600), "small": (65536, 8193, 600), "32k": (65536, 33185, 900),
         "resident": (262144, 262127, 2400), "streamed": (1048576, 262127, 3000)}
TIMES = ("other_ns", "score_ns", "select_ns", "attn_ns", "moe_ns")


PACK = Path.home() / ".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M/strata-v0229"
EXPERT_LAYOUT = "db9b6fa613cc32d46824fa1718ecae83e87e47f8e76777d3f083179a68c3d7a8"


def expert_pack():
    source = PACK / "pack/native_experts.txt"
    require(digest(source) == EXPERT_LAYOUT, "Unbound expert layout")
    values = [list(map(int, s.split())) for s in source.read_text().splitlines() if not s.startswith("#")]
    require(len(values) == 40 and all(len(row) == 8 and row[0] == i for i, row in enumerate(values)),
            "expert pack layer order")
    return [(gu, down, blob) for _, gu, down, _, blob, *_ in values]


def counters(sweep, chunk, context):
    pos, rows = sweep["first"], sweep["rows"]
    parts = [(pos + i, min(chunk, rows - i)) for i in range(0, rows, chunk)]
    queries = [(p + j, min(n - j, 256)) for p, n in parts for j in range(0, n, 256)]
    batches = [(n, (p + n) // 4 + 1) for p, n in queries]
    # Default m.attn_batch=32. The full score tile fits into the unused
    # 33 chunks of 64 cells, 16 heads, HD+2 floats, plus 64 floats per query.
    def tile(n):
        return min(8192, 32 * (33 * 16 * 258 + 64) // (n * 4))

    gemm = [(n, reach) for n, reach in batches if reach >= 2048]
    # On B570 the capacity dispatch uses a 1024 x 33 register bound,
    # retaining the reference for short active prefixes in a wide context.
    capacity = context // 4 + 2
    reg33 = rows if capacity <= 1024 * 33 else 0
    ref = 0 if reg33 else sum(n for n, reach in batches if reach < 4608)
    return dict(batches=len(batches), q=rows, pairs=sum(n * b for n, b in batches),
                reg33=reg33, ref=ref, wide=rows - ref - reg33, lv2=rows,
                reach=batches[-1][1], gemm=sum(n for n, _ in gemm),
                gpairs=sum(n * b for n, b in gemm),
                calls=sum((b + tile(n) - 1) // tile(n) for n, b in gemm),
                tile=tile(256) if any(n == 256 for n, _ in gemm) else 0, attn=len(parts))


def expert_shape(line, layer, width, fmt, transfers):
    fields = line.split()[1:]
    values = dict(s.split("=", 1) for s in fields)
    require(len(fields) == len(values) == 13, "expert evidence")
    counts = list(map(int, values.pop("m").split(",")))
    routes = values.pop("groups").split(",")
    meta = {k: int(v) for k, v in values.items()}
    require(meta["l"] == layer and meta["n"] == 2048 and meta["ff"] == 512 and
            meta["k"] == 8 and meta["cap"] == 8192 and meta["gu"] > 0 and meta["down"] > 0 and
            all(meta[k] in (0, 1) for k in ("tail", "had_gu", "had_down")), ("expert format", meta))
    gu, down, blob = fmt
    require((meta["gu"], meta["down"]) == (gu, down) and not any(meta[k] for k in ("had_gu", "had_down", "tail")),
            ("Unbound format", meta, fmt))
    require(transfers["h2d"] == transfers["copies"] * blob and
            transfers["copies"] <= sum(n > 0 for n in counts), "expert staging bytes")
    cap = meta["cap"]
    require(len(counts) == 256 and min(counts) >= 0 and max(counts) <= width and
            sum(counts) == width * meta["k"], "expert assignment count")
    slices = [min(n - offset, cap) for n in counts for offset in range(0, n, cap)]
    require(len(slices) <= 320 and meta["members"] == 16, "expert capacity")
    start = 0
    for group in routes:
        match = re.fullmatch(r"([INGMBS])(\d+)/(\d+)", group)
        require(match is not None, ("failed or unknown expert call", group))
        # Reconstruct each greedy group independently. Group M must never
        # be interpreted as the M of an individual GEMM.
        total = end = 0
        while start + end < len(slices) and end < meta["members"] and total + slices[start + end] <= cap:
            total += slices[start + end]
            end += 1
        members, rows = map(int, match.groups()[1:])
        require((members, rows) == (end, total) and total > 0, "expert group coverage")
        start += end
    require(start == len(slices), "missing expert slices")
    return dict(meta=meta, counts=counts, routes=routes)


DETAIL = ("input", "ple", "mix", "gd_in", "gd_conv", "gd_rec", "gd_out", "residual", "router", "shared")
GDN = ("pipe", "paired", "reg", "cols", "kh", "xe", "serial")


def detail_receipt(line, idx, rows, other, timed, gdn, focused=False):
    fields = [s.split("=") for s in line.split()[1:]]
    require([p[0] for p in fields] == ["l", *DETAIL, *GDN] and all(len(p) == 2 for p in fields), line)
    record = {k: int(v) for k, v in fields}
    require(record["l"] == idx and min(record.values()) >= 0, "bad detail")
    recurrent = idx < 40 and idx % 4 != 3
    route = ("pipe", "reg", "paired")[gdn]
    for name in GDN:
        require(record[name] == (rows if recurrent and name == route else 0), ("GDN route", idx, name, record))
    for name in DETAIL:
        active = (name == "input" or (idx == 1 if name == "ple" else
                  recurrent if name.startswith("gd_") else idx < 40))
        if focused:
            active = active and name == "gd_rec"
        require((record[name] > 0) == (timed and active), ("prefill detail", name, idx, record))
    # All markers are nested within the old Other span.
    require(sum(record[k] for k in DETAIL) <= other, "detail accounting")
    return record


def projection_window(line, idx, fence, shape):
    require(all(group.startswith("S") for group in shape["routes"]), "projection route")
    slices = sum((n + 8191) // 8192 for n in shape["counts"])
    markers = slices // 8 if fence else 0
    drains = max(0, markers - 1) if fence else slices // 16
    require(line == f"Q4WIN l={idx} mode={fence} slices={slices} drains={drains} markers={markers}",
            ("projection window", line, idx, slices))
    return (slices, drains, markers)


def check_expansions(lines, shapes, enabled):
    require(len(lines) == (len(shapes) if enabled else 0), "split records")
    if enabled:
        for idx, (line, shape) in enumerate(zip(lines, shapes, strict=True)):
            active = [n for n in shape["counts"] if n]
            kept = sum((n - 1) // 8192 for n in active)
            require(line == f"Q4REUSE l={idx} expanded={len(active)} kept={kept}",
                    ("split ownership", idx, line, kept))


def parse_probe(log, mode, n, plan, context, fence=0, gdn=0, reuse=0):
    _, _, length, route, width, chunk, slots, capacity, refilled = plan
    width, chunk = int(width), int(chunk)
    require(route == "layer" and int(length) == n and 0 < width <= 40960 and chunk == 2048 and
            slots == refilled and int(slots) > 0 and int(capacity) > 0, ("actual plan", plan))
    lines = [x for x in log.splitlines() if x.startswith("Q4PF ")]
    experts = [x for x in log.splitlines() if x.startswith("Q4EX ")]
    require(len(experts) * 42 == len(lines) * 40, "expert layer count")
    require(len(lines) == (42 * ((n + width - 1) // width) if mode else 0), ("records", len(lines)))
    details = [line for line in log.splitlines() if line.startswith("Q4SUB ")]
    windows = [line for line in log.splitlines() if line.startswith("Q4WIN ")]
    require(len(details) == 41 * (len(lines) // 42) and len(windows) == len(experts), "detail counts")
    reused = [line for line in log.splitlines() if line.startswith("Q4REUSE ")]
    require(len(reused) == len(experts) * reuse, "split layer count")
    formats = expert_pack()
    results = []
    for i in range(0, len(lines), 42):
        data = []
        for line in lines[i:i + 42]:
            items = line.split()[1:]
            record = {k: int(v) for k, v in (t.split("=") for t in items)}
            require(len(record) == len(items) and min(record.values()) >= 0, line)
            data.append(record)
        sweep, *layers = data
        start = (i // 42) * width
        require((sweep["first"], sweep["rows"]) == (start, min(n - start, width)), "sweep coverage")
        expected = counters(sweep, chunk, context)
        for idx, layer in enumerate(layers):
            qsa = idx < 40 and idx % 4 == 3
            require(layer["l"] == idx and not layer["exceptions"] and not layer["fallback"], layer)
            require(all(layer[k] == (v if qsa else 0) for k, v in expected.items()), ("dispatch", layer, expected))
            require(layer["tc"] + layer["base"] == layer["q"] - layer["gemm"], layer)
            require((layer["copies"] > 0) == (layer["h2d"] > 0) == (idx < 40), "expert streaming")
            for key in TIMES:
                active = key == "other_ns" or (idx < 40 if key == "moe_ns" else qsa)
                observed = mode == 2 or (mode == 3 and key in ("other_ns", "moe_ns"))
                require((layer[key] > 0) == (observed and active), ("interval", layer, key))
        total = sum(layer[k] for layer in layers for k in TIMES)
        require(total == sweep["span_ns"], "disjoint interval accounting")
        if mode in (2, 3):
            # 33 empty tags, one other per layer plus tail, one per
            # expert layer, and (start + score/select pairs + attention)
            # for each layer-major QSA subchunk.
            tags = 33 + 41 + 40 + 20 * (expected["attn"] + expected["batches"])
            # Per subchunk add entry/input on all 41, PLE once,
            # step/mix x2/residual/router/shared on 40, four GDN
            # boundaries on 30 and the post-attention cut on 10.
            tags += (41 * 2 + 1 + 40 * 6 + 30 * 4 + 10) * expected["attn"]
            if mode == 3:
                # Two cuts per recurrent layer per subchunk plus the
                # same layer, expert, and empty control tags.
                tags = 33 + 41 + 40 + 60 * expected["attn"]
            require(sweep["tags"] == tags and 0 < sweep["control_ns"] * tags / 32 <= total * 0.05,
                    ("tag overhead", sweep, tags))
        else:
            require(not sweep["control_ns"] and not sweep["tags"], "unexpected observer")
        offset = 40 * (i // 42)
        shapes = [expert_shape(experts[offset + j], j, sweep["rows"], formats[j], layers[j]) for j in range(40)]
        check_expansions(reused[offset:offset + 40], shapes, reuse)
        if results:
            require([s["meta"] for s in shapes] == [s["meta"] for s in results[0]["experts"]], "format drift")
        cut = 41 * (i // 42)
        detail = [detail_receipt(details[cut + j], j, sweep["rows"], layer["other_ns"], mode in (2, 3), gdn, mode == 3)
                  for j, layer in enumerate(layers)]
        window = [projection_window(windows[offset + j], j, fence, shapes[j]) for j in range(40)]
        results.append(dict(sweep=sweep, layers=layers, experts=shapes, detail=detail, window=window))
    return results


BOUNDARIES = ("ids", "w", "r", "inj", "x", "shared", "down", "acc")
STORAGE = ("direct", "staged", "resident")


def ledger_receipt(log, trace, rows, enabled):
    lines = [s for s in log.splitlines() if s.startswith("Q4SUM ")]
    if not enabled:
        require(not lines, "unexpected prefill ledger")
        return []
    require(len(lines) == 40 and 0 < rows <= 8192 and len(trace) == 1 and
            trace[0]["sweep"]["rows"] == rows, "ledger coverage")
    entries = []
    for i, line in enumerate(lines):
        fields = [p.split("=") for p in line.split()[1:]]
        require(all(len(p) == 2 for p in fields) and
                [p[0] for p in fields] == ["l", "rows", *STORAGE, *BOUNDARIES], line)
        values = dict(fields)
        require(values["l"] == str(i) and values["rows"] == str(rows) and
                all(re.fullmatch("[0-9a-f]{16}", values[k]) for k in BOUNDARIES), line)
        active = sum(n > 0 for n in trace[0]["experts"][i]["counts"])
        copied = trace[0]["layers"][i]["copies"]
        direct, staged, resident = (int(values[k]) for k in STORAGE)
        require(min(direct, staged, resident) >= 0 and direct + staged == copied and
                resident + copied == active, ("ledger expert coverage", i))
        entries.append(values)
    return entries


PROJECT_PARTS = ("packed", "gu16", "down16", "gather", "gate_up", "activation", "down")


def projection_receipt(log, shapes, ledger, rows, policy):
    records = [s for s in log.splitlines() if s.startswith("Q4PROJ")]
    if not policy:
        require(not records, "unexpected projection signatures")
        return []
    require(policy in (1, 2) and len(shapes) == len(ledger) in (1, 40) and 0 < rows <= 8192,
            "projection scope")
    out = []
    for layer, (shape, header) in enumerate(zip(shapes, ledger, strict=True)):
        first = resident = copied = 0
        require(len(shape["counts"]) == 256, "projection counts")
        for e, n in enumerate(shape["counts"]):
            if not n:
                continue
            require(0 < n <= rows and len(out) < len(records), ("projection slice", layer, e))
            fields = records[len(out)].split()
            require(fields[:5] == ["Q4PROJ", str(layer), str(e), str(first), str(n)] and
                    len(fields) == 6 + len(PROJECT_PARTS) and fields[5] in ("0", "1") and
                    all(re.fullmatch("[0-9a-f]{16}", f) for f in fields[6:]), ("projection fields", fields))
            resident += int(fields[5])
            copied += 1 - int(fields[5])
            out.append(fields[1:])
            first += n
        require(first == rows * 8 and copied == int(header["direct"]) and
                not int(header["staged"]) and resident == int(header["resident"]), "projection coverage")
    mirrored = 2 * len(shapes) * rows * 8 * 4
    capacity = (40 * 256 * len(PROJECT_PARTS) * 32 + 2 * 40 * rows * 8) * 4
    drains = len(out) if policy == 2 else 0
    require(len(records) == len(out) + 1 and
            records[-1] == f"Q4PROJ_OK {len(out)} {capacity} {mirrored} {drains}", "projection completion")
    return out


def check_edge_projection(ledger):
    expected = dict(direct="130", staged="0", resident="42", ids="d2096824d21b4013",
                    w="6996600f77a7079a", r="672dad0b503ece75", inj="9125af10373ea9f2",
                    x="c664917eea10a79a", shared="7fe0ea4e291153d1")
    require(len(ledger) == 40 and all(ledger[19].get(k) == v for k, v in expected.items()),
            "changed L19 input on edge")


def match_projections(ref, actual):
    for a, b in zip(ref, actual):
        if a != b:
            names = ("layer", "expert", "first", "rows", "resident", *PROJECT_PARTS)
            changed = [k for k, x, y in zip(names, a, b, strict=True) if x != y]
            raise RuntimeError(("first differing projection", a[:2], b[:2], changed))
    require(len(ref) == len(actual), "changed projection count")


def match_ledger(a, b):
    for idx, (ref, actual) in enumerate(zip(a, b, strict=True)):
        changed = [k for k in (*STORAGE, *BOUNDARIES) if ref[k] != actual[k]]
        require(not changed, ("first differing prefill layer", idx, changed))


def check_cnr(env, enabled):
    actual = {s for s in env if s.startswith(b"MKL_CBWR=")}
    require(actual == ({b"MKL_CBWR=AUTO"} if enabled else set()), "unexpected native CNR setting")


def handoff_work(trace):
    # detail_receipt already checks each route and layer's exact row count.
    return [dict(sweep, detail=[{k: v for k, v in row.items() if k not in GDN}
                                for row in sweep["detail"]]) for sweep in trace]


def schedule(opt):
    pair = getattr(opt, "count_pair", False)
    if getattr(opt, "rows_handoff", False):
        require(opt.case in ("edge", "32k") and not any((pair, opt.cnr, opt.focus, opt.verify_ids,
                opt.ledger, opt.project, opt.reuse, opt.fence, opt.gdn, opt.gdn_handoff)),
                "isolated prefill row audit")
        return ((1, 2),) * 3
    if getattr(opt, "gdn_handoff", False):
        require(opt.case == "32k" and not any((pair, opt.cnr, opt.focus, opt.verify_ids, opt.ledger,
                                              opt.project, opt.reuse, opt.fence, opt.gdn)),
                "isolated GDN handoff")
        return ((1, 0),) * 3
    require(not getattr(opt, "cnr", False) or pair, "CNR is a count-pair diagnostic")
    require(sum(bool(s) for s in (opt.verify_ids, opt.focus, opt.ledger)) <= 1, "choose one observer")
    if pair:
        require(not opt.focus and not opt.verify_ids and opt.ledger in (None, "forward") and
                not opt.project and not opt.reuse and not opt.fence and not opt.gdn and
                opt.case in ("edge", "small"), "count-only diagnostic scope")
        return ((1, 2), (1, 0))
    if getattr(opt, "project", 0):
        require(opt.ledger == "forward" and not opt.reuse and not opt.fence and not opt.gdn and
                opt.case in ("edge", "small"), "projection checks require the default forward ledger")
        return ((1, 2), (1, 0))
    if opt.ledger:
        require(opt.case in ("edge", "small") and not opt.fence and not opt.gdn, "ledger scope")
        order = (2, 3) if opt.ledger == "forward" else (3, 2)
        return ((1, 2), (1, 0), (order[0], 0), (order[1], 0))
    if opt.verify_ids:
        return ((1, 3), (1, 2), (1, 1), (1, 0))
    return ((0, 0), (1, 0), (3 if opt.focus else 2, 0), (0, 0))


# Independent G5 checks with all four ownership settings, before
# the separate failed detailed observer trial. Never refresh on drift.
CONTROLS = {
    "small": "200ceba67cb8ad6bf34870d215c5809081a933424512138a401031e1a5acf6c6",
    "32k": "70a2e0a20cf67f32a010501ea27ddc531990c451b8c85411afc8198ea2ebea1e",
}


def check_control(case, result):
    if case in CONTROLS:
        data = [result[k] for k in ("token", "state", "live", "slots", "plan")]
        value = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        require(value == CONTROLS[case], ("changed handoff", case, value))


def input_receipt(log, ids, rows, width, inner):
    matches = re.findall(r"strata prefill: GDN_HASH (.+)$", log, re.M)
    require(len(matches) == 1, "prefill GDN receipt")
    prefill = matches[0]
    require(len(prefill.split()) == 30 and all(re.fullmatch("[a-f0-9]{4}", f) for f in prefill.split()),
            "individual prefill GDN states")
    verified = [s for s in log.splitlines() if s.startswith("Q4 prefill ids ")]
    expected = []
    require(ids in range(4) and rows > 0 and width > 0 and inner > 0, "input dimensions")
    if ids & 2:
        for start in range(0, rows, width):
            n = min(rows - start, width)
            expected.append(f"Q4 prefill ids mode={ids} first={start} rows={n} "
                            f"chunks={(n + inner - 1) // inner} verified")
    require(verified == expected, ("input verification", verified, expected))
    return prefill.split()


def inspect(proc, size, streamed, mode, profile, ids):
    verify_worker(proc, size, streamed)
    p = Path("/proc") / str(proc.pid)
    argv = (p / "cmdline").read_bytes().decode().strip("\0").split("\0")
    require(argv.count("--expert-profile") == 1 and argv[argv.index("--expert-profile") + 1] == str(profile)
            and "--expert-profile-save" not in argv, "initial placement")
    for key, name in (("--native", "trunk40.gguf"), ("--native-dense-gguf", "trunk40.gguf"), ("--pack", "pack")):
        require(argv.count(key) == 1 and argv[argv.index(key) + 1] == str(PACK / name), key)
    env = set((p / "environ").read_bytes().split(b"\0"))
    check_cnr(env, "MKL_CBWR" in os.environ)
    require(f"STRATA_QWEN4_PREFILL_ID_CHECK={ids}".encode() in env and
            f"STRATA_QWEN4_PREFILL_PROBE={mode}".encode() in env and
            all(f"{k}={os.environ[k]}".encode() in env for k in
                ("STRATA_QWEN4_PREFILL_ROWS", "STRATA_QWEN4_PREFILL_FENCE", "STRATA_QWEN4_PREFILL_GDN",
                 "STRATA_QWEN4_PREFILL_LEDGER", "STRATA_QWEN4_PREFILL_REUSE", "STRATA_QWEN4_PREFILL_PROJECT")) and
            b"STRATA_QWEN4_LM_MAX_W=40960" in env and b"STRATA_QWEN4_PREFILL_REPORT=1" in env,
            "probe settings")
    for name in ("STRATA_DENSE_XMX", "STRATA_SYCL_GEMM_STAGE", "STRATA_SYCL_GEMM_NO_STAGE",
                 "STRATA_KPROF", "STRATA_TRACE", "STRATA_QWEN4_LM_R_BF16", "STRATA_ATTN_BATCH",
                 "STRATA_SELECT_OLD", "STRATA_SELECT_GEMM", "STRATA_SELECT_GEMM_MIN", "STRATA_QSA_WARP",
                 "STRATA_QWEN4_DF2_PREFILL", "STRATA_QWEN4_DECODE_BUDGET", "STRATA_ESIMD_DBG",
                 "STRATA_TOPK_OLD", "STRATA_TOPK_CAPACITY_GUARD", "STRATA_TOPK_STREAM",
                 "STRATA_TOPK_ACTIVE_ANY", "STRATA_QSA_TOPK_SCAN", "STRATA_KV_PREFETCH",
                 "STRATA_SYCL_GDN_PREFILL_REG_QK", "STRATA_GDN_XE", "STRATA_GDN_REC_HEADS",
                 "STRATA_GDN_KEYHEAD", "STRATA_GDN_PIPELINE", "STRATA_QWEN4_PREFILL_DQ4K"):
        require(not any(s.startswith((name + "=").encode()) for s in env), name)


def exercise(proc, native, size, count, streamed, mode, profile, ids):
    def read(end):
        messages = {}
        for _ in range(4096):
            raw = proc.stdout.readline(8193)
            require(raw.endswith("\n") and len(raw) <= 8192, "native line")
            parts = raw.split()
            if not parts:
                continue
            if parts[0] == end:
                return parts, messages
            require(parts[0] not in ("ERR", "SERR", "DONE", "FILLED", "READY"), parts)
            messages.setdefault(parts[0], []).append(parts[1:])
        raise RuntimeError("worker message limit")

    ready, _ = read("READY")
    require(int(ready[1]) == size, ready)
    inspect(proc, size, streamed, mode, profile, ids)
    boot = native.read_text(errors="replace")
    free, = re.findall(r"(\d+) MiB of VRAM free with everything loaded", boot)
    slots = re.findall(r"expert cache (\d+) slots", boot)
    require(int(free) >= (320 if streamed else 512) and len(set(slots)) == 1, ("placement", free, slots))
    for marker in ("DFlash2 drafter on", "selector codebooks: Q4_0 rows", "248320-token draft head",
                   "PLE table locked in RAM", "slot 0 verified", f"profile {profile}: 10240 ranked pairs",
                   f"pre-filled {slots[0]} of {slots[0]} slots from the profile"):
        require(marker in boot, marker)
    streams = re.findall(r"KV streaming: (\d+) of (\d+) cells per QSA layer in VRAM", boot)
    require(streams == ([("20480", str(size))] if streamed else []), streams)
    proc.stdin.write("GEN 1 " + ",".join(corpus(count)) + "\n")
    proc.stdin.flush()
    done, messages = read("DONE")
    require(done[1:3] == ["1", str(count)] and done[5] in ("length", "stop") and
            done[6:9] == ["0", "0", "0"] and int(done[14]) == count and float(done[3]) > 0, done)
    token, = messages["T"]
    require(0 <= int(token[0]) < 248320 and messages["RESUME"] == messages["REUSED"] == [["0"]], messages)
    proc.stdin.close()
    require(proc.wait(timeout=90) == 0, "worker exit")
    log = native.read_text(errors="replace")
    require("prompt attention on the nvfp4 DPAS" in log and digest(profile) == PROFILE, "KV or ranking")
    for error in ("OVERFLOW", "the ring starts over", "SYCL exception", "device lost", "FATAL ",
                  "backend failed", "UR_RESULT_ERROR", "Q4 map failure", "Exception caught"):
        require(error not in log, error)
    state, = re.findall(r"strata serve: STATE_HASH L=(\d+) (.*)", log)
    live, = re.findall(r"Q4 extent (.*)", log)
    info = dict(x.split("=") for x in live.split())
    require(int(state[0]) == int(info["L"]) == count and int(info["map"]) == streamed and
            int(info["valid"]) == 2047 and int(info["restore"]) == 0, ("incomplete state", state, info))
    plan, = re.findall(r"Q4 prefill calls=(\d+) begin=(\d+) count=(\d+) route=(\w+) width=(\d+) "
                       r"chunk=(\d+) slots=(\d+) capacity=(\d+) refilled=(\d+)", log)
    require(plan[:2] == ("1", "0"), plan)
    require(log.count("Q4 probe main queue complete") == 1 and "Q4 probe async failure" not in log,
            "compute queue completion")
    fields = dict(item.split("=") for item in state[1].split())
    layers, = re.findall(r"STATE_HASH_GDN (.*)", log)
    require(len(layers.split()) == 30 and all(re.fullmatch("[a-f0-9]{4}", f) for f in layers.split()),
            "individual recurrent states")
    logical = [fields[k] for k in ("gdn", "ple", "tail", "pooled", "kv", "ple_prev")] + layers.split()
    logical.extend(input_receipt(log, ids, count - 1, *map(int, plan[4:6])))
    fence = int(os.environ["STRATA_QWEN4_PREFILL_FENCE"])
    gdn = int(os.environ["STRATA_QWEN4_PREFILL_GDN"])
    reuse = int(os.environ["STRATA_QWEN4_PREFILL_REUSE"])
    row_mode = int(os.environ["STRATA_QWEN4_PREFILL_ROWS"])
    markers = [line for line in log.splitlines() if line.startswith("Q4 prefill rows ")]
    expected = [f"Q4 prefill rows mode={row_mode} selected={row_mode} layer={layer} "
                f"rows={(count-1)*8} audited={int(row_mode==2)}" for layer in range(40)] if row_mode else []
    require(markers == expected, ("row dispatch", markers[:2], len(markers)))
    trace = parse_probe(log, mode, count - 1, plan, size, fence, gdn, reuse)
    ledger = ledger_receipt(log, trace, count - 1, os.environ["STRATA_QWEN4_PREFILL_LEDGER"] == "1")
    project = int(os.environ["STRATA_QWEN4_PREFILL_PROJECT"])
    projections = projection_receipt(log, trace[0]["experts"] if trace else [], ledger, count - 1, project)
    span_ms = sum(t["sweep"]["span_ns"] for t in trace) * 1e-6
    require(span_ms <= float(done[3]) + 0.1, ("span exceeds engine prompt time", span_ms, done[3]))
    print("result", json.dumps(dict(row_mode=row_mode, project=project, projections=projections, cbwr=os.environ.get("MKL_CBWR"),
                                    ids=ids, mode=mode, fence=fence, gdn_mode=gdn, token=token[0], pp_ms=float(done[3]),
                                    state=logical, live=info, ledger=ledger, reuse=reuse,
                                    free=int(free), slots=int(slots[0]), plan=plan, trace=trace)), flush=True)


def worker(case, root, mode, ids):
    admit(STATE)
    verify_probe()
    profile = placement_profile()
    expert_pack()
    size, count, _ = CASES[case]
    require(count - 1 > (2048 if size == 1048576 else 4096), "ordinary prefill below layer threshold")
    available = int(re.search(r"MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text())[1])
    streamed = size == 1048576
    require(available >= (62 if streamed else 48) << 20, "RAM budget")
    args = [SHELL, "serve", "--model", "unbound", "--kv", "nvfp4", "--context", str(size),
            "--engram", "ram", "--prefill-chunk", "2048" if streamed else "4096",
            "--profile", "calibrated", "--layer-major", "--suffix-draft", "0",
            "--dflash2", "--draft-selector", "q4", "--draft-conf", "0.6", "--spec", "8", "--check-context"]
    if streamed:
        args.extend(["--kv-resident", "20480"])
    native = root / "native.log"
    with native.open("x") as log:
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)
        try:
            exercise(proc, native, size, count, streamed, mode, profile, ids)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=tuple(CASES))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mode", type=int, choices=(0, 1, 2, 3), help=argparse.SUPPRESS)
    parser.add_argument("--ledger", choices=("forward", "reverse"), help="diagnose a single prefill sweep")
    parser.add_argument("--project", type=int, default=0, choices=(0, 1, 2),
                        help="compare expert checkpoints, optionally wait after each product pair")
    parser.add_argument("--count-pair", action="store_true", help="compare ID checks with counters only, optional ledger")
    parser.add_argument("--cnr", action="store_true", help="request oneMKL CNR in each count-pair worker")
    parser.add_argument("--focus", action="store_true", help="keep only layer, expert and GDN cuts")
    parser.add_argument("--verify-ids", action="store_true", help="compare waited and windowed uploads")
    parser.add_argument("--ids", type=int, choices=range(4), help=argparse.SUPPRESS)
    parser.add_argument("--fence", type=int, choices=(0, 1), default=0)
    parser.add_argument("--reuse", type=int, choices=(0, 1), default=0)
    parser.add_argument("--gdn", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--rows-handoff", action="store_true", help="audit prefill expert grouping")
    parser.add_argument("--gdn-handoff", action="store_true", help="check all 32k GDN routes with counters only")
    opt = parser.parse_args()
    require(digest(Path(sys.executable)) == PYTHON, "Python")
    if opt.worker:
        require(opt.ids is not None and opt.mode is not None, "worker settings")
        require(os.environ.get("MKL_CBWR") == ("AUTO" if opt.cnr else None), "worker CNR setting")
        worker(opt.case, opt.worker, opt.mode, opt.ids)
        return
    require("MKL_CBWR" not in os.environ, "inherited MKL_CBWR")
    extra = ["--cnr"] if opt.cnr else []
    settings = {"MKL_CBWR": "AUTO"} if opt.cnr else {}
    jobs = schedule(opt)
    require(not opt.ledger or not opt.reuse, "ledger requires default split ownership")
    from compare import benchmark_path
    revision = git("rev-parse", "HEAD")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-phases-"))
    print(root, flush=True)
    results = []
    for i, (mode, ids) in enumerate(jobs):
        gdn = i if opt.gdn_handoff else opt.gdn
        row_mode = i if opt.rows_handoff else 0
        folder = root / str(i)
        folder.mkdir(mode=0o700)
        log = run(root, revision, f"interval-{i}", [sys.executable, "-B", __file__, opt.case, "--worker",
                  folder, "--mode", str(mode), "--ids", str(ids), *extra], CASES[opt.case][2], PATH=benchmark_path(),
                  STRATA_QWEN4_PREFILL_ROWS=str(row_mode),
                  STRATA_QWEN4_PREFILL_ID_CHECK=str(ids), STRATA_QWEN4_PREFILL_LEDGER="1" if opt.ledger else "0",
                  STRATA_QWEN4_PREFILL_REUSE=str(opt.reuse), STRATA_QWEN4_PREFILL_PROJECT=str(opt.project),
                  STRATA_QWEN4_PREFILL_FENCE=str(opt.fence), STRATA_QWEN4_PREFILL_GDN=str(gdn),
                  STRATA_QWEN4_PREFILL_PROBE=str(mode), STRATA_QWEN4_PREFILL_REPORT="1",
                  STRATA_QWEN4_LM_MAX_W="40960", STRATA_ESIMD_LV="2", STRATA_COPY_ENGINE="0", **settings)
        result, = [json.loads(s[7:]) for s in log.splitlines() if s.startswith("result ")]
        require(result["cbwr"] == settings.get("MKL_CBWR"), "CNR receipt")
        require((result["mode"], result["ids"]) == (mode, ids), "observer mode")
        require((result["fence"], result["gdn_mode"]) == (opt.fence, gdn), "prefill settings")
        require(result["row_mode"] == row_mode, "prefill rows mode")
        require(result["reuse"] == opt.reuse, "split reuse")
        require(result["project"] == opt.project and bool(result["projections"]) == bool(opt.project),
                "projection selection")
        results.append(result)
        ref = results[0]
        require(len(result["ledger"]) == (40 if opt.ledger else 0), "ledger selection")
        if opt.ledger:
            match_projections(ref["projections"], result["projections"])
            match_ledger(ref["ledger"], result["ledger"])
        if opt.project and opt.case == "edge":
            check_edge_projection(result["ledger"])
        check_control(opt.case, result)
        if opt.gdn_handoff:
            require(result["trace"] and handoff_work(result["trace"]) == handoff_work(ref["trace"]),
                    "GDN handoff work changed")
        for field in ("token", "state", "live", "slots", "plan"):
            require(result[field] == ref[field], ("observer perturbation", field))
        if opt.rows_handoff or opt.count_pair or opt.verify_ids or (opt.ledger and mode == 1):
            require(result["trace"] == ref["trace"], "input transfer changed routing or work")
        print(i, mode, ids, result["pp_ms"], result["slots"], result["free"], result["plan"], flush=True)
        if mode in (2, 3):
            for a, b in zip(results[1]["trace"], result["trace"], strict=True):
                require(a["experts"] == b["experts"] and a["window"] == b["window"], "expert membership or route changed")
                for x, y in zip(a["detail"], b["detail"], strict=True):
                    require(all(x[k] == y[k] for k in GDN), "observer changed recurrence")
                for x, y in zip(a["layers"], b["layers"], strict=True):
                    require(all(x[k] == y[k] for k in x if k not in TIMES), "observer changed work")
                print("sweep", b["sweep"], {k: sum(l[k] for l in b["layers"]) for k in
                      (*TIMES, "h2d", "copies", "calls", "gpairs", "ref", "reg33", "wide", "lv2")}, flush=True)
    if opt.rows_handoff:
        print("prefill row handoff PASS", flush=True)
        return
    if opt.gdn_handoff:
        print("GDN handoff PASS", flush=True)
        return
    if opt.count_pair:
        print("prefill count pair PASS", opt.ledger, results[0]["cbwr"], flush=True)
        return
    if opt.ledger:
        print("prefill ledger PASS", opt.ledger, flush=True)
        return
    if opt.verify_ids:
        print("input verification PASS", flush=True)
        return
    mean = (ref["pp_ms"] + results[-1]["pp_ms"]) / 2
    ratios = [r["pp_ms"] / mean for r in results]
    require(all(abs(r - 1) <= 0.10 for r in ratios), ("observer or baseline drift", ratios))
    print("attribution PASS", ratios)


if __name__ == "__main__":
    main()
