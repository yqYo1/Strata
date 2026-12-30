"""Cold row-v1 PP replay and phase accounting. No worker selection here."""

import hashlib
import re
import live_mixed as live
from row_service import exchange_pairs
from run import check

BASE_IDS = "e44d41050f9972d447ad548c4aab94026878859cee40218f742f72e70e2b139b"
BASE_STATE = (
    b"6f122b8c1a897d4b dabdf1d8af8f8734 54ae5c1ddad0dbee 2b74bc8d49f2bb33 77caa0664e514017 14520,4716"
)


def request():
    wire = live.context.route.request()
    check(
        hashlib.sha256(wire).hexdigest()
        == "28c36909aa72d1221232be2e7a1e528f077760432937eaa93b97410e3985b16d",
        "summary source",
    )
    ids = wire.splitlines()[0].split()[-1]
    check(len(ids.split(b",")) == 32769, "input extent")
    return "GEN 128 temperature=0 " + ids.decode()


def arguments(work, audit):
    args, child = live.options(work, live.packed.ORIGINAL, False, True)
    child.pop("STRATA_ROW_CHECK_SLOTS")
    child["STRATA_WATCHDOG_S"] = "150"
    if not audit:
        for key in (
            "STRATA_ROW_CHECK_COPY",
            "STRATA_QWEN4_RES_CHECK",
            "STRATA_ROW_CHECK_POLICY",
            "STRATA_QWEN4_DECODE_ROUTES",
            "STRATA_STATE_HASH",
            "STRATA_STATE_HASH_GDN",
            "STRATA_TRACE",
            "STRATA_QWEN4_DECODE_WINDOWS",
            "UR_ENABLE_LAYERS",
            "STRATA_DOORBELL_CHECK",
        ):
            del child[key]
    return args, child


def placement(frame, *, expected=(78, 151)):
    windows = live.numbers(
        frame,
        rb"^strata qwen4 decode window: position=(\d+) generated=(\d+) "
        rb"width=(\d+) accepted=(\d+) committed=(\d+)$",
    )
    new = 0
    for pos, generated, width, accepted, take in windows:
        check(
            pos == 32768 + new
            and generated == new
            and 1 <= take == accepted + 1 <= width <= min(8, 128 - new),
            "window budget",
        )
        new += take
    accepted, offered = expected
    check(new == 128 and len(windows) == new - accepted
          and sum(w[2] - 1 for w in windows) == offered, "window coverage")
    routes = re.findall(rb"^Q4 routes (\d+) (\d+)((?: [0-9a-f]{4})+)$", frame, re.M)
    widths = [4] + [w[2] for w in windows]
    check(len(routes) == len(widths) * 40, ("actual placements", len(routes)))
    expected = []
    groups = 0
    for i, (layer, w, items) in enumerate(routes):
        values = [int(v, 16) for v in items.split()]
        check(
            int(layer) == i % 40
            and int(w) == widths[i // 40]
            and len(values) == 8 * int(w)
            and max(values) < 512,
            ("route", i, layer, w),
        )
        groups += int(any(v >= 256 for v in values))
        if i % 40 == 39:
            expected.append((i // 40 + 1, groups))
    check(
        live.numbers(frame, rb"^ROWGPU visits=(\d+) groups=(\d+)$") == expected
        and frame.count(b"ROWWORDS 2\n") == frame.count(b"ROWREPORT 1\n") == 1,
        "GPU coverage",
    )
    (policy,) = live.numbers(frame, rb"^ROWAUTO (\d+) (\d+) (\d+) (\d+) (\d+)$")
    high = batches = 0
    for i in range(1, len(windows) + 1):
        recent = windows[max(0, i - 16):i]
        hits = sum(w[3] for w in recent)
        wide = i >= 8 and hits >= 4 * len(recent) and 20 * hits >= 17 * sum(w[2] - 1 for w in recent)
        high += wide
        batches += wide or i % 4 == 0
    check(policy[:3] == (len(windows), high, batches), ("exchange policy", policy))
    swaps = re.findall(rb"^Q4 swap (.*)$", frame, re.M)
    victims = re.findall(rb"^ROWVICTIM (.*)$", frame, re.M)
    check(len(swaps) == len(victims) == len(exchange_pairs(frame)) > 0, "swap trace")
    trace = (windows, routes, victims, swaps, policy)
    print("route hashes", *(hashlib.sha256(repr(part).encode()).hexdigest() for part in trace), flush=True)
    return trace


def window_bytes(rows, kv="nvfp4"):
    # The G25 T_c=2048 FP32 path adds one guard per bank and
    # rounds each row bank allocation independently to 256 bytes.
    strides = (8192 * 4, 2048 * 2, 2048 * 4, 4 * 4, 8 * 4, 8 * 4)

    def banks(n):
        return sum(256 * (1 + (n * s + 255) // 256) for s in strides)

    check(kv in ("nvfp4", "int8"), "KV storage")
    base = 1766099968 - banks(8192) + ((480 << 20) if kv == "int8" else 0)
    return base + banks(rows), base + 4096 + rows * sum(strides)


def account(profile, frame, lengths, *, planes=7, kv="nvfp4", qsa=5):
    check(
        re.findall(rb"^ROWREAD (.*)$", frame, re.M) == [b"0 32764 layer", b"32764 32768 verify"],
        "prompt segmentation",
    )
    parts = live.numbers(frame, rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ")
    check(qsa in (4, 5) and (kv == "nvfp4" or qsa == 4), "attention and KV")
    check(parts == [(qsa, n, 10 * n, 10 * n if qsa == 5 else 0) for n in lengths], "dispatch")
    check(
        live.numbers(frame, rb"^ROWPLANES (\d+) (\d+)$") == [(planes, n * 8 * 40) for n in lengths],
        "MoE row coverage",
    )
    (boundary,) = live.numbers(
        frame, rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$"
    )
    bridge = live.numbers(frame, rb"^ROWBRIDGE (\d+) (\d+)$")
    spans = live.numbers(frame, rb"^ROWPPARENA (\d+) (\d+) (\d+)$")
    traffic = live.numbers(
        frame, rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=\d+ valid=1$"
    )
    n = lengths[0]
    exact, fit = window_bytes(n, kv)
    check(
        window_bytes(2049)[0] == 1488830208 and window_bytes(32764) == (2875182080, 2875184320),
        "independent workspace",
    )
    # The fit veto concerns the maximum allowed loan, not the final
    # minimal suffix. The 85% ceiling is the lower of both defaults.
    slots = boundary[2]
    check(
        slots == 2018
        and boundary[-1] == exact
        and profile.offset[slots] - profile.offset[slots - 85 * slots // 100] >= fit,
        ("row window requirements", n, exact, fit, boundary),
    )
    layout = profile.audit(live.BUDGET, boundary, bridge, spans, traffic)
    if kv == "int8":
        check(lengths == (16384, 16380) and layout["first"] < 894
              and layout["loan"] > 1124 and layout["sent"] > 18027282432, "int8 staging")
    elif lengths == (16384, 16380):
        check(
            layout["sent"] == 18027282432 and layout["first"] == 894 and layout["loan"] == 1124, "16K loan"
        )
    else:
        check(
            lengths == (32764,) and layout["loan"] > 1124 and layout["sent"] < 2 * 18027282432,
            "wide window",
        )
    check(
        boundary[2] == 2018
        and len(traffic) == len(lengths)
        and live.numbers(frame, rb"^ROWUPLOAD (\d+) (\d+) (\d+)$")
        == [(2, 40, layout["sent"])] * len(lengths)
        and live.numbers(frame, rb"^ROWOWNERS (\d+) (\d+)$") == [(layout["first"], 0)] * len(lengths),
        "BCS2 placement",
    )
    check(
        live.numbers(
            frame,
            rb"^Q4 prefill calls=1 begin=0 count=32764 route=layer width="
            + str(lengths[0]).encode()
            + b" "
            + rb"chunk=2048 slots=(\d+) capacity=(\d+) refilled=(\d+)$",
        )
        == [(layout["loan"], layout["capacity"], layout["loan"])],
        "refill",
    )
    return layout


def cold(session, wire, profile, audit, lengths, *, planes=7, kv="nvfp4", qsa=5, witness=None, observe=None):
    lines, _ = session.read(b"ROWEND", wire)
    frame = session.frame()
    layout = account(profile, frame, lengths, planes=planes, kv=kv, qsa=qsa)
    (done,) = [line.split() for line in lines if line.startswith(b"DONE ")]
    ids = [line.split()[1] for line in lines if line.startswith(b"T ")]
    check(
        lines[-1].split() == done
        and int(done[1]) == len(ids) == 128
        and int(done[2]) == int(done[14]) == 32769
        and int(done[8]) == 0
        and done[5] == b"length",
        "generation",
    )
    counts = tuple(map(int, done[6:8]))
    target = hashlib.sha256(b",".join(ids)).hexdigest()
    check(0 <= counts[0] <= counts[1] and counts[1] > 0, "proposal accounting")
    if observe is not None:
        observe(frame, counts, tuple(map(int, ids)), target)
    if kv == "nvfp4":
        check(target == BASE_IDS, ("target IDs", target, counts))
        check(counts == (78, 151), ("draft counts", counts))
    else:
        print("KV target", target, *counts, flush=True)

    check(
        not re.search(
            rb"Engine reset|GuC error|GPU (hang|reset|fault)|device lost|ZE_RESULT_ERROR", frame, re.I
        ),
        "engine",
    )
    phases = re.findall(rb"^ROWPROCESS (pp|refill|gap|tg) (\d+) (\d+) (\d+) (\d+) (\d+)$", frame, re.M)
    clocks = [tuple(map(int, r[1:])) for r in phases]
    check([v[0] for v in phases] == [b"pp", b"refill", b"gap", b"tg"], "phase clocks")
    (cost,) = map(int, re.findall(rb"^ROWPROCESS read_ns (\d+)$", frame, re.M))
    check(
        0 < cost < 10 * min(clocks[0][0], clocks[3][0]) and min(clocks[0][0], clocks[3][0]) >= 1_000_000,
        "interval length and read overhead",
    )
    drift = (sum(v[0] for v in clocks[:2]) / 1000 - float(done[3]), clocks[3][0] / 1000 - float(done[4]))
    print("clock residual ms", drift, "read ns", cost, flush=True)
    check(max(map(abs, drift)) < 10, "phase clock mismatch")
    state = None
    if audit:
        (rows,) = re.findall(rb"^strata serve: STATE_HASH L=32896 (.*)$", frame, re.M)
        hashes = dict(field.split(b"=") for field in rows.split())
        state = b" ".join(hashes[key] for key in (b"gdn", b"ple", b"tail", b"pooled", b"kv", b"ple_prev"))
        (layers,) = re.findall(rb"^strata serve: STATE_HASH_GDN (.*)$", frame, re.M)
        check((kv == "int8" or state == BASE_STATE) and len(layers.split()) == 30, "audit state")
        check(frame.count(b"ROWCOPY checked=19524485120\n") == len(lengths), "sweep readback")
        pairs = exchange_pairs(frame)
        tables = live.numbers(frame, rb"^Q4 residency checked entries=(\d+) occupied=(\d+)$")
        print(
            "control",
            state.decode(),
            hashlib.sha256(layers).hexdigest(),
            "planned",
            len(pairs),
            sum(i != j for i, j in pairs),
            "checked",
            len(tables),
            flush=True,
        )
        check(
            (kv == "int8" or (len(pairs) == 192 and sum(i != j for i, j in pairs) == 180
                              and len(tables) == 12))
            and tables and all(t == (10240, 2018) for t in tables),
            "cache activity",
        )
        state = (state, layers, placement(frame, expected=counts))
    else:
        check(
            not any(
                tag in frame
                for tag in (
                    b"ROWPLE ",
                    b"STATE_HASH",
                    b"ROWCOPY ",
                    b"ROWPACK ",
                    b"ROWPOOL ",
                    b"ROWQVISITS ",
                    b"ROWQDIFF ",
                    b"ROWREFILL ",
                )
            ),
            "unexpected observer",
        )
    print("cold", layout, clocks, flush=True)
    if witness is not None:
        witness.append(((target, *counts, tuple(map(int, ids))), clocks, layout))
    return state, frame, clocks[0][0] + clocks[1][0]
