"""Pin the two-format state checker and the four completed QSA 4 pilot sequences."""

import json
import os
from pathlib import Path
import sys

import front_kv_build as build
import front_probe as baseline
from front_probe import ROOT, check, s, unit

REVISION = "db89a22be8f5636acf88e425871e8a1f8fecc383"
PRODUCTS = {
    "dflash2.cpp": [
        62615,
        "83c6e5bd9eb431c53d6066fbbf1c001b4fdfbb1e7b67bc9d721a7e1cdda58f8f"
    ],
    "dflash2.dp.cpp": [
        72399,
        "0e267e7a198ee87707cf2014240b60a92aedaa4270697ee505f9129e4ab935bb"
    ],
    "dflash2.dp.o": [
        1218624,
        "6c16052dd763b6f2b2f15e4bf05c1f559feae073b42516c03fa9dc42ea55dff5"
    ],
    "dflash2.o": [
        311552,
        "df38c069df5dd828f25bcf4270d4abca6aad9b3c0594ffdc83e7a9e5259f172f"
    ],
    "expert_source.cpp": [
        194528,
        "988fb91ad61853ba61b915e5a92bde38cbbb528a1f4f9d6879948978638a1bbc"
    ],
    "expert_source.o": [
        480696,
        "ea0d383f14687f477b3fa6efd6d8dc539715dcedfcf050bd6984faf6a3bf5a87"
    ],
    "generate.cpp": [
        1042563,
        "aa7aed9f1b51ace074832a6a699f2bbe4e50dba9752da8ecf42ccf16f20feef4"
    ],
    "generate.o": [
        2463040,
        "451bbed643e3492b818e017c4f3050c3e50da42e344cc4f53123906d8051cbc3"
    ],
    "prefill.cpp": [
        555055,
        "917a524f50de8091c9419c7a9cb095251872f5bc1365eb98dbd2114035974202"
    ],
    "prefill.o": [
        1623280,
        "72817e0f99a5e25c6230ee38f431d1d3b5b50c6dc098542a6ed2e250b6cd4e1d"
    ],
    "qsa_prompt_attn_esimd.dp.cpp": [
        63082,
        "9b408a9b82d8f9e279e89b9a206084b487e31a6c1b4ef2912d1cc64eeb2ca17d"
    ],
    "qsa_prompt_attn_esimd.dp.o": [
        1362824,
        "e7607bc0810c18ce4aadf79e39fbdfc2232c0a11022f94be6841cd37d01a7d90"
    ],
    "strata": [
        172710856,
        "3048a90614d0037b6e4f61c1cf507771ac1b1af13991e1e2fe98b0a16634395f"
    ]
}
# QSA 4 before the diagnostic-only rebuild. Each record includes the raw
# aligned score hash, six live fields + 30 GDN tags, and draft schedule.
PILOTS = {
    (1, 1): "773ba0e9e6c31b077ed76e8eb45c2d00e5ce0bbdfcef4c7748f53907759e409b",
    (1, 4): "ee062cd7a2297a78d8c9b61436f3cf010cf3e77f35e16037a39cc812583a6f35",
    (0, 1): "ddae07f59198baf5f82793209bebe78a1c13d93637d2a6ff8faa878ec563b4dc",
    (0, 4): "5ced49369878d1ed2fa3226c653cacf06ecd0ec8409661b6bfaaad4e68ddf918",
}


def work():
    path = Path(os.environ["STRATA_ROW_KV_WORKER"]).resolve(strict=True)
    check(path != baseline.work(), "distinct state diagnostic")
    return path


def guard(*, full):
    source = Path(__file__).resolve()
    key = str(source.relative_to(ROOT))
    check(source.read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + key), key)
    build.identity(work(), REVISION, PRODUCTS, full=full)
    if full:
        baseline.fitted.shift.verify_dispatch(work())
        for name in PRODUCTS:
            if name.endswith(".cpp") and name != "generate.cpp":
                check(PRODUCTS[name] == baseline.PRODUCTS[name], name)


def compare(mode, count, rows, primers):
    check(len(rows) == 6 and len(primers) == 4, "short pilot request counts")
    values = [(s.BYTE(scores), state, schedule) for scores, state, schedule, _ in rows + primers]
    actual = s.BYTE(json.dumps(values, separators=(",", ":")).encode())
    check(PILOTS[mode, count] == actual, ("changed NVFP4 pilot", mode, count, actual))
    print("KV pilot", mode, count, actual, flush=True)
