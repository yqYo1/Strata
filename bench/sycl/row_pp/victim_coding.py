"""Check one sealed serial TG comparison across a shared three-task Pi session."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bytes_coding as coding
import victim_proof as proof
from bytes_coding import LOCK, ROOT, check, git, public

ORDER = (0, 4, 4, 0)


def guard():
    for path in (Path(__file__).resolve(), Path(coding.__file__).resolve()):
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))), path)
    # This validates the old executable and its service before accepting
    # the independently authenticated trial worker. Both use the same CLI.
    public.verify(coding.pp_link.CAPACITY)
    proof.guard()
    return coding.suite.verify_clients()


def evidence(data, passes, code):
    get = lambda name, count: public.live.numbers(data, rb"^" + name + rb" (\d+)"*count + rb"$")
    rank = get(b"ROWDF2TOP", 3)
    logs = get(b"ROWVICTIMS", 12)
    wide, mid = get(b"ROWWIDE", 4), get(b"ROWMID", 7)
    check(len(logs) == len(passes) == data.count(b"ROWVICTIMS "), "TG observation count")
    check(len(wide) == data.count(b"ROWWIDE ") and len(mid) == data.count(b"ROWMID ")
          and all(16384 < n <= 32768 and on <= 1 and (not on or w == n)
                  and 0 < w <= n and tc == 2048 for n, on, w, tc in wide)
          and mid == [(2, 40, 65863680, 294912, 15360, 5120, 40)]*sum(r[1] for r in wide),
          ("wide PP coverage", wide, mid))
    proof.fitted.shift.shift_coverage(data, False, ())
    check(not re.search(rb"^(?:ROWPUBLISHED |ROWADJACENT |Q4 residency checked |ROWEND$)", data, re.M),
          "unplanned diagnostic")
    check(len(rank) == data.count(b"ROWDF2TOP ") > 0
          and all(m == (code & 3) and n == 248320 and 1 <= rows <= 7 for m, n, rows in rank),
          ("rank configuration", rank[:8]))
    print("coding rank", code, len(rank), sorted(set(rank)), "wide PP", wide, flush=True)
    receipts = 0
    for i, (p, values) in enumerate(zip(passes, logs, strict=True)):
        action, windows, batches, copies, verified, size, live, groups, entries, avoided, saved, clear = values
        # At a drafted EOS one window may not emit an extra target token.
        check(action == code >> 2 and windows - (p["generated"] - p["hits"]) in (0, 1)
              and (windows == p["generated"] - p["hits"] or p["hits"] > 0)
              and p["hits"] <= p["offers"] <= 7*windows, ("coding windows", i, values))
        check(not any((verified, groups, entries, avoided, saved)), "TG readback")
        if not action or windows < 64 or p["size"] > 130048:
            check(not any(values[2:]), "TG disabled or outside lease")
        if copies:
            receipts += 1
            check(0 < batches <= max(0, windows-63) and batches <= copies <= 96*batches and
                  copies*1677312 <= size <= copies*1939456 and 0 <= live <= windows-64 and
                  clear >= 0, "leased bytes")
        else:
            check(not any(values[2:]), "empty lease")
        print("coding lease", i, *values, flush=True)
    print("coding active requests", code, receipts, len(passes), flush=True)


def trial(_, ids, overlay, *, mask, identity):
    guard()
    check(mask in ORDER, "TG comparison")
    stage = proof.Stage(mask, None, False, {})
    env = dict(STRATA_ROW_TG_RANK=str(mask & 3), STRATA_ROW_TG_VICTIMS=str(mask >> 2),
               STRATA_ROW_PP_MID="2", STRATA_QWEN4_LM_MAX_W="32768",
               STRATA_ROW_PP_SHIFT="5", STRATA_ROW_PP_SHIFT_CHECK="0")
    coding.session(overlay, identity, policy=stage, stage=proof.work(),
                   environment=env, mask=5, width=32768,
                   inspect=lambda data, passes: evidence(data, passes, mask))
    guard()


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("serial coding comparison")
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(45000)
        coding.compare(guard(), "serial", ORDER, trial)
        signal.alarm(0)
