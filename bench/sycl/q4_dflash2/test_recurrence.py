"""Negative controls for the counted Unbound recurrence comparison."""
from contextlib import redirect_stdout
import io
import json
import unittest

from recurrence import CAP, MODES, ORDERS, TOKENS, Recurrence, compare, timing_verdict

CASE = Recurrence(65536, TOKENS, 0, 2)
SERVER = """Intel(R) Arc(TM) B570 Graphics
DFlash2 drafter on
PLE table locked in RAM
selector codebooks: Q4_0 rows
strata serve: prompt 45 tokens = 0 reused + 45 read
Q4 prefill calls=0 begin=0 count=0 route=none width=0 chunk=0 slots=0 capacity=0 refilled=0
Q4 prefill calls=1 begin=0 count=33184 route=layer width=33184 chunk=2048 slots=970 capacity=1900000000 refilled=970
"""


def request():
    return dict(read_tokens=TOKENS, prompt_tokens=TOKENS, reused_tokens=0, request_sha256="a" * 64,
                client_interval=dict(request_begin_monotonic_ns=1, first_output_monotonic_ns=2,
                                     request_end_monotonic_ns=3))


class TestRecurrence(unittest.TestCase):
    def test_native(self):
        env = {f"{k}={v}".encode() for k, v in CASE.settings(False).items()}
        for extra in (set(), {b"STRATA_DF2_RING_LOG=0"}):
            with self.assertRaises(RuntimeError):
                CASE.inspect_native(env | extra, False)
        env.add(b"STRATA_DF2_RING_LOG=1")
        CASE.inspect_native(env, False)
        CASE.inspect_native(env, True)
        for key in ("STRATA_GDN_XE", "STRATA_GDN_REC_HEADS", "STRATA_QWEN4_PREFILL_DQ4K",
                    "STRATA_SYCL_GDN_PREFILL_REG_QK", "STRATA_DF2_LOG_MIB"):
            with self.assertRaises(RuntimeError):
                CASE.inspect_native(env | {(key + "=1").encode()}, False)
        for mode in (0, 1):
            with self.assertRaises(RuntimeError):
                Recurrence(65536, TOKENS, 0, mode).inspect_native(env, False)

    def test_dispatch(self):
        CASE.validate(SERVER, [request()], CAP, False)
        for broken in (SERVER.replace("33184", "33183"), SERVER.replace("layer", "ordinary"),
                       SERVER.replace("chunk=2048", "chunk=4096"), SERVER + "Q4SUB ", SERVER + "device lost",
                       SERVER + "the log is off", SERVER + "strata dflash2 ring: request",
                       SERVER.replace("refilled=970", "refilled=900")):
            with self.assertRaises(RuntimeError):
                CASE.validate(broken, [request()], CAP, False)
        with self.assertRaises(RuntimeError):
            CASE.validate(SERVER, [dict(request(), reused_tokens=1)], CAP, False)
        with self.assertRaises(RuntimeError):
            CASE.validate(SERVER.replace("33184", "33185"),
                          [dict(request(), read_tokens=33186, prompt_tokens=33186)], CAP, False)

    @staticmethod
    def groups():
        return [{arm: [dict(prompt_ms=100 - MODES[arm], ttft_s=10 - MODES[arm]) for _ in range(2)]
                 for arm in order} for order in ORDERS]

    def test_verdict(self):
        for ba in (False, True):
            for cb in (False, True):
                for ca in (False, True):
                    gates = dict(BA=ba, CB=cb, CA=ca)
                    with redirect_stdout(io.StringIO()) as out:
                        status = timing_verdict(gates)
                    self.assertEqual(status, 0 if ba and cb and ca else 3)
                    label, result = out.getvalue().split(" ", 1)
                    self.assertEqual(label, "timing_verdict")
                    self.assertEqual(json.loads(result), dict(contrasts=gates, eligible=dict(B=ba, C=cb and ca)))
        for invalid in ({"BA": True}, dict(BA=1, CB=True, CA=True), dict(BA=True, CB=True, CA=None)):
            with self.assertRaises(RuntimeError):
                timing_verdict(invalid)

    def test_all_metrics_required(self):
        for arm in ("B", "C"):
            for pos in (0, 1):
                for name in ("prompt_ms", "ttft_s"):
                    groups = self.groups()
                    for g in groups[:3]:
                        g[arm][pos][name] = g["A"][pos][name]
                    with redirect_stdout(io.StringIO()):
                        gates = compare(groups)
                    self.assertFalse(gates[arm + "A"])

    def test_contrasts(self):
        with redirect_stdout(io.StringIO()):
            groups = self.groups()
            self.assertEqual(compare(groups), dict(BA=True, CB=True, CA=True))
            for group in groups[:3]:
                group["C"][1]["ttft_s"] = 9
            self.assertEqual(compare(groups), dict(BA=True, CB=False, CA=True))
            groups[0]["B"][0]["prompt_ms"] = float("nan")
            with self.assertRaises(RuntimeError):
                compare(groups)
            with self.assertRaises(RuntimeError):
                compare(self.groups()[:-1])


if __name__ == "__main__":
    unittest.main()
