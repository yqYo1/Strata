"""Receipt and independent decision checks for Qwen4 prefill windows."""
import contextlib
import io
import unittest

from compare import check_slots
from sweeps import ARMS, Sweep, compare, expected_window


class Window(unittest.TestCase):
    def test_context_placement(self):
        for ctx, slots in ((65536, 2244), (131072, 2181)):
            expected = Sweep(ctx, 40960, 0).initial_slots
            self.assertEqual(expected, slots)
            log = (f"expert cache {slots} slots\n"
                   f"pre-filled {slots} of {slots} slots from the profile, slot 0 verified")
            check_slots(log, expected)
            for bad in (log + log, log.replace(str(slots), "1", 1),
                        log.replace(f"pre-filled {slots}", "pre-filled 1"),
                        log.replace(f"of {slots}", "of 1"), log.replace("verified", "lost")):
                with self.assertRaises(RuntimeError):
                    check_slots(bad, expected)

    def test_shapes(self):
        cases = ((49018, [40960, 24576, 49018, 49018]),
                 (81920, [40960, 40960, 57344, 40960]),
                 (81921, [40960, 28672, 57344, 43008]),
                 (98037, [40960, 32768, 57344, 49152]),
                 (1048576, [40960, 40960, 57344, 55296]))
        for n, expected in cases:
            with self.subTest(n=n):
                self.assertEqual([expected_window(n, *arm) for arm in ARMS.values()], expected)

    def test_admission(self):
        log = """DFlash2 drafter on
selector codebooks: Q4_0 rows
PLE table locked in RAM
Q4 prefill calls=0 begin=0 count=0 route=none width=0 chunk=0 slots=0 capacity=0 refilled=0
strata serve: prompt 45 tokens = 0 reused + 45 read in 700 ms
strata trace: lent 1301 slots for qwen4 layer-major (W=49152, T_c=2048) in 1.2 ms
strata trace: qwen4 layer-major: n=98037 W=49152 sweeps=2 T_c=2048 r=fp32 borrowed=2650 MiB
strata trace: refilled 1301 slots on 1 stage(s) in 933.0 ms
Q4 prefill calls=1 begin=0 count=98037 route=layer width=49152 chunk=2048 slots=1301 capacity=2900000000 refilled=1301
"""
        sample = dict(read_tokens=98038, client_interval=dict(request_begin_monotonic_ns=1,
                      first_output_monotonic_ns=2, request_end_monotonic_ns=3))
        def validate(text, trace=True):
            Sweep(131072, 81920, 1).validate(text, [dict(sample)], 57344, trace)

        with contextlib.redirect_stdout(io.StringIO()):
            validate(log)
            validate("\n".join(s for s in log.splitlines() if "trace:" not in s), trace=False)
        with self.assertRaises(RuntimeError):
            validate(log, trace=False)
        for a, b in (("r=fp32", "r=bf16"), ("1301 slots on", "1300 slots on"), ("refilled=1301", "refilled=1300"),
                     ("sweeps=2", "sweeps=3"), ("capacity=29", "capacity=11"), ("route=layer", "route=ordinary"),
                     ("width=49152", "width=57344"), ("count=98037", "count=98036"), ("begin=0", "begin=1"),
                     ("selector codebooks: Q4_0", "selector codebooks: bf16")):
            with self.subTest(a=a), self.assertRaises(RuntimeError):
                validate(log.replace(a, b))

    def test_first_and_later_both_required(self):
        groups = [{arm: [dict(prompt_ms=value, ttft_s=value) for _ in range(2)]
                   for arm, value in zip("ABCD", (4, 3, 2, 1), strict=True)} for _ in range(4)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(all(compare(groups).values()))
            for group in groups[:2]:
                group["D"][1]["ttft_s"] = 2
            self.assertEqual(compare(groups), {"AB": True, "AC": True, "BD": True, "CD": False, "AD": True})


if __name__ == "__main__":
    unittest.main()
