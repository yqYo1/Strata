"""Host-side decision and evidence checks for Qwen4 prefill QSA."""
import contextlib
import io
import unittest
from qsa import ARMS, ORDERS, QSA, gates, receipt


class QSAChecks(unittest.TestCase):
    def setUp(self):
        stream = contextlib.redirect_stdout(io.StringIO())
        stream.__enter__()
        self.addCleanup(stream.__exit__, None, None, None)

    def test_candidate_coverage_and_bounds(self):
        line = ("Q4QSA mask=15 check=1 rows=49018 select=490180 attn=490180 direct=20510 "
                "packed=300000 full=169670 retained=200000000 rel=0.0002 peak=0.001")
        receipt(line, 15, True)
        for bad in (line + "\n" + line, "", line.replace("check=1", "check=0"),
                    line.replace("169670", "169669"), line.replace("200000000", "500000000"),
                    line.replace("20510", "20511"), line.replace("490180", "490179"),
                    line.replace("0.0002", "nan"), line.replace("0.001", "0.008")):
            with self.assertRaises(RuntimeError):
                receipt(bad, 15, True)
        with self.assertRaises(RuntimeError):
            receipt(line, 15, False)
        baseline = ("Q4QSA mask=0 check=0 rows=49018 select=0 attn=0 direct=0 "
                    "packed=0 full=0 retained=0 rel=0 peak=0")
        receipt(baseline, 0, True)
        for mask in (1, 2, 3):
            receipt(baseline.replace("mask=0 check=0", f"mask={mask} check=1")
                    .replace("attn=0", "attn=490180"), mask, True)

    def test_causal_list_coverage(self):
        def sample(mask, packed, size=513, direct=20510):
            return (f"Q4QSA mask={mask} check=1 rows=49018 select=490180 attn=0 direct={direct} "
                    f"packed={packed} full={490180-direct-packed} retained={size*packed} rel=0 peak=0")
        receipt(sample(4, 0), 4, True)
        receipt(sample(12, 40930), 12, True)
        receipt(sample(12, 469670, 1536), 12, True)
        for mask, bad in ((4, sample(4, 1)), (12, sample(12, 0)), (12, sample(12, 40929)),
                          (12, sample(12, 40930, 512)), (12, sample(12, 40930, direct=20511))):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                receipt(bad, mask, True)

    def test_audit_only_report_and_complete_orders(self):
        for order in ORDERS:
            self.assertEqual(sorted(order), sorted(ARMS))
        for mask in ARMS.values():
            cfg = QSA(65536, 40960, 0, mask)
            self.assertEqual(cfg.settings(False), {"STRATA_QWEN4_PREFILL_QSA": str(mask)})
            self.assertEqual(cfg.settings(True)["STRATA_QWEN4_QSA_CHECK"], str(int(mask != 0)))
        with self.assertRaises(RuntimeError):
            QSA(65536, 40960, 0, 8).settings(True)

    def test_metrics_and_repeats_are_independent(self):
        groups = [{k: [dict(prompt_ms=100 - v, ttft_s=100 - v) for _ in range(2)]
                   for k, v in ARMS.items()} for _ in ORDERS]
        self.assertTrue(all(gates(groups).values()))
        groups[0]["G"][1]["ttft_s"] = 120
        self.assertTrue(gates(groups)["FG"])
        groups[1]["G"][1]["ttft_s"] = 120
        self.assertFalse(gates(groups)["FG"])
        self.assertTrue(gates(groups)["AF"])


if __name__ == "__main__":
    unittest.main()
