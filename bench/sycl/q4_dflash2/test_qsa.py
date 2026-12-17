"""Host-side decision and evidence checks for Qwen4 prefill QSA."""
import contextlib
import io
import unittest
from qsa import ARMS, ORDERS, PAIRS, QSA, eligible, gates, receipt, stages


class QSAChecks(unittest.TestCase):
    def setUp(self):
        stream = contextlib.redirect_stdout(io.StringIO())
        stream.__enter__()
        self.addCleanup(stream.__exit__, None, None, None)

    def test_exact_crossover(self):
        from service import qsa_design, qsa_decisions
        arms, orders, pairs = qsa_design(True)
        self.assertEqual([ARMS[a] for a in arms], [0, 1, 4, 5])
        for order in (*orders, *zip(*orders)):
            self.assertEqual(sorted(order), list("ABEI"))
        self.assertEqual(pairs, ("AB", "AE", "AI", "BI", "EI"))
        groups = [{k: dict(prompt=10-i, ttft=11-i, tg=20+i, wall=12-i)
                   for i, k in enumerate(arms)} for _ in orders]
        self.assertEqual(qsa_decisions(groups, True)["EI"]["prompt"], (7/8, 4))
        with self.assertRaises(RuntimeError):
            qsa_decisions(groups)

    def test_generation_crossover(self):
        from service import QSA_ORDERS, qsa_decisions
        for order in (*QSA_ORDERS, *zip(*QSA_ORDERS)):
            self.assertEqual(sorted(order), list("ABCD"))
        groups = [{k: dict(prompt=10-i, ttft=11-i, tg=20+i, wall=12-i)
                   for i, k in enumerate("ABCD")} for _ in QSA_ORDERS]
        groups[0]["D"]["tg"] = 11
        results = qsa_decisions(groups)
        self.assertEqual(results["AD"]["tg"], (23/20, 3))
        self.assertEqual(results["AD"]["prompt"], (.7, 4))
        with self.assertRaises(RuntimeError):
            qsa_decisions(groups[:-1])

    def test_progress_requires_ordered_completions(self):
        lines = []
        for layer in range(3, 40, 4):
            for start, n in ((0, 2048), (2048, 1)):
                for step in ("pages", "mapped"):
                    lines.append(f"Q4Stage {step} layer={layer} start={start} rows={n}")
                for v in (0, 2):
                    lines.append(f"Q4Stage enter variant={v} rows={n}")
                    lines.append(f"Q4Stage complete variant={v} rows={n}")
        stages("\n".join(lines), 2, 2049, 2048)
        for bad in (lines[:-1], lines[1:], lines[:2]+lines[3:4]+lines[2:3]+lines[4:], lines+lines):
            with self.assertRaises(RuntimeError):
                stages("\n".join(bad), 2, 2049, 2048)
        with self.assertRaises(RuntimeError):
            stages("\n".join(lines), 0, 2049, 2048)

    def test_candidate_coverage_and_bounds(self):
        line = ("Q4QSA mask=15 check=1 rows=49018 select=490180 attn=490180 direct=20510 "
                "packed=300000 full=169670 retained=200000000 pruned=250000 removed=600000000 "
                "mapped=490180 exact=1960720 pv=980360 rel=0.0002 peak=0.001")
        receipt(line, 15, True)
        for bad in (line + "\n" + line, "", line.replace("check=1", "check=0"),
                    line.replace("169670", "169669"), line.replace("200000000", "500000000"),
                    line.replace("20510", "20511"), line.replace("490180", "490179"),
                    line.replace("250000", "0"), line.replace("250000", "300001"),
                    line.replace("600000000", "249999"), line.replace("600000000", "9000000000"),
                    line.replace("mapped=490180", "mapped=0"), line.replace("1960720", "980360"),
                    line.replace("pv=980360", "pv=980359"), line.replace("pv=980360 ", ""),
                    line.replace("0.0002", "nan"), line.replace("0.001", "0.008")):
            with self.assertRaises(RuntimeError):
                receipt(bad, 15, True)
        with self.assertRaises(RuntimeError):
            receipt(line, 15, False)
        baseline = ("Q4QSA mask=0 check=0 rows=49018 select=0 attn=0 direct=0 "
                    "packed=0 full=0 retained=0 pruned=0 removed=0 mapped=0 exact=0 pv=0 rel=0 peak=0")
        receipt(baseline, 0, True)
        for mask in (1, 2, 3):
            line = (baseline.replace("mask=0 check=0", f"mask={mask} check=1")
                    .replace("attn=0", "attn=490180").replace("mapped=0", "mapped=490180")
                    .replace("exact=0", f"exact={ {1: 980360, 2: 0, 3: 1960720}[mask] }")
                    .replace("pv=0", f"pv={980360 if mask & 2 else 0}"))
            receipt(line, mask, True)
            with self.assertRaises(RuntimeError):
                receipt(line.replace("mapped=490180", "mapped=490179"), mask, True)

    def test_causal_list_coverage(self):
        def sample(mask, packed, size=513, direct=20510):
            return (f"Q4QSA mask={mask} check=1 rows=49018 select=490180 attn=0 direct={direct} "
                    f"packed={packed} full={490180-direct-packed} retained={size*packed} "
                    f"pruned={packed//2} removed={packed} mapped=490180 exact=0 pv=0 rel=0 peak=0")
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

    def test_separate_compaction_and_attention_decisions(self):
        result = dict.fromkeys(PAIRS, True)
        self.assertEqual(set(eligible(result)), set(ARMS) - {"A"})
        for pair in ("EF", "HG", "BD", "EJ", "IH"):
            outcomes = eligible({**result, pair: False})
            self.assertFalse(outcomes["G"])
            self.assertEqual(outcomes["H"], pair in ("EF", "HG"))
            self.assertTrue(outcomes["B"])
            self.assertTrue(outcomes["I"])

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
