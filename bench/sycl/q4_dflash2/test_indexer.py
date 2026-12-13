"""Independent caller shape, admission and aggregate checks."""
import contextlib
import io
import unittest
from indexer import check_reports, coverage, decision, Index


def model(width, count, ld, audit):
    # Enumerate the actual 2048-position subchunks and per-query masks.
    seen = 0
    for first in range(0, count, width):
        n = min(width, count - first)
        batches = full = gemms = columns = scores = 0
        last = seen
        for chunk in range(first, first + n, 2048):
            end = min(chunk + 2048, first + n)
            for base in range(chunk, end, 256):
                batches += 1
                span = [1 + (pos + 1) // 4 for pos in range(base, min(end, base + 256))]
                if len(span) != 256 or span[-1] < 2048:
                    continue
                full += 1
                gemms += len(range(0, span[-1], ld))
                columns += span[-1]
                scores += sum(span)
                last = span[-1] - 1
        extra = (10 * full, 10 * scores, 10 * full * 131072, 1280 * (last - seen))
        yield (ld, n, 10 * batches, 10 * full, 10 * gemms, 10 * columns,
               *(extra if audit and ld == 4096 else [0] * 4))
        seen = last


class TestIndex(unittest.TestCase):
    def setUp(self):
        log = contextlib.redirect_stdout(io.StringIO())
        log.__enter__()
        self.addCleanup(log.__exit__, None, None, None)

    def test_work(self):
        for rows in (7936, 8191, 8192, 16384, 33184, 49018, 81921, 98037, 1048559):
            for arm in (4096, 4259):
                for audit in (False, True):
                    w = min(rows, 40960)
                    self.assertEqual(list(coverage(rows, w, arm, audit)), list(model(w, rows, arm, audit)))

    def test_checked_prefix(self):
        counts = next(model(8192, 8192, 4096, True))
        self.assertEqual(counts[2:6], (320, 10, 10, 20490))
        self.assertEqual(counts[-2:], (1310720, 2621440))
        index = ("Q4INDEX ld={} rows={} batches={} full={} gemms={} cols={} "
                 "compared={} scores={} q={} k={} tiny=2 qmax=3 kmax=1").format(*counts)
        qsa = ("Q4QSA mask=0 check=1 rows=8192 select=0 attn=0 direct=0 packed=0 full=0 retained=0 "
               "pruned=0 removed=0 mapped=81920 exact=0 pv=0 rel=0 peak=0")
        entry = [dict(read_tokens=8193, sweep=(8192, 1, 1))]
        log = index + "\n" + qsa
        check_reports(log, entry, 4096, True)
        for bad in (log + "\n" + qsa, qsa, index, log.replace("compared=10", "compared=0"),
                    log.replace("1310720", "0"), log.replace("2621440", "2621441"),
                    log.replace("mapped=81920", "mapped=0"), log.replace("tiny=2", "tiny=5000000"),
                    log.replace("kmax=1", "kmax=nan"), log.replace("qmax=3", "qmax=0")):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                check_reports(bad, entry, 4096, True)
        with self.assertRaises(RuntimeError):
            check_reports(log, entry, 4096, False)

    def test_settings_and_gates(self):
        ctrl = Index(65536, 40960, 0, 4259)
        self.assertEqual(ctrl.settings(False), {"STRATA_QWEN4_PREFILL_INDEX_LD": "4259"})
        self.assertEqual(ctrl.settings(True)["STRATA_QWEN4_QSA_CHECK"], "1")
        groups = [{x: [dict(prompt_ms=i, ttft_s=i) for _ in range(2)]
                   for x, i in (("A", 3), ("B", 2))} for _ in range(4)]
        self.assertTrue(decision(groups))
        groups[1]["B"][1]["ttft_s"] = 4
        self.assertTrue(decision(groups))
        groups[0]["B"][1]["ttft_s"] = 4
        self.assertFalse(decision(groups))


class ScoreTraceChecks(unittest.TestCase):
    def test_trace_launch_gate(self):
        import score
        from unittest.mock import patch
        launch = "<--- urEnqueueKernelLaunchWithArgsExp UR_RESULT_SUCCESS\n"
        log = "B570\nadmission buffers=7 ok\nallocated buffers=7 ok\n"
        for mode, ld in enumerate([4259, 4224, 4096, 4259, 8192] * 2):
            full = 8272 // ld if mode >= 5 else 0
            log += f"score begin {mode}\n" + launch * (6 if ld == 4096 else 4)
            log += (f"score end {mode}\nscore cells=33343 queries=256 active=8336 stride=16386 ld={ld} "
                    f"output={int(mode % 5 >= 3)} passes=1 full={full} round=0 mode={mode} us=4.5\n")
        log += "prefill score PASS score-trace\n"
        with contextlib.redirect_stdout(io.StringIO()):
            with patch.object(score, "run", return_value=log):
                score.sample(None, "revision", "trace")
            for bad in (log + "UR_KERNEL_LAUNCH_FLAG_COOPERATIVE", log.replace(launch, "", 1),
                        log.replace("UR_RESULT_SUCCESS", "UR_RESULT_ERROR", 1)):
                with patch.object(score, "run", return_value=bad), self.assertRaises(RuntimeError):
                    score.sample(None, "revision", "trace")


if __name__ == "__main__":
    unittest.main()
