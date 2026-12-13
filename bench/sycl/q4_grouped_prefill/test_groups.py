"""Host checks for the bounded plain prefill component."""
from collections import Counter
import unittest

from groups import comparisons, expected_order, parse


def fixture(action):
    trace = action == "trace"
    kernel = "<--- urEnqueueKernelLaunchWithArgsExp UR_RESULT_SUCCESS\n"
    log = ("plain prefill start\ndevice Intel(R) Arc(TM) B570 Graphics\n"
           "admission buffers=7 ok\nallocated buffers=7 ok\n")
    if trace:
        log += "BoundedPrefillActivation UnboundPrefillDQ\n<--- urKernelCreateWithNativeHandle()\n" + kernel * 7
    for e in ([0] if trace else [0, 15]):
        log += f"expanded e={e} planes=3 modes=4\n"
    for s in ((0, 3) if trace else range(4)):
        for m in ((0, 5, 10, 15) if trace else range(16)):
            log += f"chain {s} {m} begin\n"
            if trace:
                log += kernel * (64 if s == 0 else 4)
            log += f"chain {s} {m} end\n"
            for label in ("gu", "act", "down"):
                log += f"stage {s} {m} {label} 1 0 0\n"
    if not trace:
        log += "clock 21\n"
        for s in range(-1, 4):
            for r in range(16):
                for m in expected_order(action, r, 4 if s < 0 else 16):
                    log += f"begin {s} {r} {m}\nbatch {s} {r} {m} {512 if s < 0 else 16} 7000000\n"
    return log + "groups PASS " + action + "\n"


class GroupReceipts(unittest.TestCase):
    def test_balanced(self):
        for n in (16, 4):
            first, second = ([expected_order(action, r, n) for r in range(16)] for action in ("first", "second"))
            self.assertEqual(second, first[::-1])
            self.assertTrue(all(sorted(row) == list(range(n)) for row in first))
            for col in zip(*first):
                self.assertEqual(Counter(col), {i: 16 // n for i in range(n)})
            pairs = Counter((a, b) for row in first for a, b in zip(row, row[1:]))
            self.assertEqual(pairs, {(a, b): 16 // n for a in range(n) for b in range(n) if a != b})

    def test_trace(self):
        log = fixture("trace")
        parse(log, "trace")
        for bad in (log.replace("<---", "", 1), log.replace("SUCCESS", "ERROR", 1),
                    log.replace("UnboundPrefillDQ", ""), log.replace("expanded e=0", "expanded e=1"),
                    log.replace("chain 3 5 end", "chain 3 6 end"), log + "UR_KERNEL_LAUNCH_FLAG_COOPERATIVE"):
            with self.assertRaises((RuntimeError, ValueError)):
                parse(bad, "trace")

    def test_durations(self):
        log = fixture("second")
        self.assertEqual(parse(log, "second")[4][7], [7000000] * 16)
        for bad in (log.replace("7000000", "4999999", 1), log.replace("clock 21", "clock 0"),
                    log.replace("gu 1 0 0", "gu 0 0 0", 1), log.replace("act 1 0 0", "act 1 nan 0", 1),
                    log.replace(" 512 7000000", " 16 7000000", 1), log.replace("begin -1 0", "begin -1 9", 1)):
            with self.assertRaises(RuntimeError):
                parse(bad, "second")

    def test_each_parent_and_both_processes(self):
        tables = [parse(fixture(p), p) for p in ("first", "second")]
        def passed():
            return {m for s, m, ok in comparisons(tables) if s == 0 and ok}
        self.assertEqual(passed(), set())
        for t in tables:
            t[1][15] = [6000000] * 10 + [7000000] * 6
        self.assertEqual(passed(), {15})
        for b in (0, 7, 11, 13, 14):
            tables[1][1][b][0] = 6000000
            self.assertNotIn(15, passed())
            tables[1][1][b][0] = 7000000


if __name__ == "__main__":
    unittest.main()
