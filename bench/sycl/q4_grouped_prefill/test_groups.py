"""Independent schedule and evidence checks for the current grouped trial."""
from collections import Counter
import unittest

from groups import edges, expected_order, parse, validate_trace


class GroupReceipts(unittest.TestCase):
    def test_balanced(self):
        for action in ("first", "second"):
            orders = [expected_order(action, r) for r in range(22)]
            self.assertEqual(len(set(map(tuple, orders))), 22)
            self.assertTrue(all(sorted(row) == list(range(11)) for row in orders))
            for column in zip(*orders):
                self.assertEqual(Counter(column), {i: 2 for i in range(11)})
            pairs = Counter((a, b) for row in orders for a, b in zip(row, row[1:]))
            self.assertEqual(pairs, {(a, b): 2 for a in range(11) for b in range(11) if a != b})

    def test_edges(self):
        pairs = list(edges())
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertEqual({a for a, b in pairs if b == 0}, set(range(1, 11)))
        self.assertEqual({b for a, b in pairs if a == 10}, {9, 8, 6, 0})

    def test_launch_counts(self):
        log = ""
        for shape in range(2):
            for mode, calls in [(3, ["act"]), (5, ["gu", "act"]), (7, ["act", "down"]),
                                (10, ["gu", "act", "down"])]:
                for stage in calls:
                    log += f"group {stage} {shape} {mode}\n"
                    log += "<--- urEnqueueKernelLaunch() -> UR_RESULT_SUCCESS\n" * (16 if stage == "act" and mode != 10 else 1)
                    log += f"group end {shape} {mode}\n"
        validate_trace(log)
        for bad in (log + log, log.replace("UR_RESULT_SUCCESS", "UR_RESULT_ERROR", 1),
                    log.replace("group act 1 3\n", ""), log.replace("<---", "", 1)):
            with self.assertRaises(RuntimeError):
                validate_trace(bad)

    def test_complete_and_short_batches(self):
        log = "B570\nadmission buffers=7 \nallocated buffers=7 \ngroups PASS first\nclock 25\n"
        log += "".join(f"stage {s} {m} {name} 1 0 0\n" for s in range(3)
                       for m in range(11) for name in ("gu", "act", "down"))
        log += "".join(f"batch {s} {r} {m} {(160, 24, 16)[s]} 5000000\n" for s in range(3)
                       for r in range(22) for m in expected_order("first", r))
        self.assertEqual(parse(log, "first")[2][6], [312500] * 22)
        for bad in (log.replace("5000000", "4999999", 1), log.replace("clock 25", "clock 0"),
                    log.replace("gu 1 0 0", "gu 0 0 0", 1), log.replace("act 1 0 0", "act 1 nan 0", 1),
                    log.replace("down 1 0 0", "down 1 0 0.0021", 1),
                    log.replace("batch 0 0 0", "batch 0 0 1", 1),
                    log.replace(" 160 5000000", " 24 5000000", 1)):
            with self.assertRaises(RuntimeError):
                parse(bad, "first")


if __name__ == "__main__":
    unittest.main()
