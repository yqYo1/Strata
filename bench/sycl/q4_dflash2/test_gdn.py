import unittest

from gdn import ORDER, TIMED, compare, parse


def samples(action):
    rows = ["B570", "gdn timer 42"]
    for n, p in TIMED:
        rows.extend(["admission buffers=8 ok", "allocated buffers=8 ok",
                     f"gdn checked rows={n} pad={p} modes=3"])
        for r in range(12):
            for m in ORDER[r % 6 if action == "first" else 5 - r % 6]:
                reps = 64 if n == 416 else 16
                rows.append(f"gdn batch {n} {p} {r} {m} {reps} {8000000 - m * 1000000}")
    return "\n".join(rows + ["GDN PASS gdn-" + action])


class RecurrenceTests(unittest.TestCase):
    def test_reject_incomplete_or_short(self):
        log = samples("first")
        for data in (log.replace("8000000", "4999999", 1), log.replace(" 64 800", " 16 800", 1),
                     log.replace("modes=3", "modes=2", 1), log.replace("timer 42", "timer 1000"),
                     log + "\nUR_KERNEL_LAUNCH_FLAG_COOPERATIVE", log + "\ngdn batch 5"):
            with self.assertRaises((RuntimeError, ValueError)):
                parse(data, "first")

    def test_pairwise(self):
        a, b = [parse(samples(action), action) for action in ("first", "second")]
        edges = list(compare(a, b))
        self.assertEqual(len(edges), 12)
        self.assertTrue(all(edge[-1] for edge in edges))
        b[TIMED[1]][2][:5] = [7000000] * 5
        edges = list(compare(a, b))
        self.assertTrue(edges[4][-1])
        self.assertFalse(edges[5][-1])

    def test_wrong_order(self):
        with self.assertRaises(RuntimeError):
            parse(samples("first").replace("gdn-first", "gdn-second"), "second")


if __name__ == "__main__":
    unittest.main()
