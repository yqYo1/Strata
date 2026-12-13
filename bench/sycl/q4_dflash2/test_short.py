"""Host-only checks for the short prefill trial's execution evidence."""
import unittest

from methods import verify_windows
from short import FRESH, TOKENS, placement, short_prefill, windows


class ShortChecks(unittest.TestCase):
    def test_control(self):
        def line(n):
            layout = f"ordinary width=0 chunk={n}" if n < 4096 else f"layer width={n} chunk=2048"
            return (f"Q4 prefill calls=1 begin=0 count={n} route={layout} "
                    "slots=178 capacity=328000000 refilled=178\n")

        rows = [{"read_tokens": n} for n in (*FRESH, 5500)]
        log = "".join(line(x["read_tokens"] - 1) for x in rows)
        self.assertEqual(len(placement(log, rows)), 5)
        for bad in (log.replace("refilled=178", "refilled=177", 1), log.replace("layer", "ordinary"),
                    log.replace("ordinary", "expert", 1), log + line(501)):
            with self.assertRaises(RuntimeError):
                placement(bad, rows)

    def test_deferred(self):
        def segment(n):
            return (f"short prefill: mode=4 layer=12 experts=5 rows=30 total={(n - 1) * 8} bytes=12000000\n"
                    "short prefill calls: uploads=1 deferred=1 input_submit_ms=0.12 input_wait_ms=0.3 "
                    "join_ms=1.3 upload_submit_ms=0.01 upload_wait_ms=0.0 drain_ms=0.220\n"
                    "strata short prefill totals: mode=4 layers=40 experts=5 rows=30 weights=12000000 "
                    "d2h=122880 h2d=245760\n")

        log = "".join(segment(n) for n in FRESH)
        self.assertEqual(len(short_prefill(log, 4, True)[1]), 4)
        sync = log.replace("mode=4", "mode=3").replace("deferred=1", "deferred=0").replace(
            "upload_wait_ms=0.0 drain_ms=0.220", "upload_wait_ms=0.219 drain_ms=0.0")
        self.assertEqual(len(short_prefill(sync, 3, True)[1]), 4)
        for bad in (log.replace("deferred=1", "deferred=0", 1), log.replace("rows=30", "rows=31", 1),
                    log.replace("input_wait_ms", "input_ms", 1), log + "short prefill calls: bad",
                    log.replace("upload_wait_ms=0.0", "upload_wait_ms=0.01", 1),
                    log.replace("input_submit_ms=0.12", "input_submit_ms=0.0", 1),
                    log.replace("h2d=245760", "h2d=243760", 1), log + segment(5500)):
            with self.assertRaises(RuntimeError):
                short_prefill(bad, 4, True)

    def test_matching_eos_can_commit_one_fewer_rows(self):
        row = dict(read_tokens=33600, generated_tokens=4, drafts_accepted=3, drafts_offered=4)
        prompt = "qwen4 decode window: position=10 generated=0 width=1 accepted=0 committed=1\n"
        first = "qwen4 decode window: position=33599 generated=0 width=1 accepted=0 committed=1\n"
        end = "qwen4 decode window: position=33600 generated=1 width=5 accepted=3 committed=3\n"
        self.assertEqual(verify_windows(prompt + first + end, row), {(1, 0, 1): 1, (5, 3, 3): 1})
        for bad in (end, first + first + end, first + end.replace("committed=3", "committed=4"),
                    first + end + prompt, first + end.replace("width=5", "width=9")):
            with self.assertRaises(RuntimeError):
                verify_windows(bad, row)

    def test_decode_extent(self):
        def line(i, w):
            return (f"qwen4 decode window: position={580+i} generated={i} width={w} "
                    f"accepted={w-1} committed={w}\n")

        spans = [(0, 1)] + [(i, min(8, TOKENS - i)) for i in range(1, TOKENS, 8)]
        rows = [dict(read_tokens=581, drafts_accepted=TOKENS - len(spans), drafts_offered=TOKENS - len(spans))]
        log = "".join(line(*w) for w in spans)
        self.assertEqual(len(windows(log, rows, True)[0]), len(spans))
        for bad in (log.replace("position=581", "position=582"), log.replace("committed=8", "committed=6", 1),
                    log + line(1, 1), log.removesuffix(line(*spans[-1])) + line(TOKENS - 1, 3)):
            with self.assertRaises(RuntimeError):
                windows(bad, rows, True)


if __name__ == "__main__":
    unittest.main()
