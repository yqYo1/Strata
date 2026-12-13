"""Check exact input coverage independently of the GPU timing parser."""
import unittest

from intervals import DETAIL, GDN, detail_receipt, input_receipt, projection_window


SUFFIXES = [f"{x:04x}" for x in range(30)]
STATE = "strata prefill: GDN_HASH " + " ".join(SUFFIXES) + " \n"
FULL = "Q4 prefill ids mode=3 first=0 rows=40960 chunks=20 verified\n"
LAST = "Q4 prefill ids mode=3 first=40960 rows=33184 chunks=17 verified\n"


class InputReceipt(unittest.TestCase):
    def read(self, log, mode=3):
        return input_receipt(log, mode, 74144, 40960, 2048)

    def test_complete(self):
        for m in (2, 3):
            self.assertEqual(self.read((FULL + LAST + STATE).replace("mode=3", f"mode={m}"), m), SUFFIXES)
        for m in (0, 1):
            self.assertEqual(self.read(STATE, m), SUFFIXES)

    def test_partial_or_wrong_route(self):
        for log in (FULL, LAST, LAST + FULL, FULL * 2, FULL + LAST * 2, FULL + LAST.replace("17", "16"),
                    FULL + LAST.replace("33184", "32768"), FULL + LAST.replace("40960", "40959")):
            with self.subTest(log=log), self.assertRaises(RuntimeError):
                self.read(log + STATE)
        for m in (0, 1, 2):
            with self.assertRaises(RuntimeError):
                self.read(FULL + LAST + STATE, m)

    def test_bad_state(self):
        for state in ("", STATE * 2, STATE.replace("0000", ""), STATE.replace("001d", "ffx0")):
            with self.subTest(state=state), self.assertRaises(RuntimeError):
                self.read(FULL + LAST + state)


class DetailTests(unittest.TestCase):
    def test_gdn_detail(self):
        body = dict.fromkeys(DETAIL, 1)
        body.update(dict.fromkeys(GDN, 0))
        body["pipe"] = 4096
        line = "Q4SUB l=1 " + " ".join(f"{k}={v}" for k, v in body.items())
        self.assertEqual(detail_receipt(line, 1, 4096, 10, True, 0)["pipe"], 4096)
        for change in (line.replace("pipe=4096", "pipe=4095"), line.replace("reg=0", "reg=1"),
                       line.replace("input=1", "input=0"), line.replace("ple=1", "ple=2"), line + " pipe=4096"):
            with self.assertRaises(RuntimeError):
                detail_receipt(change, 1, 4096, 10, True, 0)
        with self.assertRaises(RuntimeError):
            detail_receipt(line, 1, 4096, 10, True, 1)

    def test_end_layer(self):
        body = dict.fromkeys((*DETAIL, *GDN), 0)
        body["input"] = 11
        line = "Q4SUB l=40 " + " ".join(f"{k}={v}" for k, v in body.items())
        detail_receipt(line, 40, 3, 12, True, 0)
        with self.assertRaises(RuntimeError):
            detail_receipt(line.replace("shared=0", "shared=1"), 40, 3, 12, True, 0)

    def test_projection_bounds(self):
        for n in (1, 7, 8, 15, 16, 17, 23, 24, 32):
            shape = dict(routes=["S1/1"], counts=[1] * (n - 1) + [8192])
            for fence, count, markers in ((0, n // 16, 0), (1, max(n // 8 - 1, 0), n // 8)):
                line = f"Q4WIN l=3 mode={fence} slices={n} drains={count} markers={markers}"
                self.assertEqual(projection_window(line, 3, fence, shape), (n, count, markers))
                with self.assertRaises(RuntimeError):
                    projection_window(line, 3, fence, dict(shape, counts=[8193] + shape["counts"][1:]))
                with self.assertRaises(RuntimeError):
                    projection_window(line, 3, fence, dict(shape, routes=["M1/1"]))


if __name__ == "__main__":
    unittest.main()
