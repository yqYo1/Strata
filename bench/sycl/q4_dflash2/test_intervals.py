"""Check exact input coverage independently of the GPU timing parser."""
import unittest

from intervals import input_receipt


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


if __name__ == "__main__":
    unittest.main()
