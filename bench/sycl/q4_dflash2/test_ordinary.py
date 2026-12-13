"""Reject ordinary-path handoffs with hidden route changes or incomplete output."""
import unittest

from ordinary import REQUEST, check

SERVER = """strata mtp: draft layer loaded
Intel(R) Arc(TM) B570 Graphics
PLE table locked in RAM
Q4 prefill calls=0 begin=0 count=0 route=none width=0 chunk=0 slots=0 capacity=0 refilled=0
Q4 prefill calls=1 begin=0 count=4888 route=ordinary width=0 chunk=4096 slots=12 capacity=100000 refilled=12
"""
ROW = dict(request_sha256=REQUEST, read_tokens=4889, prompt_tokens=4889, reused_tokens=0, ok=True, err=None,
           stream_complete=True, truncated=False, finish_reason="stop", drafts_offered=6, drafts_accepted=5)


class TestOrdinary(unittest.TestCase):
    def test_path(self):
        for route in ("ordinary", "expert"):
            self.assertEqual(check(SERVER.replace("ordinary", route), ROW)[3], route)
        for failure in (SERVER * 2, SERVER.replace("ordinary", "layer"), SERVER.replace("4096", "2048"),
                        SERVER.replace("refilled=12", "refilled=10"), SERVER + "UR_RESULT_ERROR",
                        SERVER.replace("draft layer loaded", "disabled")):
            with self.assertRaises(RuntimeError):
                check(failure, ROW)

    def test_request(self):
        for update in (dict(drafts_accepted=0), dict(truncated=True), dict(request_sha256="0" * 64),
                       dict(reused_tokens=1), dict(stream_complete=False), dict(prompt_tokens=4096)):
            with self.assertRaises(RuntimeError):
                check(SERVER, dict(ROW, **update))


if __name__ == "__main__":
    unittest.main()
