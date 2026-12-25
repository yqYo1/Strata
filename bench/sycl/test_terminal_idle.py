"""Offline checks for partial G25 survey diagnostics."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import terminal_idle as idle
import panel_api as panel


class Survey(unittest.TestCase):
    def test_incomplete_turn(self):
        sample = dict(prompt_tokens=9, prompt_read=9, reused=0, output_tokens=4,
                      prompt_ms=20, decode_ms=80, drafts_accepted=1, drafts_offered=2,
                      first_engine_token_s=.03, finish="stop")
        for fields in (dict(prompt_read=None,reused=None),dict(finish="error")):
            source = Mock()
            source.cpu_seconds.return_value = {"123": 4.1}
            source.metrics.return_value = dict(totals=dict(requests=2),
                                               requests=[dict(sample,**fields),sample])
            rows = []
            with self.assertRaises(idle.IncompleteRequest) as exc:
                idle.collect(source,None,None,rows)
            self.assertEqual(exc.exception.args[0][0],2)
            self.assertEqual(rows,[dict(sample,cpu={"123":4.1})])
            self.assertEqual(source.cpu_seconds.call_count,1)

    def test_cancelled_prefill_plan(self):
        row = dict(finish="cancel", prompt_tokens=154662, reused=146470,
                   prompt_read=8192, decode_ms=0, first_engine_token_s=None,
                   output_tokens=0, drafts_accepted=0, drafts_offered=0)
        limit = "156649 868504 891919 1"
        plan = (b"1",b"10178",b"ordinary",b"0",b"2048")
        timeout = "AgentTimeoutError"
        actual = row.copy()
        idle.validate_plan([actual],[plan],[limit],timeout)
        self.assertEqual(actual["unread_tokens"],1987)
        self.assertNotIn("batched_tokens",actual)
        for bad,report,exc in (
                (dict(row,finish="stop"),plan,timeout),
                (dict(row,output_tokens=1),plan,timeout),
                (row,plan,None),
                (row,(b"1",b"10180",*plan[2:]),timeout),
                (row,(*plan[:2],b"layer",*plan[3:]),timeout)):
            with self.assertRaises(RuntimeError):
                idle.validate_plan([bad.copy()],[report],[limit],exc)
        with self.assertRaises(RuntimeError):
            idle.validate_plan([row.copy(),row.copy()],[plan]*2,[limit]*2,timeout)

    def test_diagnostics(self):
        with tempfile.TemporaryFile() as log:
            log.write(b"strata serve: stall report (engine old)\n  memory: old\n")
            log.write(b"strata serve: stall report (engine new)\n  expert pool: epoch 1\n")
            log.write(b"unrelated\n  2 s later:\n  memory: 12\n")
            log.write(b"[strata] quoting strata serve: stall report (engine new)\n")
            log.flush()
            self.assertEqual(list(panel.stall_lines(log.fileno(),log.tell())),
                             ["strata serve: stall report (engine new)", "  expert pool: epoch 1",
                              "  2 s later:", "  memory: 12"])


if __name__=="__main__":
    unittest.main()
