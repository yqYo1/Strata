import json
from pathlib import Path
import tempfile
import unittest

import terminal_report as report


class TerminalReportTest(unittest.TestCase):
    def test_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            for eligible, finished, status in [(False, True, "excluded"), (True, False, "pending"),
                                               (True, True, "unscored")]:
                row = report.read_task(Path(tmp), "task", eligible, finished)
                self.assertEqual(row[1:3], ["", status])
                self.assertEqual(len(row), len(report.FIELDS))

    def test_partial(self):
        base = dict(task="task", reward={"reward": 1}, seconds=120, revision="revision")
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "task.json"
            path.write_text(json.dumps(base))
            with self.assertRaises(KeyError):
                report.read_task(directory, "task", True, True)
            for status in report.PARTIAL:
                path.write_text(json.dumps(dict(base, status=status)))
                row = report.read_task(directory, "task", True, True)
                self.assertEqual(row[1:4], [1, status, 120])
                self.assertEqual(row[4:-2], [""] * 13)
                self.assertEqual(len(row), len(report.FIELDS))
            partial = directory / "task.partial.json"
            partial.write_text(json.dumps(dict(base, performance_complete=False)))
            with self.assertRaises(ValueError):
                report.read_task(directory, "task", True, True)
            path.unlink()
            self.assertEqual(report.read_task(directory, "task", True, True)[2], "partial_performance")
