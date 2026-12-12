"""Dispatch receipt checks only. No Orca session or product execution."""
import json
from pathlib import Path
import tempfile
import unittest

from tools.research.worker_startup import identity


class WorkerIdentity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "study"
        self.control = self.root.with_name("study-control")
        self.control.mkdir()
        self.runtime = dict(runtimeId="local", reachable=True)
        self.status = dict(ok=True, result=dict(runtime=self.runtime, graph=dict(state="ready")))
        self.terminal = dict(handle="term_worker", title="study", worktreeId="repo")
        self.start = dict(state="ready", taskId="task_a", dispatchId="ctx_b", terminal="term_worker",
                          runId="run_c", workspace="repo", mode="terminal")

    def check(self):
        for name, obj in (
            ("terminal", dict(ok=True, result=dict(terminal=self.terminal), _meta=dict(runtimeId="local"))),
            ("worker-start", dict(ok=True, result=self.start)),
            ("run", dict(run="run_c", schedulable_now=True)),
        ):
            (self.control / (name + ".json")).write_text(json.dumps(obj))
        return identity(self.root, self.control, self.status)

    def test_identity(self):
        self.assertEqual(self.check(), dict(ok=True, reachable=True, graph_state="ready", runtime_id="local",
                                            task_id="task_a", dispatch_id="ctx_b", terminal="term_worker"))

    def test_mismatch(self):
        for record, key, value in (
            (self.start, "taskId", "TASK"), (self.start, "dispatchId", "DISPATCH"),
            (self.start, "terminal", "term_coordinator"), (self.start, "workspace", "elsewhere"),
            (self.start, "runId", "run_other"), (self.start, "state", "failed"),
            (self.terminal, "title", "other"), (self.runtime, "reachable", False),
            (self.runtime, "runtimeId", "unrelated"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                original = record[key]
                record[key] = value
                self.check()
            record[key] = original
