"""Exercise the same patch replay gate used by both Qwen4 builders."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest

VALIDATOR = Path(__file__).with_name("qwen4_arc_source.sh").resolve()


class TestQwen4Replay(unittest.TestCase):
    @staticmethod
    def git(path, *args):
        return subprocess.check_output(["git", "-C", path, *args], timeout=10)

    def repository(self, name):
        path = self.root / name
        path.mkdir()
        for args in (("init", "-q", "--template="), ("config", "user.name", "Fixture"),
                     ("config", "user.email", "fixture@example.invalid"),
                     ("config", "commit.gpgsign", "false"), ("config", "core.hooksPath", "/dev/null")):
            self.git(path, *args)
        return path

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.repository("native tree")
        self.repo = self.repository("fork")
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()
        self.file = self.src / "sample"
        self.file.write_text("one\n")
        self.git(self.src, "add", "sample")
        self.git(self.src, "commit", "-qm", "seed")
        self.rev = self.git(self.src, "rev-parse", "HEAD").decode().strip()
        self.patches = []
        (self.repo / "tools/sycl/patches").mkdir(parents=True)
        for old, new in (("one", "two"), ("two", "three")):
            name = f"tools/sycl/patches/{new}.patch"
            self.patches.append(name)
            patch = self.repo / name
            patch.write_text(f"--- a/sample\n+++ b/sample\n@@ -1 +1 @@\n-{old}\n+{new}\n")
            self.git(self.repo, "add", name)
            self.git(self.src, "apply", "--index", patch)
        self.git(self.repo, "commit", "-qm", "patches")

    def validate(self, ok=False, *, rev=None, patches=None):
        before = self.git(self.src, "write-tree")
        result = subprocess.run(
            ["bash", "-eu", "-o", "pipefail", "-c",
             'source "$1"; shift; qwen4_source_digest "$@"', "test", VALIDATOR, self.src,
             rev or self.rev, self.repo, *(self.patches if patches is None else patches)],
            env=dict(os.environ, TMPDIR=str(self.scratch)), capture_output=True, text=True, timeout=15)
        self.assertEqual(self.git(self.src, "write-tree"), before)
        self.assertFalse(list(self.scratch.iterdir()))
        if ok:
            from hashlib import sha256
            expected = self.git(self.src, "diff", "--cached", "--no-ext-diff", "--binary", self.rev)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, sha256(expected).hexdigest() + "\n")
            self.assertEqual(result.stderr, "")
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)

    def test_order_and_origin(self):
        self.validate(True)
        self.validate(rev="0" * 40)
        self.validate(patches=[])
        self.validate(patches=self.patches[::-1])
        self.validate(patches=self.patches[:1])
        self.validate(True)

    def test_source_changes(self):
        self.file.write_text("four\n")
        self.validate()
        self.git(self.src, "add", "sample")
        self.validate()

    def test_extra_source(self):
        (self.src / "extra").write_text("extra\n")
        self.validate()

    def test_missing_and_changed_patch(self):
        p = self.repo / self.patches[0]
        p.write_text(p.read_text() + "\n")
        self.validate()
        p.unlink()
        self.validate()


if __name__ == "__main__":
    unittest.main()
