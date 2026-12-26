"""Check the server's per-worker context allowance against all three request dialects."""
import base64
import csv
import fcntl
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_int"))
from capture import SOURCE, inputs
from run import ROOT, LOCK, check, digest, git

PATCHES = tuple(ROOT / "tools/sycl/patches" / name for name in
                ("09-qwen4-output-budgets.patch", "10-qwen4-context-room.patch"))
PYTHON = Path.home() / ".local/share/strata-sycl/venv/bin/python"
PACKAGES = {
    "jinja2-3.1.6": "4551b3fb657b85a9f01e961c0f8a235da65d758149b619400211964b3ac02bdc",
    "markupsafe-3.0.3": "3e96bcf1c73245c4ff9be34b7df22f705b615b7980b7b984fd2feba5032127b6",
}


def validate():
    inputs()
    for path in [Path(__file__).resolve(), *PATCHES]:
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1]+":"+str(path.relative_to(ROOT))), path)
    check(digest(PYTHON) == "6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410",
          "server interpreter")
    site = PYTHON.parents[1] / "lib/python3.12/site-packages"
    for package, pin in PACKAGES.items():
        record = site / (package + ".dist-info") / "RECORD"
        check(digest(record) == pin, package)
        with record.open(newline="") as manifest:
            for name, checksum, size in csv.reader(manifest):
                if checksum:
                    data = (site / name).read_bytes()
                    value = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
                    check(len(data) == int(size) and checksum == "sha256="+value, name)


def stage(tmp):
    terminal = tmp / "terminal"
    shutil.copytree(SOURCE / "terminal/serve", terminal / "serve")
    for name in ("tools", "strata_control", "data"):
        (terminal / name).symlink_to(SOURCE / "terminal" / name)
    shutil.copytree(SOURCE / "engine/sycl/serve", tmp / "engine/sycl/serve")
    for patch in PATCHES:
        subprocess.run(["/usr/bin/git", "apply", "--whitespace=error", patch], cwd=tmp,
                       timeout=15, check=True)
    return terminal


def main():
    validate()
    with tempfile.TemporaryDirectory(prefix="strata-context-server-") as directory:
        tmp = Path(directory)
        terminal = stage(tmp)
        paths = [terminal / "serve" / f for f in ("server.py", "server_parts/base.py", "test_server.py")]
        hashes = [digest(path) for path in paths]
        print("patched server inputs", *hashes, flush=True)
        tests = ("ThinkingBudget", "MaxTokens", "ForcedToolChoice", "FitMaxTokens")
        command = [PYTHON, "-Bs", "-m", "unittest", *("serve.test_server."+test for test in tests)]
        result = subprocess.run(command, cwd=terminal, timeout=210, capture_output=True, text=True,
                                env=dict(PATH="/usr/bin:/bin", HOME=directory, LANG="C.UTF-8",
                                         PYTHONHASHSEED="0", TMPDIR=directory))
        print(result.stderr[-5000:], flush=True)
        check(result.returncode == 0 and result.stderr.rstrip().endswith("OK"), "server tests")
        check([digest(path) for path in paths] == hashes, "server input drift")
    validate()


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
