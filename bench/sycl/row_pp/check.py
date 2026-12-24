"""Validate the prefill copy plan without an inference process."""
import fcntl
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(HERE.parent/"row_int"))
from run import git, check
from capture import LOCK, SOURCE

ENV = {"PATH":"/usr/bin:/bin","LANG":"C","LC_ALL":"C"}
RANKS = SOURCE/"terminal/data/qwen4_strp_ranks.bin"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(rev):
    check(sys.flags.isolated and sys.dont_write_bytecode, "Python isolation")
    for ref in ("HEAD","@{u}"):
        check(git(ROOT,"rev-parse",ref).decode().strip()==rev,ref)
    for path in (HERE/"check.py",HERE/"check_spans.cpp",HERE/"spans.hpp",HERE/"bcs_spans.py",
                 HERE/"bcs_build.py",HERE/"build.py",HERE.parent/"row_context.py",HERE.parent/"row_service.py",
                 *sorted((HERE.parent/"row_int").glob("*.py"))):
        check(git(ROOT,"show",rev+":"+str(path.relative_to(ROOT)))==path.read_bytes(),path)
    check(digest(RANKS)=="0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628","ranks")
    check(digest(Path("/usr/bin/g++"))=="ad9c7cecc1abde5f9da20189dad25b53bf0ff1c6abd7cfed5545455bbd7b1fc7","compiler")
    check(digest(Path("/usr/bin/ld"))=="41e1b3cc98a1248d89ed85d25eb2b89cc198e6b84827d4ca0d11c08c57a90426","linker")
    versions = subprocess.check_output(["dpkg-query","-W","g++-13","libstdc++-13-dev","libc6-dev","binutils"],env=ENV)
    check(versions.decode().split()==["binutils","2.42-4ubuntu2.12","g++-13","13.3.0-6ubuntu2~24.04.2",
          "libc6-dev:amd64","2.39-0ubuntu8.13","libstdc++-13-dev:amd64","13.3.0-6ubuntu2~24.04.2"],"toolchain")


def main(rev, mode="original"):
    verify(rev)
    check(mode in ("original","bcs32"), "span mode")
    with tempfile.TemporaryDirectory(prefix="row-pp-plan-") as work:
        exe = Path(work)/"check"
        source = HERE/"check_spans.cpp"
        if mode == "bcs32":
            sys.path.insert(0,str(HERE.parent))
            from row_pp import bcs_spans
            bcs_spans.guard(rev)
            check(bcs_spans.planner() in bcs_spans.render(), "planner inclusion")
            code = source.read_text().replace('#include "spans.hpp"', bcs_spans.planner())
            source = Path(work)/"check.cpp"
            source.write_text(code)
            check(source.read_text()==code, "test source")
        subprocess.run(["g++","-O2","-std=c++20","-Wall","-Wextra","-Werror","-fsanitize=undefined",
                        "-fno-sanitize-recover=all",source,"-o",exe],
                       cwd=work,env=ENV,check=True,timeout=60)
        record = exe.stat().st_size,digest(exe)
        print(rev,record,flush=True)
        verify(rev)
        check(record==(exe.stat().st_size,digest(exe)),"product")
        data = subprocess.check_output([exe,RANKS],cwd=work,env=ENV,timeout=30)
        print(data.decode(),flush=True)
        check([line.split()[:3] for line in data.decode().splitlines()]==
              [s.split() for s in ("516 529 19","612 617 23","661 660 23","757 738 26",
                                   "769 749 26","830 801 26","842 808 26","894 851 27","1026 962 31")],"observed layouts")
        check([line.split()[3:] for line in data.decode().splitlines()[-2:]] ==
              [s.split() for s in (("851 0 0","962 0 0") if mode=="bcs32" else
                                   ("741 110 211767296","759 203 388204544"))], "cold layouts")
        verify(rev)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(*sys.argv[1:])
