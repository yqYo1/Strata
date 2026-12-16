"""Verify the G8 patch and the request-local policy without changing the engine."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = Path.home()/"ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel"
ENV = {"PATH":"/usr/bin:/bin","LANG":"C","LC_ALL":"C"}
TOOLS = {
    "/usr/bin/python3":"6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410",
    "/usr/bin/g++":"1353e9bdd29a7295c7226bf6c63abccce056d8cac31f112e5cdbecc3f28c2769",
    "/usr/bin/ld":"53573e462af34c7f18048f8f497cc1c8ce586ce398148f40e222d33b58459abb",
    "/usr/bin/as":"bdf8b7e09a08c8923151a2faacb93c489f712bad4d523978b357342f2bfb193c",
    "/usr/libexec/gcc/x86_64-linux-gnu/13/cc1plus":"840b332fb62ec6f694ac77d91fe69ef7f80b0d69512ed89374af0ee7a506255d",
}


def identity(path):
    p = Path(path)
    return p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def guard():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, timeout=30).decode().strip()
    require(sys.flags.isolated and sys.dont_write_bytecode and Path(sys.executable).samefile("/usr/bin/python3"),
            "interpreter")
    require(sys.argv[1:]==[git("rev-parse","HEAD")], "revision")
    name = str(HERE.relative_to(ROOT))
    require(set(git("ls-files",name).splitlines())=={str(p.relative_to(ROOT)) for p in HERE.iterdir()},
            "source inventory")
    git("diff","--exit-code","HEAD","--",name,"docs/QWEN4_ARC.md")
    for tool, sha in TOOLS.items():
        require(identity(tool)[1]==sha,tool)
    patch = subprocess.check_output([sys.executable,"-IB",HERE/"render.py",SRC],env=ENV,timeout=30)
    subprocess.run(["git","apply","--check","-"],cwd=SRC,env=ENV,input=patch,check=True,timeout=30)
    return hashlib.sha256(patch).hexdigest()


def main():
    patch = guard()
    print("source",sys.argv[1],"patch",patch,flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="strata-width-check-"))
    print(tmp,flush=True)
    exe = tmp/"test_width"
    subprocess.run(["/usr/bin/g++","-std=c++20","-O3","-march=znver3","-Wall","-Wextra","-Werror",
                    HERE/"test_width.cpp","-o",exe],cwd=tmp,env=ENV,check=True,timeout=60)
    stamp = identity(exe)
    print("host",stamp,flush=True)
    require(guard()==patch and stamp==identity(exe),"changed test")
    subprocess.run([exe],cwd=tmp,env=ENV,timeout=20,check=True)
    require(guard()==patch and stamp==identity(exe),"changed inputs")
    exe.unlink()
    tmp.rmdir()
    print("host policy passed")


if __name__=="__main__":
    main()
