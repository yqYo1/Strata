"""Failure-only diagnostic for the existing cached PP row guard."""
import fcntl
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from row_pp import bcs_build as bcs
from row_service import ROOT, BCS_REV, check, git


def render():
    text = bcs.render()
    guard = '            throw std::runtime_error("row input");'
    check(text.count(guard)==1,"input guard")
    return text.replace(guard, r'''        {
            std::fprintf(stderr,"ROWINVALID layer=%d n=%d offset=%d tok=%d weight=%a\n",
                         s.layer,int(s.n),first+i,tok[i],double(weight[i]));
            throw std::runtime_error("row input");
        }''')


def inputs():
    bcs.inputs()
    path=Path(__file__).resolve()
    check(git(ROOT,"show",sys.argv[1]+":"+str(path.relative_to(ROOT)))==path.read_bytes(),path)
    recipe=Path(bcs.__file__)
    check(git(ROOT,"show",BCS_REV+":"+str(recipe.relative_to(ROOT)))==recipe.read_bytes(),recipe)


if __name__=="__main__":
    bcs.bridge.inputs=inputs
    bcs.bridge.render=render
    with bcs.bridge.LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bcs.bridge.build()
