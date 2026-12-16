"""Compare draft width controls under identical prefill and graph admission."""
from dataclasses import dataclass
from pathlib import Path
import re
import sys
import tempfile

from compare import CODE, process
from recurrence import CAP, Recurrence, TOKENS
from screen import STATE, PYTHON, admit, digest, git, require
from service import check_routes, describe


@dataclass(frozen=True)
class Width(Recurrence):
    width: int

    def settings(self, trace):
        require(self.width in range(6) and self.mode == 0 and not trace, "width trial")
        return {**super().settings(trace), "STRATA_QWEN4_DF2_WIDTH":str(self.width)}


def main():
    rev = git("rev-parse", "HEAD")
    require(len(sys.argv)==4 and sys.argv[1]==rev and digest(Path(sys.executable))==PYTHON, "inputs")
    case, pair = sys.argv[2:]
    require(case in ("code","prose") and pair in ("01","15","12","13","24","35"), "plan")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-width-"+case+"-"))
    print("owned",rev,root,flush=True)
    reference = None
    for i, mode in enumerate(pair+pair[::-1]):
        policy = Width(65536,TOKENS,0,0,int(mode))
        label = f"{i}-{mode}"
        rows = process(root,rev,label,"Q",case,CAP,recurrence=policy)
        item = describe(rows)
        server = (root/label/"server.log").read_text(errors="replace")
        plan = check_routes(server,rows,case)
        row, = rows
        key = (row["request_sha256"],plan)
        if reference is None:
            reference = key
        require(key==reference,"opening or placement")
        if case=="code":
            require(row["output_sha256"]==CODE and item["accept"]>=0.60,"code")
        if case=="code" and pair=="24":
            require(row["reasoning_sha256"] and row["generated_tokens"]>=1024,"continuation")
            work = tuple(row[k] for k in ("output_sha256","reasoning_sha256","generated_tokens",
                                          "drafts_accepted","drafts_offered"))
            if i==0:
                continuation = work
            require(work==continuation,"generation or verify work diverged")
        counts = re.findall(r"Qwen4 decode widths short=(\d+) wide=(\d+)",server)
        markers = re.findall(r"Qwen4 DFlash2 width mode (\d+)",server)
        if mode=="0":
            require(not counts and not markers,"control changed")
            continue
        require(markers==[mode] and counts,"no width report")
        short, wide = map(int,counts[-1])
        require(short+wide>0 and (mode!="1" or not short) and
                (mode not in ("2","4") or not wide),"dispatch")
        print("width",label,short,wide,flush=True)
        if case=="code" and pair=="24":
            if i==0:
                rounds = short
            require(short==rounds,"different eligible round counts")
    admit(STATE)
    print("closed width",case,pair,flush=True)


if __name__=="__main__":
    main()
