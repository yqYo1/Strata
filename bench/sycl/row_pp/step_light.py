"""Remove layer logging from the cold Japanese control reproducer."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import step_witness as probe
from step_witness import ROOT, LOCK, check, live, proof, unit, pp_link, public, row_long

FIRST = ((-2,0),(-1,0),(-1,1),(-2,1))
ORDER = FIRST + FIRST[::-1]
EXPECTED = "668090a458b9d7483da8218f965330d691106f673ce220cb575f65974ec20b8d"


def guard():
    path = str(HERE.relative_to(ROOT))
    check(HERE.read_bytes() == unit.git(ROOT, "show", sys.argv[1]+":"+path), path)
    probe.guard()


class Stage(probe.trial.Group):
    def __init__(self, mode, tags):
        super().__init__(mode, "ja", False, {})
        self.tags = tags

    def guard(self):
        guard()

    def configure(self, args, child):
        super().configure(args, child)
        check((self.mode_step,self.tags) in FIRST and proof.OPTION not in child
              and child["STRATA_ROW_PP_BCS"]=="2" and
              not {"STRATA_STATE_HASH_GDN","STRATA_STATE_HASH","STRATA_LAYER_HASH_FILE",
                   "STRATA_QWEN4_DECODE_ROUTES","STRATA_ROW_PP_HOST_TRACE","STRATA_TRACE",
                   "STRATA_DOORBELL_CHECK","STRATA_VERIFY_DEBUG","STRATA_DECODE_TIMING"}.intersection(child),
              "trial scope")
        if self.tags:
            child["STRATA_STATE_HASH_GDN"] = "1"


def verify_tags(tags, active, count):
    check(len(tags)==count*active and
          all(re.fullmatch(rb"[a-f0-9]{4}( [a-f0-9]{4}){29}", b" ".join(t.split())) for t in tags),
          "PP layer tags")
    return [probe.digest(b"".join(s.split())) for s in tags]


def trial(_, unused, overlay, *, serial, mode, tags, blocks):
    check(overlay==live.packed.ORIGINAL, "original layout")
    stage = Stage(mode,tags)

    def request(*args):
        return probe.streams(*args,stage)

    def inspect(data, profile, responses):
        check(not re.search(rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                            rb"stall report|watchdog abort|^FATAL |^ERR |^ROWSTEPFAULT|^ROWTGSTEP |"
                            rb"^ROWBASESTEP |^ROWREG|^ROWSTEPCHECK |^ROWSLABINVALID |OVERFLOW|"
                            rb"^ROWID |^ROWINPUT |^Q4 routes |^ROWPPHOST |^ROWPPKV |^strata decode timing:",
                            data, re.I|re.M), "worker or unexpected observer")
        plans, traffic = public.prefill(data,profile,32765)
        n = len(responses)
        check(n==len(traffic)==probe.REPS and len(plans)==n*2-1
              and all(t[:4]==(1,32765,32765,2048) if j%2==0 else not any(t)
                      for j,t in enumerate(plans)), "full read and primer")
        check(all(t==(5,32765,327650,327650) for t in traffic), "QSA rows")
        check(re.findall(rb"^ROWMIX (.+)$",data,re.M)==[b"3 0 0 32765 1200 80 0"]*n, "mixer")
        records = [re.findall(rb"^"+prefix+rb" .+$",data,re.M) for prefix in
                   (b"ROWLIMIT",b"ROWGEN",b"strata serve: prompt",b"ROWPROCESS")]
        check([len(g) for g in records]==[len(plans)*i for i in (1,1,1,5)], "all passes")
        states = re.findall(rb"^strata prefill: GDN_HASH ([0-9a-f ]+)$",data,re.M)
        check(len(states)==data.count(b"strata prefill: GDN_HASH "), "well formed states")
        hashes = verify_tags(states,tags,n)
        good = True
        for j,(row,result,words) in enumerate(responses):
            i = j*2
            stream = b"\n".join([*(g[i] for g in records[:3]),*records[-1][5*i:5*i+5]])+b"\n"
            row_long.reconcile(stream,row,check,reserve=0)
            if not blocks:
                blocks.extend(words)
            delta = probe.mismatch(words,blocks)
            state = hashes[j] if tags else "-"
            same = result==probe.BASELINE and delta==-1 and (not tags or state==EXPECTED)
            print("witness",serial,j,mode,tags,delta,state,same,flush=True)
            if tags and state!=EXPECTED:
                print("changed states",serial,j,states[j].decode(),flush=True)
            good = good and same
        return good

    return public.drive(pp_link.CAPACITY,overlay,16384,request,inspect,instrument=stage)


def main():
    sample = b" ".join([b"ffff"]*30)
    check(verify_tags([],0,1)==[] and len(verify_tags([sample],1,1))==1,"test")
    for wrong,on in (([sample],0),([],1),([sample[:-1]],1)):
        try:
            verify_tags(wrong,on,1)
        except RuntimeError:
            continue
        raise RuntimeError("invalid trace passed")
    guard()
    proof.guard(full=True)
    outcomes = []
    def compare(run):
        blocks = []
        for serial,(mode,tags) in enumerate(ORDER,1):
            check(signal.getitimer(signal.ITIMER_REAL)[0]>2300,"time")
            print("case",serial,mode,tags,flush=True)
            same = run(live.packed.ORIGINAL,test=trial,serial=serial,mode=mode,tags=tags,blocks=blocks)
            outcomes.append(same)
            print("localized",serial,mode,tags,same,flush=True)
    live.main(compare)
    proof.guard(full=True)
    guard()
    print("worker checks",outcomes,flush=True)
    check(len(outcomes)==len(ORDER) and all(outcomes),"control observation mismatch")


if __name__=="__main__":
    def expire(*_):
        raise TimeoutError("untraced control")
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM,expire)
        signal.alarm(14800)
        main()
        signal.alarm(0)
