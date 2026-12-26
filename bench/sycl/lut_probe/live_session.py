"""Serial GEN, exchange, renewed PP loans and disk session boundaries."""
import fcntl
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import live_mixed as live
from live_mixed import check, numbers, packed, ColdProfile, PROFILE, BUDGET, LAYER_ROWS
from run import LOCK, digest


def generation(session, ids, resume, limit):
    lines,_=session.read(b"ROWEND",f"GEN {limit} temperature=0 "+",".join(map(str,ids)))
    frame=session.frame()
    done,=[line.split() for line in lines if line.startswith(b"DONE ")]
    tokens=[int(line.split()[1]) for line in lines if line.startswith(b"T ")]
    check(lines[-1].split()==done and int(done[1])==len(tokens)==limit and done[5]==b"length" and
          int(done[2])==len(ids)==int(done[14])+resume and int(done[8])==resume,"GEN accounting")
    for key in (b"REUSED",b"RESUME"):
        check([int(line.split()[1]) for line in lines if line.startswith(key+b" ")]==[resume],key)
    windows=numbers(frame,rb"^strata qwen4 decode window: position=(\d+) generated=(\d+) width=(\d+) "
                    rb"accepted=(\d+) committed=(\d+)$")
    n=0
    for pos,start,width,hits,commit in windows:
        check(pos==len(ids)-1+n and start==n and 1<=commit==1+hits<=width<=min(8,limit-n),"width")
        n+=commit
    check(n==limit and sum(w[2]-1 for w in windows)==int(done[7]) and
          sum(w[3] for w in windows)==int(done[6]),"draft accounting")
    auto,=numbers(frame,rb"^ROWAUTO (\d+) (\d+) (\d+) (\d+) (\d+)$")
    check(auto[0]==len(windows) and len(windows)//4<=auto[2]<=len(windows),"policy")
    (length,rest),=re.findall(rb"^strata serve: STATE_HASH L=(\d+) (.+)$",frame,re.M)
    hashes=dict(i.split(b"=",1) for i in rest.split())
    state=tuple(hashes[k] for k in (b"gdn",b"ple",b"tail",b"pooled",b"kv",b"ple_prev"))
    layers,=re.findall(rb"^strata serve: STATE_HASH_GDN (.*)$",frame,re.M)
    check(len(layers.split())==30 and int(length)==len(ids)+limit-1 and
          all(0<=t<248320 for t in tokens) and b"ROWGPU visits=" in frame,"target state")
    print("GEN",len(ids),resume,limit,auto,"state",b" ".join(state).decode(),flush=True)
    live.clocks(frame)
    return (tokens,state,layers),frame


class Owners:
    """Replay logged publication into an inverse map independent of SlotOwners."""
    def __init__(self, grouped):
        self.profile=ColdProfile(PROFILE,mixed=True)
        self.slots=self.profile.slots(BUDGET)
        self.original=[l*256+e for l,e in self.profile.ranks[:self.slots]]
        self.live=self.original.copy()
        self.scheduled=[]
        self.grouped=grouped
        self.cross=self.middle=self.written=0

    def observe(self,frame,begin):
        (first,end,slots,capacity,need),=numbers(frame,rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) "
                                               rb"bytes=(\d+) need=(\d+)$")
        check(slots==end==self.slots and self.profile.plan(slots,need)["first"]==first and
              self.profile.offset[end]-self.profile.offset[first]==capacity,"loan geometry")
        boundary=b"ROWOWNERS "
        check(frame.count(boundary)==1,"one loan")
        tables=numbers(frame,rb"^Q4 residency checked entries=(\d+) occupied=(\d+)$")
        adjacent=numbers(frame,rb"^ROWADJACENT (\d+) (\d+)$")
        check(len(adjacent)==len(tables) and all(t==(10240,slots) for t in tables),"device map")
        indices=[]
        src=None
        for line in frame.splitlines():
            fields=line.split()
            if line.startswith(boundary):
                changed=sum(x!=y for x,y in zip(self.live[:first],self.original[:first]))
                check(list(map(int,fields[1:]))==[first,changed] and not self.scheduled,"live owners")
                check(not begin or self.live!=self.original,"no published ownership change")
                plan=self.profile.plan(slots,need,owners=self.live)
            elif line.startswith(b"ROWVICTIM "):
                check(src is None,"victim order")
                src=int(fields[1])
            elif line.startswith(b"Q4 swap "):
                layer,inside,out,slot,size=map(int,fields[2:])
                check(src is not None and 0<=src<40 and 0<=layer<40 and 0<=slot<slots and
                      self.live[slot]==256*src+out and (self.grouped or layer==src) and
                      size==self.profile.sizes[src]==self.profile.sizes[layer],"victim size or identity")
                self.scheduled.append((slot,256*layer+inside,size))
                src=None
            elif line.startswith(b"ROWPUBLISHED "):
                slot,key,size=map(int,fields[1:])
                check(self.scheduled and (slot,key,size)==self.scheduled.pop(0) and key not in self.live,
                      "published owner")
                self.cross+=int(self.live[slot]//256!=key//256)
                self.middle+=int(16<=key//256<32)
                self.live[slot]=key
                self.written+=1
                indices.append(slot)
        check(src is None and sum(a for a,_ in adjacent)==len(indices) and
              sum(b for _,b in adjacent)==sum(s+1<slots for s in indices),"slot neighbors")
        check(numbers(frame,rb"^ROWREFILL (\d+) (\d+)$")==[(slots-first,capacity)] and
              f"ROWKEPT {first}\n".encode() in frame and b"ROWCOPY checked=19256049664\n" in frame,
              "returned weights")
        uploads,=numbers(frame,rb"^ROWUPLOAD (\d+) (\d+) (\d+)$")
        check(uploads==(2,40,plan["sent"]) and
              numbers(frame,rb"^ROWBRIDGE (\d+) (\d+)$")==[(1,plan["extra"])] and
              numbers(frame,rb"^ROWPPARENA (\d+) (\d+) (\d+)$")==[(1,plan["runs"],plan["peak"])] and
              numbers(frame,rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=\d+ valid=1$")==
              [(uploads[2],self.profile.total-uploads[2])],"direct handoff")
        check(re.findall(rb"^ROWREAD (\d+) (\d+) (\w+)$",frame,re.M)==[
            (str(begin).encode(),str(begin+4096).encode(),b"layer"),
            (str(begin+4096).encode(),str(begin+4100).encode(),b"verify")],"two PP segments")
        print("owners",first,changed,"published",len(indices),"cross",self.cross,
              "middle",self.middle,"pending",len(self.scheduled),flush=True)


def exchange(work,ids,overlay,*,grouped):
    args,child=live.options(work,overlay,False,True)
    child["STRATA_ROW_GROUPED_SLOTS"]=str(int(grouped))
    replay=Owners(grouped)
    with live.worker(args,child) as (session,_):
        first,frame=generation(session,ids,0,64)
        live.cold_pp(replay.profile,frame,LAYER_ROWS,False,True)
        replay.observe(frame,0)
        check(replay.written>0 and replay.middle>0 and bool(replay.cross)==grouped,"swap coverage")
        base=ids+first[0]
        more,frame=generation(session,base+ids[1:],len(base)-1,8)
        replay.observe(frame,len(base)-1)
        return first,more


def snapshot_reply(session,expected,command):
    lines,reply=session.read(expected,command)
    for line in lines:
        check(re.fullmatch(rb"SWAIT [^\r\n]+ [0-9]+\n|SESSION [0-9]+ [0-9]+\n",line),line[:160])
    return reply


def snapshot(work,ids,overlay,*,path,other=None,config=False,saved=None):
    args,child=live.options(work,overlay,config,True)
    if saved:
        args[args.index("--expert-cache")+1]="1420"
    with live.worker(args,child) as (session,_):
        if saved:
            extent,size,sha,last=saved
            check((path.stat().st_size,digest(path))==(size,sha),"snapshot changed")
            reply=snapshot_reply(session,b"RESTORED",f"RESTORE {path}")
            check(list(map(int,reply[1:3]))==[extent,size],"positive RESTORE")
            session.frame()
        else:
            first,_=generation(session,ids,0,1)
            extent,last=len(ids),first[0][0]
            if not config and not path.exists():
                reply=snapshot_reply(session,b"SAVED",f"SAVE {path}")
                size=path.stat().st_size
                check(list(map(int,reply[1:3]))==[extent,size] and 0<size<2**31,"SAVE")
                saved=extent,size,digest(path),last
                print("saved",overlay.name,saved,flush=True)
                session.frame()
        if other:
            reply=snapshot_reply(session,b"SERR",f"RESTORE {other}")
            reason=(b"another engine configuration (config fingerprint differs)" if config else
                    b"another model (model fingerprint differs)")
            check(b" ".join(reply)==b"SERR invalid 0 session file: saved with "+reason,reply)
            print("refusal",reason.decode(),flush=True)
            session.frame()
        result,_=generation(session,ids+[last],extent,8)
        return result,saved


def sessions(exercise):
    first=exercise(test=exchange,grouped=True)
    check(exercise(test=exchange,grouped=False)==first,"cross-layer exchange changed generation")
    with tempfile.TemporaryDirectory(prefix="strata-mixed-session-") as tmp:
        mixed,normal=Path(tmp)/"mixed",Path(tmp)/"original"
        expected,saved=exercise(test=snapshot,path=mixed)
        restored,_=exercise(test=snapshot,path=mixed,saved=saved)
        check(restored==expected,"fresh snapshot replay")
        original,base=exercise(packed.ORIGINAL,test=snapshot,path=normal,other=mixed)
        restored,_=exercise(packed.ORIGINAL,test=snapshot,path=normal,saved=base)
        check(restored==original,"original snapshot replay")
        for other,config in ((normal,False),(mixed,True)):
            preserved,_=exercise(test=snapshot,path=mixed,other=other,config=config)
            check(preserved==expected,"refusal recovery")
    print("exchange and snapshot checks complete",flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        live.main(sessions)
