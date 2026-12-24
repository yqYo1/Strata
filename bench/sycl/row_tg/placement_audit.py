"""Reconstruct host residency on a forced Japanese decode. Diagnostics only."""
import hashlib
import math
import os
from pathlib import Path
import re
import sys

from row_pp.residency import ColdProfile, stride


def prepare(tmp, child, check):
    wire = sys.stdin.buffer.read(32768)
    check(hashlib.sha256(wire).hexdigest() ==
          "7b102721a4ae7ce0459838bfbc4db521f4de75f409785815f6ff7179af55c194",
          "Japanese continuation from 345c47db45")
    (tmp/"target").write_bytes(wire)
    (tmp/"forced").write_bytes(wire)
    child.update(STRATA_FOLLOW=str(tmp/"forced"), STRATA_FOLLOW_LOGPOS=str(tmp/"scores"),
                 STRATA_LOGPOS_TOPK="2", STRATA_QWEN4_DECODE_ROUTES="1")


def scores(tmp, mode, check):
    target = list(map(int,(tmp/"target").read_bytes().split()))
    path = tmp/"scores"
    check(not (tmp/"forced").exists() and path.stat().st_size < 1<<20, "forced decode")
    lines = path.read_bytes().splitlines()
    check(len(target)==len(lines)==2246, "forced length")
    values = []
    for i,line in enumerate(lines):
        pos,tok,lp,best,peak,match,_,_,first,second = line.split()
        margin = float(peak)-float(second.split(b":")[1])
        check(int(pos)==i and int(tok)==target[i] and math.isfinite(float(lp)) and
              abs(float(first.split(b":")[1])-float(peak))<=1e-6 and
              math.isfinite(margin) and margin>=-1e-6 and int(match)==int(tok==best),
              "score accounting")
        values.append((float(lp),int(best),margin))
    ref = Path(os.environ["STRATA_ROW_SCORE_REFERENCE"])
    if not ref.exists():
        check(mode=="0" and ref.parent.stat().st_mode & 0o077 == 0, "private control first")
        with ref.open("x",encoding="ascii") as f:
            for lp,best,_ in values:
                print(lp,best,file=f)
    baseline = [s.split() for s in ref.read_bytes().splitlines()]
    check(len(baseline)==len(values),"control size")
    delta = [abs(lp-float(b[0])) for (lp,_,_),b in zip(values,baseline)]
    changed = [i for i,(_,best,_) in enumerate(values) if best!=int(baseline[i][1])]
    misses = [i for i,(_,best,_) in enumerate(values) if best!=target[i]]
    near = sorted(range(len(values)),key=lambda i:values[i][2])[:4]
    print("forced scores", hashlib.sha256(path.read_bytes()).hexdigest(),
          sum(d>0 for d in delta), next((i for i,d in enumerate(delta) if d),None),
          max(delta),delta.index(max(delta)),len(changed),changed[:3],len(misses),misses[:3],
          [(i,round(values[i][2],7)) for i in near],
          [(i,int(baseline[i][1]),values[i][1],values[i][2]) for i in changed[:3]],flush=True)


def report(tmp,data,mode,source,check):
    scores(tmp,mode,check)
    def records(tag):
        return [tuple(map(int,v.split())) for v in re.findall(b"^"+tag+b" (.+)$",data,re.M)]
    profile = ColdProfile(source/"terminal/data/qwen4_strp_ranks.bin")
    check(profile.slots(1984)==2018,"initial slot count")
    ranks = profile.ranks
    resident = set(ranks[:2018])
    # ROWSECOND explicitly forbids teacher forcing. The adaptive thread
    # starts after layer 39 and joins before the next window's layer 0.
    steps = []
    for tag, fields in re.findall(rb"^Q4 (routes|swaps) (.+)$",data,re.M):
        if tag==b"swaps":
            check(steps and len(steps[-1])==40,"promotion boundary")
            steps[-1].append(int(fields))
            continue
        layer,width,*entries = fields.split()
        if int(layer)==0:
            steps.append([])
        check(steps and len(steps[-1])==int(layer)<40 and
              len(entries)==8*int(width) and 1<=int(width)<=8,"layer coverage")
        steps[-1].append([int(e,16) for e in entries])
    victims = records(b"ROWVICTIM")
    swaps = records(b"Q4 swap")
    (arm,windows,active,size,hits,_,_,_), = records(b"ROWTAIL")
    # The prompt's final three inputs before the root use Verifier too.
    rows, = re.findall(rb"^Q4 prefill calls=1 begin=0 count=(\d+) route=layer ",data,re.M)
    check(int(rows)==32765 and len(steps)==windows+1 and len(steps[0])==40
          and all(len(layer)==24 for layer in steps[0]),"verify prefill remainder")
    steps = steps[1:]
    check(str(arm)==mode and windows==len(steps)>166 and len(victims)==len(swaps)>0 and
          active==(windows-(16 if arm in (5,6) else 17) if arm else 0) and
          all(len(s) in (40,41) for s in steps), "window coverage")
    cursor = extra = duplicate = pending = future = shadow = maximum = 0
    index = {}
    owners = {}
    timeline = hashlib.sha256()
    routing = hashlib.sha256()
    for w,step in enumerate(steps,1):
        if w==17:
            index = {pair:i for i,pair in enumerate([p for p in ranks if p not in resident][:600])}
            check(not arm or sum(stride(l) for l,_ in index)==size,"initial placement")
        visible = 600 if arm in (5,6) else min(600,max(0,4*(w-17)))
        submitted = 600 if arm in (5,6) else min(600,max(0,4*(w-16)))
        overlap = sum(i<visible and p in resident for p,i in index.items())
        shadow += overlap
        maximum = max(maximum,overlap)
        for l,entries in enumerate(step[:40]):
            check(len(entries)==len(step[0]),"width")
            routing.update(bytes(e&255 for e in entries))
            for e in set(entries):
                pair = l,e&255
                normal = pair in resident
                tail = bool(arm and index.get(pair,600)<visible)
                check(e>>8==int(normal or tail),("placement",w,l,e))
                extra += tail and not normal
        if len(step)==40:
            continue
        count = step[40]
        check(0<=count<=96,"exchange limit")
        for j in range(cursor,cursor+count):
            l,e,out,slot,n = swaps[j]
            incoming, old = (l,e),(victims[j][0],out)
            check(arm!=6 or incoming not in index,"reserved promotion")
            check(old in resident and incoming not in resident and 0<=slot<2018
                  and owners.get(slot,old)==old
                  and n==stride(l)==stride(old[0]),"exchange ownership")
            owners[slot] = incoming
            timeline.update(f"{w} {old} {incoming} {slot}\n".encode())
            resident.remove(old)
            resident.add(incoming)
            if incoming in index and w<windows:
                i = index[incoming]
                duplicate += i<visible
                pending += visible<=i<submitted
                future += i>=submitted
        cursor += count
    check(cursor==len(swaps) and extra==hits,"exchange trace")
    check(arm!=6 or shadow==0,"reserved overlap")
    print("forced routes",extra,routing.hexdigest(),flush=True)
    print("forced swaps",cursor,duplicate,pending,future,shadow,maximum,timeline.hexdigest(),flush=True)
