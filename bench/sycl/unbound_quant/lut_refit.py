"""Converter-only refinement of the existing middle-layer integer LUT.

d is the stored normal FP16 unit divided by 4096. Work in FP64 for all
decisions, with the old, physically stored codes and units as the start.
"""
import hashlib
import numpy as np
from numba import njit, prange

from full_weights import check
from mixed_export import Physical
from row_scaled import rotate
from tag_free import nearest, pack_lut, restore_lut


# Isolate the second coordinate pass, the scale update and their interaction.
# Only spectrum changes the objective, relative to joint.
ARMS = ("scale", "forward", "joint", "spectrum")


@njit(parallel=True)
def quadratic(w,q,units,basis,weights):
    """Return J and the unconstrained optimum for fixed integer q."""
    count,k=w.shape
    loss=np.empty(count,np.float64)
    opt=np.empty(count,np.float64)
    for r in prange(count):
        d=units[r]/4096.
        z=np.zeros(8,np.float64)
        y=np.zeros(8,np.float64)
        cost=0.
        num=0.
        den=0.
        for j in range(k):
            c=np.float64(q[r,j])
            v=np.float64(w[r,j])
            e=v-d*c
            cost+=e*e
            num+=c*v
            den+=c*c
            for a in range(8):
                z[a]+=c*basis[j,a]
                y[a]+=v*basis[j,a]
        for a in range(8):
            cost+=weights[a]*(y[a]-d*z[a])**2
            num+=weights[a]*z[a]*y[a]
            den+=weights[a]*z[a]**2
        loss[r]=cost
        opt[r]=4096.*num/den
    return loss,opt


def store_unit(opt):
    # J is convex in d with positive curvature. Project onto the closed
    # interval then round the actual stored FP16 number, once, ties to even.
    check(np.isfinite(opt).all(),"nonfinite optimum")
    return np.clip(opt,2.**-14,65504.).astype("<f2").astype("f")


@njit(parallel=True)
def forward(w,codes,units,basis,weights,book):
    """One opposite-order pass following the exporter's reverse pass."""
    n,k=codes.shape
    result=codes.copy()
    for r in prange(n):
        d=units[r]/4096.
        z=np.zeros(8,np.float64)
        for j in range(k):
            e=w[r,j]-d*codes[r,j]
            for a in range(8):
                z[a]+=e*basis[j,a]
        for j in range(k):
            old=codes[r,j]
            slope=w[r,j]-d*old
            norm=1.
            for a in range(8):
                slope+=weights[a]*z[a]*basis[j,a]
                norm+=weights[a]*basis[j,a]**2
            choice=nearest(old+slope/(norm*d),book)
            if choice!=old:
                for a in range(8):
                    z[a]+=d*(old-choice)*basis[j,a]
                result[r,j]=choice
    return result


def solve(w,q,units,basis,weights,book,arm):
    check(arm in ARMS and q.shape==w.shape and units.shape==(len(w),),"refit input")
    check(np.array_equal(units,store_unit(units)),"noncanonical FP16 unit")
    before,opt=quadratic(w,q,units,basis,weights)
    if arm!="forward":
        units=store_unit(opt)
    if arm!="scale":
        q=forward(w,q,units,basis,weights,book)
    if arm in ("joint","spectrum"):
        _,opt=quadratic(w,q,units,basis,weights)
        units=store_unit(opt)
    after,_=quadratic(w,q,units,basis,weights)
    check(np.isfinite(before).all() and np.isfinite(after).all() and
          np.all(after<=before+1.e-12*np.maximum(1.,before)),"refit increased objective")
    return q,units,float(before.sum()),float(after.sum())


def wire(codes,units,levels):
    # Exercise the exact little-endian bytes that a converted expert
    # would store, including the untagged unit vector after its codes.
    words,_=pack_lut(codes,levels)
    payload=words.tobytes()+units.astype("<f2").tobytes()
    check(len(payload)==525312,"refit projection size")
    book=np.r_[-levels[::-1],levels]
    q=restore_lut(np.frombuffer(payload,dtype="<u4",count=131072),book,512,2048)
    d=np.frombuffer(payload,dtype="<f2",offset=524288).astype("f")
    check(np.array_equal(q,codes) and np.array_equal(d,units) and np.isfinite(d).all()
          and np.min(d)>=2.**-14,"refit projection readback")
    return q,d,hashlib.sha256(payload).digest()


def reference_checks():
    rng=np.random.default_rng(1897)
    book=np.array([1,3,5,7,9,12,16,22],dtype="i4")
    alphabet=np.r_[-book[::-1],book].astype("i2")
    # Match the encoder's deterministic tie policy in the exhaustive reference.
    alphabet=alphabet[np.lexsort((-alphabet,np.abs(alphabet)))]
    w=rng.normal(size=(17,32)).astype("f")
    q=rng.choice(alphabet,w.shape)
    units=(np.arange(1,18)*32).astype("f")
    basis=np.linalg.qr(rng.normal(size=(32,8)))[0].copy()
    # Include a negative unconstrained scale and the two FP16 boundaries.
    w[:3]=np.asarray([-1.,0.,64.],dtype="f")[:,None]*q[:3]
    for arm in ARMS:
        weights=np.full(8,8.) if arm!="spectrum" else np.arange(1,16,2,dtype="d")
        h=np.eye(32)+(basis*weights)@basis.T
        codes,scales,old,new=solve(w,q,units,basis,weights,book,arm)
        ref=q.copy()
        d=units.astype("d")/4096.
        def objective():
            err=w-ref*d[:,None]
            return np.sum((err@h)*err)
        def exact_units():
            target=((ref@h)*w).sum(1)/((ref@h)*ref).sum(1)
            legal=np.arange(0x400,0x7c00,dtype="<u2").view("<f2").astype("d")/4096.
            for i,value in enumerate(target):
                gap=np.abs(legal-value)
                ties=np.flatnonzero(gap==gap.min())
                d[i]=legal[min(ties,key=lambda j:j%2)]
        check(np.isclose(old,objective(),rtol=1.e-12,atol=0.),"initial objective")
        if arm!="forward":
            exact_units()
        if arm!="scale":
            for i in range(len(ref)):
                for j in range(ref.shape[1]):
                    err=np.repeat((w[i]-ref[i]*d[i])[None,:],16,axis=0)
                    err[:,j]=w[i,j]-alphabet*d[i]
                    losses=np.sum((err@h)*err,axis=1)
                    ref[i,j]=alphabet[np.argmin(losses)]
        if arm in ("joint","spectrum"):
            exact_units()
        check(np.array_equal(scales,4096.*d) and np.array_equal(codes,ref),"dense reference")
        check(np.isclose(new,objective(),rtol=1.e-12,atol=0.),"final objective")
    edge=store_unit(np.array([-1.,0.,1.+2.**-11,1.+3.*2.**-11,70000.]))
    check(np.array_equal(edge,[2.**-14,2.**-14,1.,1.+2.**-9,65504.]),"stored ties")
    print("refit dense checks complete",flush=True)
    matrix=alphabet[(3*np.arange(512)[:,None]+5*np.arange(2048)[None,:])%16]
    saved=np.linspace(0x400,0x7bff,512,dtype="<u2").view("<f2").astype("f")
    print("refit wire",wire(matrix,saved,book)[2].hex(),flush=True)
    # Repeated draws must preserve within-document correlation. Check
    # every statistic against a direct recomputation on the drawn labels.
    docs=rng.uniform(.001,.9,(24,111,5))
    docs[:,:,2:4]=docs[:,:,2:4]>.5
    draws=rng.integers(0,8,(129,3,8))+8*np.arange(3)[None,:,None]
    draws=draws.reshape(len(draws),24)
    draws[0]=np.arange(24)
    draws[-1]=np.repeat([0,8,16],8)
    sample=bootstrap_stats(docs,draws)
    for actual,index in zip(sample,draws,strict=True):
        kl,js,top1,top5,nll=docs[index].reshape(-1,5).T
        expected=[kl.mean(),np.quantile(kl,.95),js.mean(),top1.mean(),top5.mean(),nll.mean()]
        check(np.allclose(actual,expected,rtol=1.e-12,atol=0.),"document statistics")
    print("refit document checks",len(sample),flush=True)


class Refit(Physical):
    def __init__(self,weights,variant):
        super().__init__(weights)
        check(variant in ARMS,"candidate")
        self.variant=variant

    def load_with_reference(self,experts,physical):
        self.cal=physical.cal.copy()
        self.load(experts)
        check(np.array_equal(self.basis,physical.basis) and
              np.array_equal(self.spectrum,physical.spectrum),"calibration basis drift")
        check(np.all(self.spectrum>0.),"calibration rank")
        self.gamma=np.full(8,8.)
        if self.variant=="spectrum":
            self.gamma=8.*(.25+.75*self.spectrum/self.spectrum.mean())
        check(abs(self.gamma.sum()-64.)<1.e-10 and np.min(self.gamma)>0,"rank weight")
        self.count=0
        self.before=self.after=0.
        self.common_before=self.common_after=0.
        self.j8={}
        self.blobs={}

    def fit(self,routed,part,e,q,d,*,record):
        w=rotate(routed.source[part][0][e].numpy(),self.signs[2048])
        levels=self.books["lut4"]
        if record and self.variant=="spectrum":
            base=np.full(8,8.)
            shared_old=float(quadratic(w,q,d,self.basis,base)[0].sum())
        q,d,old,new=solve(w,q,d,self.basis,self.gamma,levels,self.variant)
        if record:
            self.count+=1
            self.before+=old
            self.after+=new
            if self.variant=="spectrum":
                shared_new=float(quadratic(w,q,d,self.basis,base)[0].sum())
                self.common_before+=shared_old
                self.common_after+=shared_new
            else:
                shared_old,shared_new=old,new
            key=(part,int(e))
            check(key not in self.j8,"duplicate fitted projection")
            self.j8[key]=shared_old,shared_new
            q,d,self.blobs[key]=wire(q,d,levels)
        return q,d,None,4

    def encode(self,routed,part,e):
        if not self.selected(routed,part):
            return super().encode(routed,part,e)
        q,d=self.stored(part,e)
        if part not in self.checked:
            ref,units,_,_=super().tail_reference(routed,part,e)
            check(np.array_equal(q,ref) and np.array_equal(d,units),"starting checkpoint")
        return self.fit(routed,part,e,q,d,record=True)

    def tail_reference(self,routed,part,e):
        q,d,meta,bits=super().tail_reference(routed,part,e)
        if not self.selected(routed,part):
            return q,d,meta,bits
        return self.fit(routed,part,e,q,d,record=False)

    def report(self,index,parts):
        active=self.start<=index<self.stop
        check(self.seen["mid_both"]==set(parts) and self.count==len(self.banks[True])
              and (self.count>0)==active,"independent coverage")
        # The set of routed experts itself can differ by arm.
        shared=(self.common_before,self.common_after) if self.variant=="spectrum" else (self.before,self.after)
        print("refit",index,self.variant,self.count,"fit",self.before,self.after,"J8",*shared,
              "peak",self.max_gate,flush=True)


def compare_fits(index,variants):
    # Routing varies across candidates. Fit scores on different sets of
    # experts are not comparable, even after fixing the objective.
    common=sorted(set.intersection(*(set(v.j8) for v in variants.values())))
    check(bool(common)==(Physical.start<=index<Physical.stop),"common expert coverage")
    if not common:
        return
    baseline=np.array([variants[ARMS[0]].j8[k][0] for k in common])
    for name,v in variants.items():
        pairs=np.array([v.j8[k] for k in common])
        check(np.array_equal(pairs[:,0],baseline),"shared starting objective")
        h=hashlib.sha256()
        for key in sorted(v.blobs):
            h.update(key[0].encode("ascii")+bytes([key[1]])+v.blobs[key])
        print("same projections J8",index,name,len(common),*pairs.sum(axis=0),
              "all fitted",len(v.blobs),h.hexdigest(),flush=True)


def calibration_stamp(physical):
    return [hashlib.sha256(v.tobytes()).hexdigest() for v in
            (physical.cal,physical.basis,physical.spectrum)]


def bootstrap_stats(values,draws):
    means=values.mean(axis=1)[draws].mean(axis=1)
    # Recompute the pooled quantile. Averages of per-document quantiles differ.
    high=np.empty(len(draws))
    for start in range(0,len(draws),128):
        rows=draws[start:start+128]
        high[start:start+len(rows)]=np.quantile(values[rows,:,0].reshape(len(rows),-1),.95,axis=1)
    return np.column_stack((means[:,0],high,means[:,1:]))


def paired(scores,domains):
    """Resample whole documents with matching draws in every arm."""
    import json
    import torch
    from distributions import summarize,gates
    data={a:torch.stack(rows) for a,rows in scores.items() if a!="teacher"}
    n=len(data["gguf"])
    size=n//3
    check(n in (24,48) and len(domains)==3 and all(v.shape==(n,111,5) for v in data.values()),
          "bootstrap inputs")
    for name,block in [("all",slice(None))]+[(d,slice(i*size,(i+1)*size)) for i,d in enumerate(domains)]:
        stats={a:summarize(t[block]) for a,t in data.items()}
        print("GGUF gates",name,json.dumps({a:gates(stats["gguf"],stats[a])
              for a in ("ordered","mid_both",*ARMS)}),flush=True)
        for ref in ("ordered","mid_both"):
            # Zero slack comparisons are descriptive. Only GGUF has a tolerance gate.
            print("no worse",name,ref,json.dumps({a:{
                k:(stats[a][k]>=stats[ref][k] if k in ("top1","top5") else stats[a][k]<=stats[ref][k])
                for k in ("kl","kl95","js","ppl","top1","top5")}
                for a in ("mid_both",*ARMS) if a!=ref}),flush=True)
    draws=np.random.default_rng(570).integers(0,size,(10000,3,size))
    draws=(draws+size*np.arange(3)[None,:,None]).reshape(len(draws),n)
    boot={a:bootstrap_stats(v.numpy(),draws) for a,v in data.items()}
    for ref in ("gguf","ordered","mid_both"):
        for arm in ("mid_both",*ARMS):
            if arm==ref:
                continue
            trial,base=boot[arm],boot[ref]
            check(np.all(base[:,:3]>0),"bootstrap denominator")
            delta=trial-base
            delta[:,:3]=trial[:,:3]/base[:,:3]
            delta[:,5]=np.exp(delta[:,5])
            check(np.isfinite(delta).all(),"bootstrap range")
            print("paired 95%",ref,arm,"KL KL95 JS top1_delta top5_delta PPL",
                  json.dumps(np.quantile(delta,[.025,.975],axis=0).tolist()),flush=True)
