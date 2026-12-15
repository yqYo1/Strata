"""Two-state search over existing 32-weight packets. Original offline experiment."""
import numpy as np
from numba import njit, prange
from integer_groups import Packed, nibbles, split, pack_fixed, unpack_fixed


@njit
def _path(row, h, pos, size, step, offset_mode, trace, scratch):
    # The entering state selects a second lattice. The outgoing state is
    # already encoded by the gain nibble. Reset at each K32 DPAS boundary.
    cost0, cost1 = 0., np.inf
    for group in range(32//size):
        lo = pos + group*size
        next0, next1 = np.inf, np.inf
        for state in range(2):
            prefix = cost1 if state else cost0
            if not np.isfinite(prefix):
                continue
            for gain in range(1, 16):
                bias = state*(gain//2) if offset_mode==1 else (gain//2 if offset_mode==2 else 0)
                cost = prefix
                for j in range(lo,lo+size):
                    q = min(max(np.rint((row[j]/step-bias)/gain), -8), 7)
                    d = row[j] - (q*gain+bias)*step
                    cost += h[j]*d*d
                if gain%2:
                    if cost < next1:
                        next1 = cost
                        trace[group,1] = state*16+gain
                elif cost < next0:
                    next0 = cost
                    trace[group,0] = state*16+gain
        cost0, cost1 = next0, next1
    state = int(cost1<cost0)
    for group in range(32//size-1,-1,-1):
        edge = trace[group,state]
        state = edge//16
        gain = edge%16
        for i in range(size//8):
            scratch[pos//8+group*(size//8)+i] = gain
    return min(cost0,cost1)


@njit(parallel=True)
def _choose(rows, importance, steps, mode):
    n,k=rows.shape
    units=np.empty(n,np.float32)
    choices=np.empty((n,k//8),np.uint8)
    for i in prange(n):
        h=importance[i//(n//len(importance))]
        trace=np.empty((4,2),np.int32)
        scratch=np.empty(k//8,np.uint8)
        best=np.inf
        for s in range(len(steps)):
            step=np.float64(steps[s,i])
            cost=0.
            for pos in range(0,k,32):
                cost+=_path(rows[i],h,pos,8 if pos<k-64 else 16,step,mode,trace,scratch)
            if cost<best:
                best=cost
                units[i]=step
                choices[i]=scratch
    return choices,units


def offsets(g, mode):
    if mode==0:
        return np.zeros_like(g)
    if mode==2:
        return g//2
    if mode!=1:
        raise ValueError("mode")
    prior = np.zeros_like(g)
    prior[:,1:] = g[:,:-1]&1
    prior[:,::4] = 0
    prior[:,-8:] = prior[:,-8:].reshape(len(g),2,4)[:,:,[0,0,2,2]].reshape(len(g),8)
    return prior*(g//2)


def expand(p, mode):
    g=split(p.gains)
    return p.expand()+offsets(g,mode).repeat(8,axis=1).astype('i1')


def encode_path(w, h, mode):
    if (w.ndim!=2 or w.shape[1] not in (2048,512) or not len(w) or not np.isfinite(w).all()
            or h.ndim!=2 or not len(h) or len(w)%len(h) or h.shape[1]!=w.shape[1]
            or not np.isfinite(h).all() or h.min()<=0 or mode not in (0,1,2)):
        raise ValueError("invalid group input")
    peak=np.maximum(w.max(1)/7,-w.min(1)/8)
    steps=np.maximum(peak*np.array([1,.95,.90,.85,.80],'f')[:,None]/15,2**-24).astype('<f2').astype('f')
    if not np.isfinite(steps).all():
        raise ValueError("step range")
    g,unit=_choose(w,h,steps,mode)
    bias=offsets(g,mode)
    z=w.reshape(len(w),-1,8).astype('d')/unit[:,None,None]
    q=np.clip(np.rint((z-bias[...,None])/g[...,None]),-8,7).astype('i1')
    codes=nibbles((q.reshape(w.shape)&15).astype('u1'))
    vec=(q.astype('i')*g[...,None]+bias[...,None]).reshape(w.shape)
    weights=vec.reshape(len(h),-1,w.shape[1])*h[:,None]
    dot=(weights*w.reshape(weights.shape)).sum(2).ravel()
    sq=(weights*vec.reshape(weights.shape)).sum(2).ravel()
    fit=np.divide(dot,sq,out=unit.astype('d'),where=sq>0).astype('<f2').astype('d')
    take=(fit>0)&np.isfinite(fit)&((fit-unit)*((fit+unit)*sq-2*dot)<=0)
    p=Packed(codes,nibbles(g),np.where(take,fit,unit).astype('<f2'))
    data=pack_fixed(p)
    decoded=expand(unpack_fixed(data),mode)
    if data.nbytes*8!=w.size*4.5 or not np.array_equal(vec,decoded):
        raise ValueError("payload or expansion mismatch")
    return data
