"""Attribute handoff changes at fixed gate/up. Run with the quality venv."""
import fcntl
import sys
from importlib.metadata import version

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import LOCK, PACKET, check, guard


def main():
    guard()
    check(version("torch") == "2.15.0+cpu" and version("numpy") == "2.5.5", "quality environment")
    import numpy as np
    import torch
    torch.set_num_threads(6)
    from torch.nn.functional import silu

    def diff(x, y):
        return int(np.count_nonzero(x.view('i4') != y.view('i4')))

    with PACKET.open("rb") as f:
        def take(dtype, shape):
            return np.fromfile(f, dtype, int(np.prod(shape))).reshape(shape)

        def part(k, bits):
            n = 1048576//k
            x = take('f', (32,k))
            sign = take('f', (k,))
            a = take('i1', (32,k))
            step = take('f', (32,1))
            f.seek(2*n*k, 1)
            raw = take('i4', (32,n))
            y = take('f', (32,n))
            f.seek(n*(k*bits//8+k//32), 1)
            unit = take('f2', (n,)).astype('f')
            check(diff(y, raw.astype('f')*unit*step)==0, "projection")
            return x, sign, a, step, raw, unit, y

        for layer, bits, changes in ((0,4,(343,0,2,3576)),(5,6,(344,0,1,2016))):
            g, u = part(2048,4)[-1], part(2048,4)[-1]
            x, sign, a, step, raw, unit, y = part(512,bits)
            t = torch.from_numpy(g)
            exp = torch.exp(-t).numpy()
            check(diff(silu(t).numpy()*u,x)==0, "offline replay")
            z = -g
            n = np.trunc(z*np.float32(1.4426950408889634)+np.copysign(np.float32(.5),z))
            r = (z-n*np.float32(.693145751953125))-n*np.float32(1.4286068203094172e-6)
            p = np.float32(1/40320)
            for den in (5040,720,120,24,6,2,1,1):
                p = p*r+np.float32(1/den)
            poly = np.ldexp(p,n.astype('i4'))
            gold = g.astype('d')/(1+np.exp(z.astype('d')))*u
            for name, e in (("torch",exp),("poly",poly),("fp64",np.exp(z.astype('d')).astype('f'))):
                den = 1+e
                val = (g/den)*u
                v = val*sign
                for j in range(9):
                    b = v.reshape(-1,2,1<<j)
                    l = b[:,0].copy()
                    b[:,0] += b[:,1]
                    b[:,1] = l-b[:,1]
                v *= np.float32(512**-.5)
                d = np.abs(v).max(axis=1,keepdims=True)/127
                got = (diff(val,x), int(np.count_nonzero(a!=np.rint(v/d))),
                       diff(step,d/4096),diff(y,raw.astype('f')*unit*(d/4096)))
                if name == "poly":
                    check(got == changes, "native replay")
                print(layer,name,*got,diff(g*(1/den)*u,x),diff(g*u/den,x),
                      float(np.linalg.norm(val-gold)/np.linalg.norm(gold)),flush=True)
            print(layer,"offline",float(np.linalg.norm(x-gold)/np.linalg.norm(gold)),flush=True)
        check(not f.read(1),"packet end")
    guard()


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
