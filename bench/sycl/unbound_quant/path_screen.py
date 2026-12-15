"""Calibration-free reconstruction screen. No timing or quality qualification."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from verify_full import guard, verify


def compare(held):
    import numpy as np
    from bf16_slices import ROWS, selections, target
    from gain_path import encode_path, expand, path_codes
    from integer_groups import unpack_fixed, avx2_reference, xe2_dot, xe2_pack, xe2_vnni

    sha=("9309201233afffbfad4873c9a52212e9f935a130fc75f63a6472c5d2f2a7339b",
         "581f21cdc68734593564dc03267a4e4b1e80f348702ec66ee98b76dbeda400c0")[held]
    raw=target(held).read_bytes()
    verify(hashlib.sha256(raw).hexdigest()==sha,"sample")
    bf=(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4')
    rng=np.random.default_rng(570 if held else 5600)
    x={k:rng.integers(-127,128,(16,k),dtype=np.int16).astype('i1') for k in (2048,512)}
    totals={p:np.zeros((4,2),'d') for p in ('all','gate','up','down')}
    pos=0
    for layer,part,expert,k in selections(held):
        w=bf[pos:pos+ROWS*k].reshape(ROWS,k)
        pos+=ROWS*k
        act=x[k]
        values=[w]
        for mode in range(3):
            packed=encode_path(w,np.ones((1,k),'f'),mode)
            p=unpack_fixed(packed)
            v=expand(p,mode)
            codes,unit=path_codes(w,np.ones((1,k),'f'),mode)
            verify(np.array_equal(v,codes) and np.array_equal(unit,p.scale),"streaming")
            verify(v.min()>=-120 and v.max()<=112,"range")
            dot=v.astype('i')@act.astype('i').T
            for i,a in enumerate(act):
                verify(np.array_equal(avx2_reference(v,a),dot[:,i]),"AVX2")
            bits,gains=xe2_pack(p)
            base=xe2_vnni(bits,gains)
            # Independently reconstruct offsets from packed gain fields.
            gain=np.stack([gains&15,gains>>4],axis=3).reshape(bits.shape)
            phase=np.zeros_like(gain)
            if mode==1:
                phase[:,:,1:,:]=gain[:,:,:-1,:]&1
                phase[:,-2:,1::2,:]=phase[:,-2:,::2,:]
            elif mode==2:
                phase.fill(1)
            bias=(phase*(gain//2)).repeat(2,2).astype('i1')
            adjusted=base.view('i1').reshape(*base.shape,4)+bias[...,None]
            vnni=adjusted.copy().view('<u4').reshape(base.shape)
            for m in (0,8):
                verify(np.array_equal(xe2_dot(vnni,act[m:m+8]),dot[:,m:m+8]),"XMX")
            values.append(w-v*p.scale.astype('f')[:,None])
        for i,value in enumerate(values):
            d=value.astype('d')
            pair=[np.sum(d*d),np.sum((d@act.T)**2)]
            totals[part][i]+=pair
            totals['all'][i]+=pair
    verify(pos==len(bf),"coverage")
    print(held,json.dumps({key:np.sqrt(v[1:]/v[0]).tolist() for key,v in totals.items()}),flush=True)


if __name__=="__main__":
    guard()
    compare(False)
    compare(True)
    guard()
