"""Observe actual native L1 operands and results on both sides of placement."""
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import CORE, BUILD, HERE, LOCK, check, command, env, inputs, manifest, patch

CAPTURE=r"""
            if(l==1 && T==4 && n==4 && !tb) {
                auto p=nine::device;
                cs->memcpy(p->counts,p_counts,sizeof(p->counts));
                cs->memcpy(p->start,p_start,sizeof(p->start));
                cs->memcpy(p->dst,p_dst,sizeof(p->dst));
                cs->memcpy(p->tok,p_tok,sizeof(p->tok));
                cs->memcpy(p->ptr,p_ptr,sizeof(p->ptr));
                cs->memcpy(p->xq,nat_xq_,sizeof(p->xq));
                cs->memcpy(p->hq,static_cast<uint8_t*>(hit_scratch_)+3*32*512*sizeof(float),sizeof(p->hq));
                cs->memcpy(p->output,hit_out,sizeof(p->output));
            }
"""

ARM=r"""
        nine::armed=windows==4 && l==1;
        if(nine::armed) {
            nine::require(!tb && G==1 && T==4 && n==4 && ss.k==8 && g.n_embd==2048);
            std::memcpy(nine::x,h_x_,sizeof(nine::x));
            std::memcpy(nine::ids,h_ids_,sizeof(nine::ids));
            for(int r:nine::rank) nine::require(nine::ids[r]==9);
        }
"""

READ=r"""
    if(windows==4) {
        nine::Snapshot s;
        cs_->memcpy(&s,nine::device,sizeof(s)).wait_and_throw();
        nine::require(T==4 && h_res_ && s.counts[2]==0 && s.counts[0]>=0 && s.counts[0]<=32 &&
                      s.start[0]==0 && s.start[s.counts[0]]==s.counts[1] && s.counts[1]<=32);
        nine::save("x",nine::x,sizeof(nine::x));
        nine::save("ids",nine::ids,sizeof(nine::ids));
        nine::save("xq",s.xq,sizeof(s.xq));
        int slot=h_res_[256+9], found=0;
        for(int g=0;g<s.counts[0];++g) {
            nine::require(s.start[g]>=0 && s.start[g]<s.start[g+1] && s.start[g+1]<=32);
            for(int i=s.start[g];i<s.start[g+1];++i) {
                int r=s.dst[i];
                nine::require(r>=0 && r<32 && s.tok[i]==r/8);
                if(nine::ids[r]!=9) continue;
                nine::require(found<4 && r==nine::rank[found] && slot>=0 &&
                              slot<hits_.n_slots && hits_.slot_off &&
                              s.ptr[g]==uintptr_t(hits_.cache_base+hits_.slot_off[slot]));
                if(!found) {
                    std::vector<uint8_t> blob(nine::bytes);
                    cs_->memcpy(blob.data(),hits_.cache_base+hits_.slot_off[slot],blob.size()).wait_and_throw();
                    nine::save("blob",blob.data(),blob.size());
                }
                nine::save(("hq"+std::to_string(found)).c_str(),s.hq[i],576);
                nine::save(("gpu"+std::to_string(found)).c_str(),s.output[r],8192);
                ++found;
            }
        }
        nine::require(found==(slot>=0?4:0));
        std::fprintf(stderr,"NINE slot=%d rows=%d\n",slot,found);
    }
"""

CPU=r"""
    if(nine::armed) {
        nine::require(d.layers==1 && native && n_tok==4 && k==8 && !d.pcie_num);
        for(int r:nine::rank) nine::require(ids[r]==9 && kind[r]==kind[2]);
        if(kind[2]<0) {
            int found=0;
            for(int i=0;i<njobs;++i) {
                auto& j=d.jobs_multi[i];
                if(j.out[0]!=out+2*H) continue;
                const auto& f=lay.fmt[1];
                nine::require(j.nt==4 && f.gu_type==8 && f.d_type==14 && f.act_bytes==2176 &&
                              f.h_bytes==584 && f.bytes==nine::bytes);
                nine::save("blob",j.blob,nine::bytes);
                float hidden[4][512],result[4][2048];
                alignas(64) uint8_t packed[4][584];
                float* ff[4]; float* y[4]; const void* hq[4];
                for(int t=0;t<4;++t) {
                    nine::require(j.out[t]==out+nine::rank[t]*H);
                    ff[t]=hidden[t]; y[t]=result[t]; hq[t]=packed[t];
                    nine::save(("act"+std::to_string(t)).c_str(),j.nact[t],2176);
                    nine::save(("cpu"+std::to_string(t)).c_str(),j.out[t],8192);
                }
                native_gu_rows(f,j.blob,j.nact,4,ff,0,512);
                for(int t=0;t<4;++t) native_quant_h(f,hidden[t],packed[t]);
                native_down_rows(f,j.blob,hq,4,y,0,2048);
                nine::save("hidden",hidden,sizeof(hidden));
                nine::save("packed",packed,sizeof(packed));
                nine::save("replay",result,sizeof(result));
                ++found;
            }
            nine::require(found==1);
        }
    }
"""


def sources():
    verify=CORE/"verify.cpp"
    arena=CORE/"expert_source.cpp"
    scratch="        hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>("
    group="            grouped(p_ptr, p_start, p_counts, 0, hit_out);"
    service='        progress_at("verify window: the CPU experts of layer", l);'
    done="    if (wait_failed(pos0, T, G, false, err)) return false;"
    return {verify:patch(verify,"nine.hpp",[
        (scratch,"        nine::device=b.take<nine::Snapshot>(1);\n"+scratch),
        (group,group+CAPTURE),(service,ARM+service),(done,done+READ)]),
        arena:patch(arena,"nine.hpp",[('    pt("ran");',CPU+'    pt("ran");')])}


def build():
    inputs()
    rendered=sources()
    work=Path(tempfile.mkdtemp(prefix="strata-nine-"))
    print(work,flush=True)
    lines=subprocess.check_output(["/usr/bin/ninja","-t","commands","strata"],cwd=BUILD,text=True).splitlines()
    environment=env()
    objects=[]
    for path,data in rendered.items():
        source=work/path.name
        source.write_text(data)
        obj=work/(path.stem+".o")
        flags,=[shlex.split(s) for s in lines if s.endswith(" -c "+str(path))]
        command(flags[:flags.index("-MD")]+["-iquote",path.parent,"-o",obj,"-c",source],BUILD,environment,900)
        objects.append(obj)
        print(obj,flush=True)
    link=shlex.split(lines[-1])[2:-2]
    check(link[link.index("-o")+1]=="strata" and link.count("libstrata_engine.a")==2,"link")
    link[link.index("-o")+1]=work/"strata"
    at=link.index("libstrata_engine.a")
    command(link[:at]+objects+link[at:],BUILD,environment,900)
    inputs()
    for path,data in sources().items():
        check((work/path.name).read_text()==data,path)
    print(json.dumps(manifest(work)),flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        build()
