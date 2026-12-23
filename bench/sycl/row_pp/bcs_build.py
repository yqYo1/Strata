"""PP only. Feed the admitted host spans to the existing Level Zero list."""
import fcntl
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from row_pp import build as bridge
from row_service import ROOT, git, check

base_render = bridge.render


def render():
    text = base_render()

    def replace(old, new):
        nonlocal text
        check(text.count(old)==1, old)
        text = text.replace(old, new)

    replace("            direct->append(weights,stage,bytes);", """
            const auto& batch=cache[l];
            if (batch.host) {
                const size_t stride=Layout::stride(l);
                for (int i=0;i<batch.count;) {
                    const int end=batch.run_end(i);
                    direct->append(weights+i*stride,batch.host+batch.misses[i]*stride,(end-i)*stride);
                    i=end;
                }
            } else {
                direct->append(weights,stage,bytes);
            }""")

    # Only enable the new list after validating every layer and the bridge.
    anchor="        if(valid) for(int l=0;l<40;++l) s.cache[l].host=bases[l];"
    replace(anchor, anchor+"""
        if (const char* bcs=std::getenv("STRATA_ROW_PP_BCS")) {
            if (s.direct || s.profile || s.first_mode || *bcs<'0' || *bcs>'2' || bcs[1])
                throw std::runtime_error("PP copy configuration");
            if (valid && *bcs!='0') {
                auto config=native::copy_config(s.q,1);
                config.flags|=ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY;
                s.direct=std::make_unique<native::NativeCopyList>(
                    ctx,sycl::get_native<native::backend>(s.q.get_device()),config);
                for (const auto& batch:s.cache)
                    s.direct->validate_endpoints(s.q,s.weights,batch.host);
                s.upload_mode=*bcs-'0';
            }
        }""")
    # Staging already joins its pack/upload future. Host spans have no
    # packer. Only mode 2 layers after zero own an upload future here.
    anchor="    if(!cached && s.stage && !host) {"
    replace(anchor, """    if(host && s.upload_mode==2 && layer>0) s.pending.get();
"""+anchor)
    replace("                packed.get();", """                if(!s.cache[next].host) packed.get();
                else if(packed.valid()) throw std::runtime_error("unexpected PP packer");""")
    return text


def inputs():
    bridge_inputs()
    path=Path(__file__).resolve()
    check(git(ROOT,"show",sys.argv[1]+":"+str(path.relative_to(ROOT)))==path.read_bytes(),path)
    check(git(ROOT,"show",bridge.service.BRIDGE_REV+":bench/sycl/row_pp/build.py")
          ==Path(bridge.__file__).read_bytes(),"original recipe")


bridge_inputs = bridge.inputs
if __name__=="__main__":
    # Keep the pinned build recipe and its before/after guards intact.
    bridge.inputs = inputs
    bridge.render = render
    with bridge.LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bridge.build()
