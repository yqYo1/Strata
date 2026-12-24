"""Build the shared RoPE placement experiment against the pinned G25 BCS worker."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from capture import BUILD, SOURCE, check, command, digest, env

LAYER = SOURCE/"engine/sycl/src/core/layer.cpp"


def render():
    check(digest(LAYER)=="e890725d9350ac134d128d90f8ab85f0fd4ba040b43363a25a5e68266bfc7d76", "layer input")
    text = LAYER.read_text()
    # The table shares the lifetime of the first QSA layer's mapped KV.
    # Leave the original KV prefix, including its padding, completely intact.
    for old, new in [
        ("uint64_t qsa_state_bytes(", """static uint64_t common_rope_host_bytes(const QsaShapes& s, int64_t cells, const KvPlan& p) {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_ROW_HOST_ROPE");
        return v && v[0]=='1' && !v[1];
    }();
    return enabled && p.mode==1 && g_kv_nvfp4 && s.n_rot==64 && cells==1048576
        ? uint64_t(cells) * 64 * sizeof(float) : 0;
}

uint64_t qsa_state_bytes("""),
        ("if (with_rope) n +=", "if (with_rope && !common_rope_host_bytes(s,max_cells,p)) n +="),
        ("    if (share_rope != nullptr) {", """    const auto extra = share_rope ? 0 : common_rope_host_bytes(s,max_cells,p);
    if (share_rope != nullptr) {"""),
        ("    } else {\n        st.cos_tab = c.take", "    } else if (!extra) {\n        st.cos_tab = c.take"),
        ("qsa_kv_format(st)) + 4 * 256;", "qsa_kv_format(st)) + 4 * 256 + extra;"),
        ("        Cursor hc{d};", r"""        if (extra) {
            st.cos_tab = reinterpret_cast<float*>(d + (bytes - extra));
            st.sin_tab = st.cos_tab + extra / (2 * sizeof(float));
            std::fprintf(stderr,"ROWROPE host %llu %llu\n",
                         (unsigned long long)(bytes-extra),(unsigned long long)extra);
        }
        Cursor hc{d};"""),
        ("    }\n    // THE ROPE TABLE", """        if (extra && hc.used > bytes - extra) return 0;
    }
    // THE ROPE TABLE"""),
    ]:
        check(text.count(old)==1,old)
        text = text.replace(old,new)
    return text


def build(service):
    path = Path(__file__).resolve()
    rev = sys.argv[1]
    def guard():
        check(service.git(service.ROOT,"show",rev+":"+str(path.relative_to(service.ROOT)))==path.read_bytes(),
              "rope recipe")
        service.verify()

    guard()
    text = render()
    route = service.route
    lines = subprocess.check_output(["/usr/bin/ninja","-t","commands","strata"],cwd=BUILD,text=True).splitlines()
    flags, = [shlex.split(s) for s in lines if s.endswith(" -c "+str(LAYER))]
    link = shlex.split(lines[-1])[2:-2]
    check(link[link.index("-o")+1]=="strata","link output")
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    at = link.index("libstrata_engine.a")
    objects = [route.WORK/"engine_host.o", route.WORK/"engine_device.o", Path(service.BCS)/"sweep.o"]
    objects.extend(route.WORK/(p.stem+".o") for p in route.sources())
    work = Path(tempfile.mkdtemp(prefix="strata-row-rope-"))
    print(rev,work,flush=True)
    src = work/LAYER.name
    src.write_text(text)
    environment = env()
    obj = src.with_suffix(".o")
    command(flags[:flags.index("-MD")]+["-iquote",LAYER.parent,"-o",obj,"-c",src],BUILD,environment,900)
    obj_sha = digest(obj)
    link[link.index("-o")+1] = work/"strata"
    for phase in ("link","finish"):
        guard()
        check(src.read_text()==render() and digest(obj)==obj_sha,"layer drift")
        if phase=="link":
            command(link[:at]+objects+[obj]+link[at:],BUILD,environment,900)
    print(json.dumps(route.manifest(work)),flush=True)
