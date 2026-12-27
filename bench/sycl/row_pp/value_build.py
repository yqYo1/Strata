"""Substitute the value-only PP kernel in the verified 1M serial worker."""

import fcntl
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dual_unit as unit
import pp_link
import value_unit
from dual_unit import LOCK, ROOT, check

FILES = pp_link.FILES + tuple(
    str(Path(p).resolve().relative_to(ROOT))
    for p in (__file__, unit.__file__, pp_link.__file__, value_unit.__file__)
)


def render():
    source = value_unit.render()
    check(
        sha256(source.encode()).hexdigest()
        == "94ce10c02b37844d193e6b0a7fb9368430f18e0ff2dc7af1c0e747f62afda6f7",
        "component identity before host dispatch",
    )

    def change(old, new):
        nonlocal source
        check(source.count(old) == 1, old)
        source = source.replace(old, new)

    change(
        """const bool value_rows = qwen4_prefill==5;
    if (value_rows) qwen4_prefill = 1;""",
        """static const int pv_mode = [] {
        const char* v = std::getenv("STRATA_ROW_PP_VALUE");
        if (!v) return 0;
        if (*v<'0' || *v>'2' || v[1]) throw std::runtime_error("bad value comparison");
        return *v-'0';
    }();
    if (pv_mode && qwen4_prefill!=1) throw std::runtime_error("expected paired QSA");""",
    )
    change(
        """if (value_rows) launch<2, 2, true, 5>(*st, b, nb);
        else if (qwen4_prefill == 1) launch<2, 2, true, 1>(*st, b, nb);""",
        r"""if (qwen4_prefill == 1) {
            if (!st->is_in_order() || nb!=n_q || nb>2048)
                throw std::runtime_error("unexpected paired shape");
            if (pv_mode==0) launch<2, 2, true, 1>(*st,b,nb);
            else if (pv_mode==1) launch<2, 2, true, 5>(*st,b,nb);
            else {
                const size_t size = size_t(nb)*16*HD;
                const size_t bytes = size*sizeof(float);
                std::vector<float> control(size), candidate(size);
                launch<2, 2, true, 1>(*st,b,nb);
                st->memcpy(control.data(),b.attn,bytes).wait_and_throw();
                st->memset(b.attn,255,bytes);
                launch<2, 2, true, 5>(*st,b,nb);
                st->memcpy(candidate.data(),b.attn,bytes).wait_and_throw();
                size_t count=0,first=size;
                double worst=0.;
                for(size_t j=0;j<size;++j) {
                    if(!std::isfinite(control[j]) || !std::isfinite(candidate[j]) ||
                       std::memcmp(&control[j],&candidate[j],sizeof(float))) {
                        if(!count) first=j;
                        ++count;
                        const double diff=std::abs(double(control[j])-candidate[j]);
                        if(diff>worst) worst=diff;
                    }
                }
                if(count) {
                    std::fprintf(stderr,"ROWVALUE_DIFF %zu %zu %a %a %a\n",count,first,
                                 double(control[first]),double(candidate[first]),worst);
                    throw std::runtime_error("paired value mismatch");
                }
            }
            std::fprintf(stderr,"ROWVALUE %d %lld\n",pv_mode,(long long)nb);
        }""",
    )
    return source


def validate():
    unit.validate(FILES)
    pp_link.inputs()


def identity(work, revision, products):
    validate()
    check(work != pp_link.CAPACITY, "dedicated link")
    unit.identity(work, revision, products, FILES)
    check((work / pp_link.QSA.name).read_text() == render(), "verified PP values")


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        pp_link.relink(render, "strata-row-value-model-")
        validate()
