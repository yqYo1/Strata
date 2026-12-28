"""Build the two-phase graph preparation experiment from the pinned serial worker."""

import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_link
from pp_link import ROOT, BASE, BUILD, check, sources, env, manifest, digest, command
import dual_unit as unit
import verified_generator
import value_build
import value_mirror
from run import LOCK

GEN = pp_link.public.build.GEN
VERIFY = pp_link.CORE / "verify.cpp"
FILES = value_build.FILES + tuple(
    str(Path(p).resolve().relative_to(ROOT))
    for p in (__file__, verified_generator.__file__, value_mirror.__file__)
)
BEFORE_READY = r"""        if (const char* policy = std::getenv("STRATA_ROW_CAPTURE_START")) {
            if (!row_full_context || o.spec != 8 || o.spec_split ||
                (*policy != '0' && *policy != '1') || policy[1] ||
                std::getenv("STRATA_VERIFY_STEPPED") || std::getenv("STRATA_VERIFY_EAGER")) {
                std::fprintf(stderr,"unsupported serial capture test\n");
                return 1;
            }
            const auto t = Clock::now();
            if (*policy == '1' && !ver.warm(err)) {
                print_start_refusal("serial verifier warmup", err);
                return 1;
            }
            std::fprintf(stderr,"ROWSTART %c %lld\n",*policy,
                         (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count());
        }
"""
CLOCK = r"""namespace {
struct SerialCaptureCost {
    static long long cpu() {
        timespec ts{};
        if (::clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0)
            throw std::runtime_error("process clock during graph preparation");
        return static_cast<long long>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
    }
    const bool sampled = std::getenv("STRATA_DECODE_TIMING") != nullptr;
    const Clock::time_point start = sampled ? Clock::now() : Clock::time_point{};
    const long long before = sampled ? cpu() : 0;
    void emit(int width) const {
        if (!sampled) return;
        const long long used = cpu() - before;
        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start);
        std::fprintf(stderr,"ROWCAPTURE %d %lld %lld\n", width, (long long)dt.count(), used);
    }
};
}

"""


def splice(src, anchor, code):
    check(src.count(anchor) == 1, anchor)
    return src.replace(anchor, code + anchor)


def verifier(src):
    check(
        (BASE / VERIFY.name).read_text() == src
        and digest(BASE / VERIFY.name)
        == "8f1bfcedeb80fb55ae671efa4b4eccb0647c6af5e6c87af513e1c5116fe2b97a",
        "verifier source",
    )
    src = splice(src, "#include <chrono>", "#include <time.h>\n#include <stdexcept>\n")
    src = splice(src, "bool Verifier::capture(int T, std::string &err) try {", CLOCK)
    at = src.index("bool Verifier::capture(int T, std::string &err) try {")
    start = src.index("    if (ep_on() && ar_off_) {", at)
    check(start < src.index("    const bool ok = record_window(T, cs_, rerr);", at), "serial capture")
    src = src[:start] + "    const SerialCaptureCost cost;\n" + src[start:]
    src = splice(
        src,
        '    std::fprintf(\n        stderr,\n        "strata verify: captured the %d-token',
        "    cost.emit(T);\n",
    )
    a = src.index("bool Verifier::capture_commit(")
    b = src.index("void Verifier::stage_inputs(", a)
    tail = splice(
        src[a:b],
        "    if (DPCT_CHECK_ERROR(dpct::experimental::begin_recording(cs_))",
        "    const SerialCaptureCost cost;\n",
    )
    tail = splice(tail, "    return true;\n}\ncatch", "    cost.emit(0);\n")
    return src[:a] + tail + src[b:]


def validate():
    gen = verified_generator.read(FILES)
    contents = sources()
    return {
        GEN: splice(
            gen,
            "        const int64_t input_output_limit = o.max_context - (row_full_context ? 0 : 8);",
            BEFORE_READY,
        ),
        VERIFY: verifier(contents[VERIFY]),
        pp_link.QSA: value_mirror.render(),
    }


def identity(work, rev, products):
    unit.identity(work, rev, products, FILES)
    for path, text in validate().items():
        check((work / path.name).read_text() == text, "serial capture unit changed")


def build():
    inputs = validate()
    check(list(inputs) == [GEN, VERIFY, pp_link.QSA] and set(inputs).issubset(sources()), "serial units")
    lines = subprocess.check_output(
        ["/usr/bin/ninja", "-t", "commands", "strata"], cwd=BUILD, text=True, timeout=30
    ).splitlines()
    link = shlex.split(lines[-1])[2:-2]
    check(link[link.index("-o") + 1] == "strata" and link.count("libstrata_engine.a") == 2, "base link")
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    at = link.index("libstrata_engine.a")
    flags = {}
    for path in inputs:
        (line,) = [line for line in lines if line.endswith(" -c " + str(path))]
        args = shlex.split(line)
        flags[path] = args[: args.index("-MD")] + ["-iquote", path.parent]
    environment = env()
    work = Path(tempfile.mkdtemp(prefix="strata-row-mirror-"))
    print(sys.argv[1], work, flush=True)
    link[link.index("-o") + 1] = work / "strata"
    hashes = {}

    def guard():
        check(inputs == validate(), "serial generator drift")
        for path, sha in hashes.items():
            check(digest(path) == sha, ("file changed", path))

    for path, text in inputs.items():
        source = work / path.name
        obj = work / (path.stem + ".o")
        source.write_text(text)
        check(source.read_text() == text, "serial capture source")
        hashes[source] = digest(source)
        guard()
        print(command(flags[path] + ["-o", obj, "-c", source], BUILD, environment, 900), flush=True)
        hashes[obj] = digest(obj)
    objects = [BASE / n for n in ("engine_host.o", "engine_device.o", "sweep.o")]
    objects.extend((work if p in inputs else BASE) / (p.stem + ".o") for p in sources())
    check(
        sum(p.parent == work for p in objects) == 3 and len(objects) == len(set(objects)), "mixed link set"
    )
    guard()
    print(command(link[:at] + objects + link[at:], BUILD, environment, 900), flush=True)
    guard()
    print(json.dumps(manifest(work)), flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build()
