"""Private row-v1 physical-context gate. The public GEN guard stays intact."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent / "row_int"))
import readiness as route
from capture import BUILD, SOURCE, LOCK, check, command, digest, env
from run import ROOT, git

# Fail closed until the diagnostic's two products are pinned after build.
GATE_REV = "1e398e99bbf11d00a895df9fc28b637d5701f194"
GATE_PRODUCTS = {"generate.o":[2400816,"61c6d4bc33efca97c09a1a4abafeaa943e002dd36ec8b9f1e5ecd9de94f06fba"],"q4_context_gate":[167428920,"3fb7dd5b599153f0d25c9d95f6097c31f8fc0fb570253d467b0321e2a3df488b"]}
STATE = Path.home() / ".local/state/strata-sycl"
SELF = Path(__file__).resolve().relative_to(ROOT)


def verify():
    route.verify()
    check(git(ROOT, "show", f"{sys.argv[1]}:{SELF}") == Path(__file__).read_bytes(), "controller")


def build():
    # Use the exact row verifier objects in engine.build order. Only the
    # private generator includes the existing physical fill diagnostics.
    verify()
    commands = subprocess.check_output(["/usr/bin/ninja", "-t", "commands", "strata"],
                                       cwd=BUILD, text=True).splitlines()
    unit = SOURCE/"engine/sycl/src/program/generate.cpp"
    flags, = [shlex.split(s) for s in commands if s.endswith(" -c " + str(unit))]
    flags = flags[:flags.index("-MD")]
    work = Path(tempfile.mkdtemp(prefix="strata-row-gate-"))
    print(work, flush=True)
    environment = env()
    command([*flags, "-iquote", unit.parent, "-DSTRATA_Q4_CONTEXT_GATE=1",
             "-o", work/"generate.o", "-c", route.WORK/"generate.cpp"], BUILD, environment, 900)
    objects = [route.WORK/(name+".o") for name in ("engine_host","engine_device","sweep")]
    objects += [(work if p == unit else route.WORK)/(p.stem+".o") for p in route.sources()]
    check(objects.count(work/"generate.o")==1, "generator")
    link = shlex.split(commands[-1])[2:-2]
    check(link[link.index("-o")+1]=="strata", "link")
    link[link.index("-o")+1] = work/"q4_context_gate"
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    at = link.index("libstrata_engine.a")
    command(link[:at]+objects+link[at:], BUILD, environment, 900)
    verify()
    print(json.dumps(route.manifest(work)), flush=True)


def identity(work):
    verify()
    check(GATE_REV and GATE_PRODUCTS and route.manifest(work)==GATE_PRODUCTS, "gate products")
    git(ROOT, "merge-base", "--is-ancestor", GATE_REV, sys.argv[1])
    source = git(ROOT, "show", f"{GATE_REV}:{SELF}").decode()
    check(source.split("def build():")[1].split("def identity(")[0] ==
          Path(__file__).read_text().split("def build():")[1].split("def identity(")[0], "changed gate recipe")


def options(work, size):
    args, child = route.launch()
    args[0] = work/"q4_context_gate"
    args[args.index("--max-context")+1] = str(size)
    args[args.index("--prefill")+1] = "2048"
    args += ["--prefill-borrow","--kv-resident","20480","--pcie-frac","0","--adapt-async","0"]
    child.update(STRATA_ROPE_TABLE="1", STRATA_ROW_SWEEP="5", STRATA_ROW_OVERLAY=str(route.OVERLAY),
                 STRATA_ROW_REPORT="1", STRATA_ROW_WORDS="2", STRATA_ROW_PREFILL_CACHE="1",
                 STRATA_ROW_MIXED_AUDIT="1", STRATA_ROW_PROCESS_CPU="1", STRATA_ROW_POOL="4",
                 STRATA_SH_STREAM="0", STRATA_ROW_SKIP_Q8="1", STRATA_ROW_PLANES="7",
                 STRATA_QWEN4_LM_MAX_W="8192", STRATA_DOORBELL_CHECK="1",
                 STRATA_STATE_HASH="1", STRATA_STATE_HASH_GDN="1",
                 STRATA_QWEN4_DECODE_BUDGET="3", STRATA_TRACE="1",
                 STRATA_QWEN4_DECODE_WINDOWS="1")
    check(args[args.index("--prompt-cache")+1]=="2", "cache")
    return args, child


class Session:
    def __init__(self, proc, log):
        self.proc, self.log, self.offset = proc, log, 0

    def read(self, expect, msg=None):
        if msg:
            self.proc.stdin.write(msg.encode()+b"\n")
            self.proc.stdin.flush()
        lines = []
        for line in self.proc.stdout:
            check(len(lines)<100000 and self.log.tell()<64<<20 and len(line)<1<<20, "output")
            kind = line.split(maxsplit=1)[0]
            if kind == expect:
                return lines, line.split()
            check(kind not in (b"ERR",b"SERR",b"FATAL",b"ROWEND",b"RESTORED",b"SAVED"), line[:240])
            lines.append(line)
        raise RuntimeError("worker EOF")

    def frame(self):
        end = self.log.tell()
        frame = os.pread(self.log.fileno(), end-self.offset, self.offset)
        self.offset = end
        check(not re.search(rb"validation.*error|device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|streaming overflow",
                            frame, re.I), "runtime")
        return frame

    def step(self, ids, resume, outputs=0):
        n = len(ids)
        verb = f"GEN {outputs} temperature=0 " if outputs else "FILL "
        lines, _ = self.read(b"ROWEND", verb + ",".join(map(str, ids)))
        log = self.frame()
        for field in (b"REUSED",b"RESUME"):
            check([int(l.split()[1]) for l in lines if l.startswith(field+b" ")]==[resume], field)
        done = [l.split() for l in lines if l.startswith(b"DONE ")]
        fills = [l.split() for l in lines if l.startswith(b"FILLED ")]
        if outputs:
            check(not fills and len(done)==1 and int(done[0][1])==outputs, "GEN")
            tokens, layers = route.check_case("physical", ids, lines, log)
            check(layers==(n-1 if not resume else 0), "fresh layer work")
            check(all(0<=t<248320 for t in tokens), "vocabulary")
            if outputs>1:
                check(done[0][5]==b"length", "unexpected stop")
                check(int(done[0][7])>0, "no draft offers")
                windows = [tuple(map(int,row)) for row in re.findall(
                    rb"^strata qwen4 decode window: position=(\d+) generated=(\d+) width=(\d+) "
                    rb"accepted=(\d+) committed=(\d+)$", log, re.M)]
                print("windows", windows, flush=True)
                produced = 0
                for pos, count, width, accepted, committed in windows:
                    check(pos==n-1+produced and count==produced and
                          1<=committed<=width<=min(8,outputs-produced) and
                          accepted==committed-1, "decode boundary")
                    produced += committed
                check(produced==outputs and sum(w[2]-1 for w in windows)==int(done[0][7])
                      and sum(w[3] for w in windows)==int(done[0][6]), "decode totals")
        else:
            check(not done and len(fills)==1 and not any(l.startswith(b"T ") for l in lines), "FILL output")
            check(list(map(int, fills[0][1:]))==[n,resume,n-resume], "FILL extent")
            check(b"ROWSWEEP " not in log, "unexpected reread")
            tokens = []
        fields, = re.findall(rb"^strata serve: STATE_HASH L=(.*)$", log, re.M)
        extent, values = fields.split(maxsplit=1)
        check(int(extent)==n+max(0,outputs-1), "state extent")
        states = dict(v.split(b"=",1) for v in values.split())
        layers, = re.findall(rb"^strata serve: STATE_HASH_GDN (.*)$", log, re.M)
        check(len(layers.split())==30, "GDN layers")
        # Inactive page tails, the pooled spare row and draft-only storage
        # are not committed target state.
        key = tuple(states[k] for k in (b"gdn",b"ple",b"tail",b"pooled",b"kv",b"ple_prev"))
        print("state", n, resume, extent.decode(), b" ".join(key).decode(), flush=True)
        return tokens, (key, layers)


def exercise(work, size, path, ids, saved=None, expected=None, generation=None):
    args, child = options(work, size)
    available = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
    check(available >= (62 if size==route.CONTEXT else 48) * 1024**2, "RAM")
    cut = size-17
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(args, env=child, cwd=SOURCE/"terminal", stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=log)
        try:
            session = Session(proc, log)
            _, ready = session.read(b"READY")
            boot = session.frame()
            check(b"Qwen4 serial decode budget 3" in boot, "decode budget")
            check(int(ready[1])==size and b"DFlash2 drafter on" in boot and
                  b"selector codebooks: Q4_0 rows" in boot and b"PLE table locked in RAM" in boot and
                  f"KV streaming: 20480 of {size} cells".encode() in boot, "placement")
            free = int(re.search(rb"(\d+) MiB of VRAM free with everything loaded", boot)[1])
            check(free>=512, "VRAM")
            print("ready", size, free, flush=True)
            lines, error = session.read(b"ERR", "GEN 1 " + ",".join(map(str,ids)))
            check(not lines and b"exceeds the context" in b" ".join(error), "public guard")

            def replay():
                records = []
                old = cut
                for n in range(size-8,size+1):
                    _, state = session.step(ids[:n],old)
                    records.append(state)
                    old = n
                return records

            def restore():
                check((path.stat().st_size,digest(path))==saved, "snapshot changed")
                _, reply = session.read(b"RESTORED", f"RESTORE {path}")
                check(list(map(int,reply[1:3]))==[cut,saved[0]], "restore")

            if saved is None:
                first, _ = session.step(ids[:cut],0,1)
                ids[cut] = first[0]
                _, reply = session.read(b"SAVED", f"SAVE {path}")
                check(int(reply[1])==cut and 0<path.stat().st_size==int(reply[2])<=14<<30, "save")
                saved = path.stat().st_size, digest(path)
                print("saved", *saved, flush=True)
                expected = replay()
            restore()
            check(replay()==expected, "restored target state")
            restore()
            reply = session.step(ids[:size-16],cut,8)
            if generation is not None:
                check(reply==generation, "fresh generation IDs or committed target state")
            proc.stdin.write(b"QUIT\n")
            proc.stdin.flush()
            check(proc.wait(timeout=60)==0, "worker exit")
            session.frame()
            return saved, expected, reply
        except BaseException:
            print(os.pread(log.fileno(),1800,max(0,log.tell()-1800)), flush=True)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def run(size):
    check(size in (32768,262144,route.CONTEXT), "extent")
    work = Path(os.environ["STRATA_ROW_GATE"]).resolve(strict=True)
    identity(work)
    check(route.OVERLAY.parent==route.MODEL and digest(route.OVERLAY/"ready.json")==route.READY,"overlay")
    files = json.loads((route.OVERLAY/"ready.json").read_text())["files"]
    paths = route.assets(True)+[route.OVERLAY/p for p in files]+[route.OVERLAY/"ready.json"]
    baseline = route.stamp(paths)
    route.assets()
    for name,h in files.items():
        check(digest(route.OVERLAY/name)==h, name)
    check(shutil.disk_usage(STATE).free>=24<<30, "snapshot space")
    # Reuse the token fixture without its synthetic branch marker. The only
    # checkpoint for replay is the single live prefix written by SAVE.
    _, ids = next(route.prompts(True))
    ids[route.TURN] = 101
    ids = (ids+[102]*16)[:size]
    check(len(ids)==size and max(ids)<248045, "input")
    print("input", hashlib.sha256(",".join(map(str,ids)).encode()).hexdigest(), flush=True)
    with tempfile.TemporaryDirectory(prefix="row-session-",dir=STATE) as root:
        path = Path(root)/"tail.bin"
        evidence = ()
        for worker in ("warm","fresh"):
            identity(work)
            check(route.stamp(paths)==baseline, "assets")
            print(worker, flush=True)
            evidence = exercise(work,size,path,ids,*evidence)
    identity(work)
    check(route.stamp(paths)==baseline,"assets")
    print("PHYSICAL REPLAY PASS",size)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def expired(*_):
            raise TimeoutError("row physical context")
        signal.signal(signal.SIGALRM,expired)
        mode = os.environ["STRATA_ROW_EXTENT"]
        if mode=="build":
            build()
        else:
            size = int(mode)
            signal.alarm({32768:1800,262144:5400,1048576:21600}[size])
            run(size)
