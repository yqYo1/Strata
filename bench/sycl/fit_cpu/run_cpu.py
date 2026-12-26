"""Isolated decode projection comparison. No model or GPU access."""
import fcntl
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_int"))
from run import ROOT, LOCK, IC, check, command, digest, env, git, guard


def inputs():
    guard(overlay=True)
    check(set(HERE.iterdir()) == {HERE/"run_cpu.py", HERE/"projection.cpp"}, "files")
    for p in HERE.iterdir():
        check(git(ROOT, "show", sys.argv[1]+":"+str(p.relative_to(ROOT))) == p.read_bytes(), p)
    check("AMD Ryzen 5 5600X" in Path("/proc/cpuinfo").read_text(), "CPU")


def variant(header):
    text = header.read_text().replace("qwen4_row::decode", "qwen4_row::folded")
    # Bound per lane 8 * 2 * 15 * 127 = 30480. Keep six-bit fallback unchanged.
    for a, b in [
        ("dot[m]+=dot4(u,even)+dot4(v,odd);",
         """if constexpr(six) dot[m]+=dot4(u,even)+dot4(v,odd);
                    else dot[m]=_mm256_add_epi16(dot[m],_mm256_add_epi16(
                        _mm256_maddubs_epi16(u,fill(even)),_mm256_maddubs_epi16(v,fill(odd))));"""),
        ("int total=prepare?", """if constexpr(!six) dot[m]=_mm256_madd_epi16(dot[m],_mm256_set1_epi16(1));
                int total=prepare?""")
    ]:
        check(text.count(a) == 1, a)
        text = text.replace(a, b)
    return text


def main():
    inputs()
    inc = ROOT/"include/strata/sycl"
    source = variant(inc/"qwen4_row_decode.hpp")
    environment = env()
    with tempfile.TemporaryDirectory(prefix="strata-fit-cpu-", dir="/tmp") as d:
        tmp = Path(d)
        header = tmp/"fold.hpp"
        target = tmp/"component"
        header.write_text(source)
        inputs()
        print(command([IC+"/bin/icpx", "-O3", "-std=c++20", "-march=znver3", "-fp-model=precise",
                       "-ffp-contract=off", "-pthread", "-I", tmp, "-I", inc,
                       HERE/"projection.cpp", "-o", target], tmp, environment, 120), flush=True)

        def identity():
            return {p.name: (p.stat().st_size, digest(p)) for p in tmp.iterdir()}

        record = identity()
        check(set(record) == {"fold.hpp", "component"}, "products")
        print(sys.argv[1], record, flush=True)
        for reverse in (0, 1):
            inputs()
            check(header.read_text() == source and identity() == record, "binary or header")
            log = command([target, str(reverse)], tmp, environment, 90)
            print(log, flush=True)
            lines = iter(log.splitlines())
            for cores in (1, 6):
                for rows in (1, 2):
                    for a in (0, 1, 2, 2, 1, 0)*2:
                        row = next(lines).split()
                        check(list(map(int, row[:3])) == [rows, cores, 2-a if reverse else a]
                              and len(row) == 6 and 0 < float(row[3]) < 1e6
                              and float(row[4]) > 0 and float(row[5]) >= 0, "measurement")
            check(list(lines) == ["PASS"], "end")
        inputs()
        check(identity() == record and header.read_text() == source, "end identity")


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
