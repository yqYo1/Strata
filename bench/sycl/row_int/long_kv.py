"""Cross KV formats on the pinned G25 code or prose request."""
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture import BUILD, PANEL, REV, check, git, inputs


def main():
    case = os.environ.pop("KV_WORKLOAD", "code")
    check(case in ("code", "prose"), "workload")
    inputs()
    os.environ["STRATA_ROW_OBSERVER"] = str(BUILD)
    from observe import assets
    del os.environ["STRATA_ROW_OBSERVER"]
    bench = Path("bench/sycl/q4_dflash2")
    sys.path.insert(0, str(PANEL / bench))
    from service import check_routes, describe
    import compare

    def stamps():
        return [(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                for s in (p.stat() for p in assets(check_only=True))]

    frozen = stamps()
    assets()
    source = git(PANEL, "show", REV + ":" + str(bench / "compare.py")).decode()
    # Three linked literals specify the launch, live argument and dispatch receipt.
    check(source.count("nvfp4") == 3, "KV bindings")
    root = Path(tempfile.mkdtemp(prefix="strata-native-kv-"))
    print(root, flush=True)
    samples = []
    for i, kv in enumerate(("nvfp4", "int8", "int8", "nvfp4")):
        label = str(i) + "-" + kv
        inputs()
        check(frozen == stamps(), "model changed")
        scope = dict(vars(compare))
        exec(compile(source.replace("nvfp4", kv), compare.__file__, "exec"), scope)
        folder = root / label
        folder.mkdir()
        row, = scope["process"](folder, REV, label, "Q", case, service_mask=4)
        server = (folder / label / "server.log").read_text(errors="replace")
        plan = check_routes(server, [row], case)
        describe([row])
        check(frozen == stamps(), "assets")
        if case == "code":
            check(row["output_sha256"] == compare.CODE, "answer")
        else:
            print("prose chars", row["reasoning_chars"], row["output_chars"], flush=True)
        if samples:
            check((row["request_sha256"], plan) == (samples[0]["request_sha256"], first), "pair")
        else:
            first = plan
        samples.append(row)
    inputs()
    for field in ("prompt_ms", "ttft_s", "decode_tps", "total_s"):
        print(field, [r[field] for r in samples])
    print("closed series")


if __name__ == "__main__":
    main()
