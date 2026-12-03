"""Reconstruct a bounded file-read sample from the measured PLE prompt."""

import argparse
from collections import Counter
import ctypes
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "bench"), str(ROOT)]
sys.dont_write_bytecode = True

import dflash2_prefill_ple_corpus as corpora
from dflash2_prefill_ple_early_wait import storage_counters, storage_geometry
from gguf_reader import GGUFFile
import strata_bench as bench
import strata_tokenizer
from serve.frontend import ChatTemplate, openai_to_messages
from serve.server import MockEngine, Service


RESULT = "bench/results/2026-10-15-pr6-recovery-audit/fused-moe-service-current.json"
KEY = "dflash2_prefill_ple_slot_wait_v1"
TOKENIZER_NAMES = {"vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja"}
WORKLOAD = "native_gdn_20261018"
STORAGE_WORKERS = (16, 32, 32, 16)
STORAGE_TIMEOUT = 150
MAPPING_ORDER = ("direct", "mapped", "mapped", "direct")
ALIGNMENT_ORDER = ("direct", "whole-record", "whole-record", "direct")
STAGING_ORDER = ("direct", "staged", "staged", "direct")
READ_SERVICE_ORDER = ("direct", "read-service", "read-service", "direct")
READ_SERVICE_TIME_BAND = (0.95, 1.05)
READ_SERVICE_FLAGS = {"-DSTRATA_PLE_REPLAY_READ_CLOCKS", "-Wl,--wrap=pread"}
READ_SERVICE_RESULT = "9b8ebeecdd8dabc040838e742dfe566a8c4a6eac"
READ_SERVICE_KEY = "dflash2_prefill_ple_read_service_replay_v1"
READ_SERVICE_ROOT = corpora.bank.B / "dflash2-prefill-ple-replay-read-service-v1"
DIRECT_CONTROL_COUNT = 4
RECORD_BYTES = 128 * 1024
RECORD_SIZES = (4096, 16384, 32768, 65536, RECORD_BYTES)
REFERENCE_DIRECT_BYTES = 28_263_448_576
MADV_PAGEOUT = getattr(mmap, "MADV_PAGEOUT", 21)  # Linux UAPI


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(path):
    stat = path.stat()
    return dict(realpath=str(path.resolve()), dev=stat.st_dev, ino=stat.st_ino,
                bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)


def request_tokens(assets, corpus, read, body_sha):
    files = {Path(path): record["sha256"] for path, record in assets.items() if "/tokenizer/" in path}
    if {path.name for path in files} != TOKENIZER_NAMES or len(files) != len(TOKENIZER_NAMES):
        raise ValueError("require the measured tokenizer file set")
    folder, = {path.parent for path in files}
    if any(digest(path.read_bytes()) != sha for path, sha in files.items()):
        raise ValueError("measured tokenizer input changed")

    vocab = json.loads((folder / "vocab.json").read_text())
    tokens = [None] * len(vocab)
    for text, index in vocab.items():
        tokens[index] = text
    tokenizer = strata_tokenizer.Tokenizer(
        tokens, (folder / "merges.txt").read_text().split("\n"),
        json.loads((folder / "token_type.json").read_text()))
    service = Service(MockEngine(tokenizer, "replay", max_context=262144),
                      tokenizer, ChatTemplate(folder / "chat_template.jinja"))
    suite = bench.Suite("", "", 262144, 2, True, prefill_only=True,
                        prefill_exact_tokens=read, prefill_corpus=corpus.decode(),
                        prefill_repeat_body=True, workload_id=WORKLOAD)

    def encode(messages):
        body = bench.chat_body(messages, 24, True)
        normalized, tools, kwargs = openai_to_messages(service.with_shared(body, "openai"))
        return service.encode_prompt(normalized, tools, kwargs, store=False)

    messages, _ = bench.prefill_scaling.exact_prompt(suite, 0, lambda messages, _: len(encode(messages)))
    if digest(json.dumps(bench.chat_body(messages, 24, True)).encode()) != body_sha:
        raise ValueError("reconstructed body does not match the measured request")
    ids = encode(messages)
    if len(ids) != read or any(digest(path.read_bytes()) != sha for path, sha in files.items()):
        raise ValueError("exact token count or tokenizer changed during reconstruction")
    return ids


def planner_input(helper, ids, offset, size):
    return [str(helper), str(offset), str(size), str(len(ids) - 1), "8192"], " ".join(map(str, ids[:-1]))


def sampled_spans(command, tokens, allowed_chunks, size):
    result = subprocess.check_output(command, input=tokens, text=True, timeout=30)
    chunks, spans = [], []
    for line in result.splitlines():
        tag, *values = line.split()
        values = [int(value) for value in values]
        if tag == "chunk" and len(values) == 3:
            chunks.append(values)
        elif tag == "span" and len(values) == 4:
            spans.append(values)
        else:
            raise ValueError("invalid planner output")
    chunk_ids = [chunk for chunk, _, _ in chunks]
    expected = {chunk: min(16, count) for chunk, count, _ in chunks}
    if (not spans or chunk_ids != sorted(set(chunk_ids))
            or any(not 0 <= chunk < allowed_chunks or count <= 0 or size_bytes <= 0
                   for chunk, count, size_bytes in chunks)
            or Counter(span[0] for span in spans) != expected):
        raise ValueError("planner sample exceeded its bound")
    for chunk, start, length, required in spans:
        if (not 0 <= chunk < allowed_chunks or start < 0 or start % 4096 or length % 4096
                or not 0 < required <= length <= 131072 or start + required > size):
            raise ValueError("invalid sampled file span")
    return chunks, spans


def record_geometry(command, tokens, chunks, environment):
    output = subprocess.check_output([*command, "--record-size-census"], input=tokens, text=True,
                                     timeout=30, env=environment)
    rows = []
    for line in output.splitlines():
        marker, record_size, chunk, reads, requested, covered = line.split()
        record_size, chunk, reads, requested, covered = map(int, (record_size, chunk, reads, requested, covered))
        if (marker != "geometry" or not 0 <= 4096 * reads <= requested <= covered
                or covered != reads * record_size or requested % 4096):
            raise ValueError("invalid planned record coverage")
        rows.append((record_size, chunk, reads, requested, covered))
    expected = [(size, chunk) for size in RECORD_SIZES for chunk, _, _ in chunks]
    if ([(row[0], row[1]) for row in rows] != expected
            or [list(row[1:4]) for row in rows if row[0] == RECORD_BYTES] != chunks):
        raise ValueError("record-size census did not reproduce the production plan")
    geometry = {}
    metrics = ("reads", "requested_bytes", "covered_bytes")
    for size in RECORD_SIZES:
        fields = [row[2:] for row in rows if row[0] == size]
        geometry[str(size)] = dict(
            first_chunk=dict(zip(metrics, fields[0], strict=True)),
            full_request=dict(zip(metrics, map(sum, zip(*fields)), strict=True)),
        )
    return geometry


def controller_sources(revision, also=()):
    modules = {Path(module.__file__).resolve() for module in sys.modules.copy().values()
               if getattr(module, "__file__", None)}
    names = sorted(p.relative_to(ROOT).as_posix() for p in modules | set(also) if p.is_relative_to(ROOT))
    recovered = corpora.bank.stage.hashed(dict(corpora.bank.stage.source.blobs(ROOT, revision, names)))
    if any(digest((ROOT / name).read_bytes()) != expected for name, expected in recovered.items()):
        raise ValueError(f"replay controller differs from its committed source at {revision}")
    return recovered


def verify_build(path, helper, helper_sha, *, historical=False):
    raw = path.read_bytes()
    recipe = json.loads(raw)
    revision = recipe["source_commit"]
    python = Path(sys.executable).resolve()
    compiler = Path(recipe["compiler_argv"][0])
    if (not re.fullmatch(r"[0-9a-f]{40}", revision) or recipe["helper_sha256"] != helper_sha
            or recipe["python"] != str(python) or recipe["python_sha256"] != digest(python.read_bytes())
            or Path(recipe["compiler_argv"][-1]).resolve() != helper):
        raise ValueError("the replay executable differs from its build record")
    if (not compiler.is_absolute() or not compiler.is_file()
            or digest(compiler.read_bytes()) != recipe["compiler_sha256"]):
        raise ValueError("the replay compiler differs from its build record")

    inputs = {Path(name).resolve(): sha for name, sha in recipe["compiler_and_controller_inputs"].items()}
    if historical:
        archive = {p.relative_to(ROOT).as_posix(): sha for p, sha in inputs.items() if p.is_relative_to(ROOT)}
        recovered = corpora.bank.stage.hashed(dict(corpora.bank.stage.source.blobs(ROOT, revision, archive)))
        if recovered != archive or set(Path(p).resolve() for p in recipe["observed_link_inputs"]) - inputs.keys():
            raise ValueError("the historical build's source or link inputs cannot be recovered")
        inputs = {p: sha for p, sha in inputs.items() if not p.is_relative_to(ROOT)}
    else:
        controller_sources(revision, also=inputs)
    if any(digest(current.read_bytes()) != expected for current, expected in inputs.items()):
        raise ValueError("a retained replay compiler or link input changed")
    return recipe, digest(raw)


def verify_read_service_frontend(path, previous):
    raw = path.read_bytes()
    if digest(raw) != previous["launch_sha256"]:
        raise ValueError("the verified frontend reference changed")
    frontend = json.loads(raw)["frontend"]
    if (sys.executable != frontend["executable"] or dict(os.environ) != frontend["environment"]
            or any(digest(Path(path).read_bytes()) != sha for path, sha in frontend["inputs"].items())):
        raise ValueError("the replay frontend differs from the verified launch")


def verify_direct_reference(args, helper, helper_sha, recipe, build_record_sha, previous):
    if (previous["decision"]["eligible"] or previous["active"] or not previous["complete"]
            or not previous["ownership_closed"]
            or previous["recipe_sha256"] != build_record_sha
            or previous["binary_sha256"] != helper_sha or previous["binary_bytes"] != helper.stat().st_size
            or previous["measurement_commit"] != args.measurement_commit
            or previous["measurement_receipt_sha256"] != recipe["measurement_receipt_sha256"]
            or recipe["measurement_receipt_sha256"] != digest(args.measurement_record.read_bytes())
            or recipe["environment"] != previous["controller_environment"]):
        raise ValueError("the direct controls must match the completed read-service comparison")


def counter_delta(before):
    delta = {key: value - before[key] for key, value in storage_counters().items()}
    if min(delta.values()) < 0:
        raise ValueError("storage counters moved backwards")
    return delta


def available_ram():
    line, = [line for line in Path("/proc/meminfo").read_text().splitlines()
             if line.startswith("MemAvailable:")]
    _, kib, unit = line.split()
    if unit != "kB":
        raise ValueError("unexpected RAM counter units")
    return int(kib) * 1024


def mapped_page_flags(mapping, size, page_bytes):
    flags = (ctypes.c_ubyte * ((size + page_bytes - 1) // page_bytes))()
    mincore = ctypes.CDLL(None, use_errno=True).mincore
    mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte))
    mincore.restype = ctypes.c_int
    first_byte = ctypes.c_char.from_buffer(mapping)
    try:
        if mincore(ctypes.addressof(first_byte), size, flags) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
    finally:
        del first_byte
    return flags


def prepare_direct_file(file, size):
    page_bytes = os.sysconf("SC_PAGE_SIZE")
    with file.open("rb") as stream:
        with mmap.mmap(stream.fileno(), size, access=mmap.ACCESS_COPY) as mapping:
            flags = mapped_page_flags(mapping, size, page_bytes)
            before = sum(flag & 1 for flag in flags)
            if before:
                mapping.madvise(mmap.MADV_RANDOM)
                for page, flag in enumerate(flags):
                    if flag & 1:
                        _ = mapping[page * page_bytes]
                mapping.madvise(MADV_PAGEOUT)
        with mmap.mmap(stream.fileno(), size, access=mmap.ACCESS_COPY) as mapping:
            after = sum(flag & 1 for flag in mapped_page_flags(mapping, size, page_bytes))
    cache = dict(resident_before=before, resident_after=after)
    print(json.dumps(dict(cache=cache)), file=sys.stderr, flush=True)
    if after:
        raise ValueError("the replay shard still has mapped file pages")
    return cache


def read_service_metrics(fields, jobs, workers, first_ns, total_ns):
    label, count, first_sum, first_active, total_sum, total_active = fields
    count, first_sum, first_active, total_sum, total_active = map(
        int, (count, first_sum, first_active, total_sum, total_active))
    if (label != "read-service" or count != jobs
            or not 0 < first_active <= min(first_ns, first_sum, total_active)
            or not first_sum <= min(first_active * workers, total_sum)
            or not 0 < total_active <= min(total_ns, total_sum)
            or not total_sum <= total_active * workers):
        raise ValueError("invalid pread interval coverage")
    return dict(reads=count, first_sum_ns=first_sum, first_active_ns=first_active,
                first_outside_ns=first_ns - first_active, total_sum_ns=total_sum,
                total_active_ns=total_active, total_outside_ns=total_ns - total_active)


def direct_variability(storage):
    samples = storage["samples"]
    first = [sample["ready_ns"][0] for sample in samples]
    total = [sample["elapsed_ns"] for sample in samples]
    spreads = dict(first=max(first) / min(first), total=max(total) / min(total))
    counters_match = all(sample["counters"]["zfs_direct_records"] == storage["issued"]
                         and sample["counters"]["zfs_direct_bytes"] == REFERENCE_DIRECT_BYTES for sample in samples)
    return dict(max_over_min=spreads, identical_direct_counters=counters_match,
                spread_within_observer_band=counters_match and max(spreads.values()) <= READ_SERVICE_TIME_BAND[1])


def compare_storage(command, tokens, chunks, expected_file, assets, recipe, arms, *,
                    match_direct_cache, prefix_mib):
    geometry = storage_geometry({"model_assets": assets})
    file = Path(expected_file["realpath"])
    requests = sum(row[1] for row in chunks)
    requested = sum(row[2] for row in chunks)
    order = [row[0] for row in chunks]
    read_service_comparison = tuple(method for _, method in arms) == READ_SERVICE_ORDER
    samples = []
    for workers, method in arms:
        if identity(file) != expected_file or digest(Path(command[0]).read_bytes()) != recipe["helper_sha256"]:
            raise ValueError("a replay input changed before execution")
        cache = prepare_direct_file(file, expected_file["bytes"]) if match_direct_cache else None
        if identity(file) != expected_file:
            raise ValueError("the replay shard changed during cache preparation")
        prefix_bytes = prefix_mib << 20 if method == "staged" else 0
        mapped_bytes = prefix_bytes or expected_file["bytes"]
        available_before = available_ram()
        if method in ("mapped", "staged") and available_before < mapped_bytes + (8 << 30):
            raise ValueError("the mapped file exceeds the available RAM budget")
        before_idle = storage_counters()
        idle_start = time.monotonic_ns()
        time.sleep(1)
        idle = dict(ns=time.monotonic_ns() - idle_start, counters=counter_delta(before_idle))
        before = storage_counters()
        start = time.monotonic_ns()
        extra = [method] if method != "direct" else []
        if prefix_bytes:
            extra.append(str(prefix_mib))
        out = subprocess.check_output([*command, str(file), *extra], input=tokens, text=True, timeout=STORAGE_TIMEOUT,
                                      env=dict(recipe["environment"], STRATA_IO_THREADS=str(workers)))
        window_ns = time.monotonic_ns() - start
        counters = counter_delta(before)
        lines = [line.split() for line in out.splitlines()]
        read_service_fields = lines.pop(0) if method == "read-service" else None
        measure, *ready = lines
        residency = None
        if method in ("mapped", "staged"):
            marker, pages, first, last, setup, rss = ready.pop()
            total, before_pages, after_pages, setup_ns, peak_rss_kib = map(int, (pages, first, last, setup, rss))
            if (marker != "residency" or total != (mapped_bytes + 4095) // 4096
                    or not 0 <= before_pages <= total or not 0 <= after_pages <= total
                    or not 0 < setup_ns <= window_ns or peak_rss_kib <= 0
                    or (method == "staged" and not before_pages == after_pages == total)):
                raise ValueError("invalid mapped residency observation")
            residency = dict(page_bytes=4096, total_pages=total, before_pages=before_pages,
                             after_pages=after_pages, open_ns=setup_ns, peak_rss_kib=peak_rss_kib)
        label, *values = measure
        issued, requested_bytes, returned, elapsed, user, system, caller_user, caller_sys, packed = map(int, values)
        expected_bytes = requests * RECORD_BYTES if method == "whole-record" else requested
        prefix = None
        if prefix_bytes:
            marker, size, hits, spans, scatter = ready.pop()
            size, hits, spans, scatter = map(int, (size, hits, spans, scatter))
            if (marker != "prefix" or size != prefix_bytes or not 0 < hits < issued
                    or not 0 < scatter <= spans < requested_bytes
                    or not 0 < returned - scatter <= requested_bytes - spans
                    or counters["zfs_direct_bytes"] < size):
                raise ValueError("inconsistent prefix and direct-suffix accounting")
            prefix = dict(bytes=size, resident_reads=hits, resident_span_bytes=spans,
                          resident_row_bytes=scatter, direct_reads=issued - hits,
                          direct_requested_bytes=requested_bytes - spans, direct_returned_bytes=returned - scatter)
        if method == "whole-record" and returned not in (
                expected_bytes, expected_bytes - (-expected_file["bytes"]) % RECORD_BYTES):
            raise ValueError("whole-record reads may shorten only at physical EOF")
        times = [int(row[2]) for row in ready]
        if (label != "measure" or any(row[0] != "ready" or len(row) != 3 for row in ready)
                or [int(row[1]) for row in ready] != order or sorted(times) != times
                or not 0 < times[0] <= times[-1] <= elapsed <= window_ns
                or issued != requests or requested_bytes != expected_bytes or not 0 < returned <= requested_bytes
                or packed != 0x691DBAB03405EEE0
                or caller_user > user + 1000 or caller_sys > system + 1000
                or identity(file) != expected_file):
            raise ValueError("inconsistent replay coverage, clocks or identity")
        sample = dict(workers=workers, method=method, elapsed_ns=elapsed, ready_ns=times,
                      user_us=user, system_us=system,
                      caller_user_us=caller_user, caller_sys_us=caller_sys, packed_fnv64=f"{packed:016x}",
                      requested_bytes=requested_bytes, returned_bytes=returned, counter_window_ns=window_ns,
                      counters=counters, preceding_idle=idle,
                      mem_available_before=available_before, mem_available_after=available_ram(), residency=residency,
                      file_cache=cache, prefix=prefix)
        if read_service_fields is not None:
            sample["read_service"] = read_service_metrics(read_service_fields, issued, workers, times[0], elapsed)
        if samples and (sample["packed_fnv64"] != samples[0]["packed_fnv64"] or any(
                (prior["method"] == method or read_service_comparison) and prior["returned_bytes"] != returned
                for prior in samples)):
            raise ValueError("matched storage arms returned different data")
        samples.append(sample)
        print(json.dumps(dict(method=method, workers=workers, elapsed_ns=elapsed, first_chunk_ns=times[0],
                              requested_bytes=requested_bytes, returned_bytes=returned,
                              direct_bytes=counters["zfs_direct_bytes"], residency=residency, prefix=prefix)),
              file=sys.stderr, flush=True)
        if (match_direct_cache and not prefix_bytes
                and counters["zfs_direct_bytes"] * 100 < REFERENCE_DIRECT_BYTES * 99):
            raise ValueError("ZFS Direct I/O counter is below the matched-read reference")
    result = dict(geometry=geometry, requested_bytes=requested, issued=requests, samples=samples)
    if read_service_comparison:
        ratios = [dict(first=observed["ready_ns"][0] / direct["ready_ns"][0],
                       total=observed["elapsed_ns"] / direct["elapsed_ns"])
                  for direct, observed in ((samples[0], samples[1]), (samples[3], samples[2]))]
        lower, upper = READ_SERVICE_TIME_BAND
        result["read_service_decision"] = dict(
            time_ratios=ratios, comparison_band=list(READ_SERVICE_TIME_BAND),
            eligible=all(lower <= ratio <= upper for pair in ratios for ratio in pair.values()),
            scope="Elapsed intervals inside pread, including kernel work and blocked workers. "
                  "Whole replay and first chunk use the union of concurrent intervals. "
                  "Time outside the union includes all work outside pread.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement_commit", help="full commit holding the observed PLE timing record")
    parser.add_argument("measurement_record", type=Path, help="original measurement receipt holding asset identities")
    parser.add_argument("helper", type=Path, help="built ple_replay_spans executable")
    arms = parser.add_mutually_exclusive_group()
    arms.add_argument("--compare-storage", type=Path, metavar="BUILD_RECORD",
                      help="compare 16 and 32 DirectFile workers in four processes")
    arms.add_argument("--compare-mapping", type=Path, metavar="BUILD_RECORD",
                      help="compare direct I/O with the read-only mapping in four processes")
    arms.add_argument("--compare-record-alignment", type=Path, metavar="BUILD_RECORD",
                      help="compare 4 KiB spans with whole-record direct reads")
    arms.add_argument("--compare-staging", type=Path, metavar="BUILD_RECORD",
                      help="compare direct spans with sequential preparation into anonymous memory")
    arms.add_argument("--compare-read-service", type=Path, metavar="BUILD_RECORD",
                      help="measure elapsed pread coverage against matching direct-read controls")
    arms.add_argument("--compare-direct-variability", type=Path, metavar="BUILD_RECORD",
                      help="repeat the 16-worker read-service control in four separate processes")
    arms.add_argument("--record-size-census", type=Path, metavar="BUILD_RECORD",
                      help="count record and span geometry without reading PLE payload")
    parser.add_argument("--prefix-mib", type=int, default=0,
                        help="prepare this many MiB from the start of the shard, using direct I/O for remaining reads")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.measurement_commit):
        parser.error("a full immutable measurement commit is required")
    if args.prefix_mib < 0 or (args.prefix_mib and not args.compare_staging):
        parser.error("a positive prefix size requires --compare-staging")
    if args.compare_direct_variability or args.record_size_census:
        with (corpora.bank.B / "owned-v0141-measurement.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            corpora.bank.builder.guards.no_model_owners([])
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=10).strip()
            replay(args, parser, controller_revision=revision)
    else:
        replay(args, parser)


def replay(args, parser, *, controller_revision=None):
    if controller_revision is not None:
        previous = corpora.bank.previous.historic(READ_SERVICE_RESULT, READ_SERVICE_KEY)
        original = args.compare_direct_variability or READ_SERVICE_ROOT / "recipe.json"
        verify_read_service_frontend(original.with_name("launch-venv.json"), previous)
    text = subprocess.check_output(["git", "show", f"{args.measurement_commit}:{RESULT}"], cwd=ROOT)
    row = json.loads(text)[KEY]
    read = row["plan"]["read"]
    first = row["processes"][1]
    sample = first["samples"][0]
    if (not first["passed"] or not first["complete"] or not first["ownership_closed"]
            or first["arm"] != "observed" or sample["actual_read_tokens"] != read
            or sample["actual_reused_tokens"] != 0):
        raise ValueError("require the closed observed request from the matching model run")

    assets = json.loads(args.measurement_record.read_text())["model_assets"]
    if corpora.bank.signature(assets) != row["model_assets_sha256"]:
        raise ValueError("asset identities do not match the committed measurement")
    corpus = corpora.corpus_payload("technical-prose")
    if digest(corpus) != row["plan"]["corpus_sha256"]:
        raise ValueError("measured corpus changed")
    path, = [Path(p) for p in assets if p.endswith("IQ3_S-00002-of-00002.gguf")]
    artifact = assets[str(path)]
    if (args.prefix_mib << 20) >= artifact["identity"]["bytes"]:
        parser.error("the prepared prefix must leave a direct-read suffix")
    if identity(path) != artifact["identity"]:
        raise ValueError("measured PLE file identity changed")
    gguf = GGUFFile(path)
    tensor, = gguf.find("per_layer_token_embd.weight")
    if tensor.shape != [160, 320001536] or tensor.type_name != "IQ4_NL":
        raise ValueError("the replay helper requires the measured IQ4_NL PLE table")
    helper = args.helper.resolve(strict=True)
    helper_sha = digest(helper.read_bytes())
    ids = request_tokens(assets, corpus, read, sample["request_sha256"])
    command, tokens = planner_input(helper, ids, gguf.data_start + tensor.offset, artifact["identity"]["bytes"])
    build_record = (args.compare_storage or args.compare_mapping or args.compare_record_alignment
                    or args.compare_staging or args.compare_read_service or args.compare_direct_variability
                    or args.record_size_census)
    if build_record:
        recipe, build_record_sha = verify_build(build_record, helper, helper_sha, historical=controller_revision is not None)
        if (args.measurement_commit != recipe["measurement_commit"]
                or args.prefix_mib != recipe.get("staging_prefix_mib", 0)):
            raise ValueError("the measurement or prefix size differs from the frozen recipe")
        if args.compare_read_service and not READ_SERVICE_FLAGS.issubset(recipe["compiler_argv"]):
            raise ValueError("the replay build record lacks the pread clocks")
        if args.compare_direct_variability:
            verify_direct_reference(args, helper, helper_sha, recipe, build_record_sha, previous)
        if (args.record_size_census
                and recipe["measurement_receipt_sha256"] != digest(args.measurement_record.read_bytes())):
            raise ValueError("the census must use the pinned measurement receipt")
        if controller_revision is not None:
            controller_inputs = controller_sources(controller_revision)
    chunks, spans = sampled_spans(command, tokens, (len(ids) - 2) // 8192 + 1, artifact["identity"]["bytes"])
    if identity(path) != artifact["identity"] or digest(helper.read_bytes()) != helper_sha:
        raise ValueError("file identity changed during planning")

    route = first["routes"][0]
    result = dict(
        measurement_commit=args.measurement_commit, helper_sha256=helper_sha,
        input_tokens=read, batched_tokens=read - 1, body_sha256=sample["request_sha256"],
        token_ids_sha256=digest(json.dumps(ids, separators=(",", ":")).encode()),
        file=artifact, recorded_requests=route["read_jobs"], recorded_bytes=route["requested_read_bytes"],
        scope="Production record planner with the measured tokens and an empty PLE row cache.",
        chunk_fields=["chunk", "read_jobs", "requested_bytes"], chunks=chunks,
        span_fields=["chunk", "offset", "length", "required_bytes"], spans=spans)
    if build_record:
        if (result["token_ids_sha256"] != "a57f02bcbadbb47e996de7f24d481d628ea76876d1c30175592c49da0ab6b566"
                or len(chunks) != 15 or sum(row[1] for row in chunks) != 215633
                or sum(row[2] for row in chunks) != 16846680064):
            raise ValueError("the storage comparison requires the previously validated 118785-token plan")
        if args.record_size_census:
            if result["token_ids_sha256"] != recipe["input_plan_sha256"]:
                raise ValueError("the census token plan differs from its build record")
            geometry = record_geometry(command, tokens, chunks, recipe["environment"])
            if (identity(path) != artifact["identity"] or digest(helper.read_bytes()) != helper_sha
                    or digest(build_record.read_bytes()) != build_record_sha
                    or controller_sources(controller_revision) != controller_inputs):
                raise ValueError("a census input changed during planning")
            print(json.dumps(dict(
                measurement_commit=args.measurement_commit, token_ids_sha256=result["token_ids_sha256"],
                native_source_commit=recipe["source_commit"], build_record_sha256=build_record_sha,
                helper_sha256=helper_sha, controller_source_commit=controller_revision,
                controller_inputs_sha256=corpora.bank.signature(controller_inputs), geometry=geometry,
                scope="Empty row cache. Covered bytes count full records; media traffic and wall time are unmeasured.")))
            return
        if args.compare_direct_variability:
            replay_arms = [(16, "direct")] * DIRECT_CONTROL_COUNT
            if result["token_ids_sha256"] != recipe["input_plan_sha256"]:
                raise ValueError("the direct control token plan differs from its build record")
            result.pop("spans")
        elif args.compare_storage:
            replay_arms = [(workers, "direct") for workers in STORAGE_WORKERS]
        else:
            order = MAPPING_ORDER
            if args.compare_record_alignment:
                order = ALIGNMENT_ORDER
            elif args.compare_staging:
                order = STAGING_ORDER
            elif args.compare_read_service:
                order = READ_SERVICE_ORDER
            replay_arms = [(16, method) for method in order]
        result["storage"] = compare_storage(command, tokens, chunks, artifact["identity"], assets, recipe, replay_arms,
                                            match_direct_cache=bool(args.compare_record_alignment or args.compare_staging
                                                                    or args.compare_read_service
                                                                    or args.compare_direct_variability),
                                            prefix_mib=args.prefix_mib)
        if args.compare_direct_variability:
            if (digest(build_record.read_bytes()) != build_record_sha
                    or controller_sources(controller_revision) != controller_inputs):
                raise ValueError("the direct control build or controller changed during replay")
            result["direct_variability"] = dict(direct_variability(result["storage"]),
                build_record_sha256=build_record_sha, native_source_commit=recipe["source_commit"],
                controller_source_commit=controller_revision, controller_inputs_sha256=corpora.bank.signature(controller_inputs),
                read_service_evidence_commit=READ_SERVICE_RESULT)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
