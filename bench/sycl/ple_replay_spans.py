"""Reconstruct a bounded file-read sample from the measured PLE prompt."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "bench"), str(ROOT)]
sys.dont_write_bytecode = True

import dflash2_prefill_ple_corpus as corpora
from gguf_reader import GGUFFile
import strata_bench as bench
import strata_tokenizer
from serve.frontend import ChatTemplate, openai_to_messages
from serve.server import MockEngine, Service


RESULT = "bench/results/2026-10-15-pr6-recovery-audit/fused-moe-service-current.json"
KEY = "dflash2_prefill_ple_slot_wait_v1"
TOKENIZER_NAMES = {"vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja"}
WORKLOAD = "native_gdn_20261018"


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


def sampled_spans(helper, ids, offset, size):
    result = subprocess.run([str(helper), str(offset), str(size), str(len(ids) - 1), "8192"],
                            input=" ".join(map(str, ids[:-1])), text=True, stdout=subprocess.PIPE,
                            check=True, timeout=30)
    chunks, spans = [], []
    for line in result.stdout.splitlines():
        tag, *values = line.split()
        values = [int(value) for value in values]
        if tag == "chunk" and len(values) == 3:
            chunks.append(values)
        elif tag == "span" and len(values) == 4:
            spans.append(values)
        else:
            raise ValueError("invalid planner output")
    allowed_chunks = (len(ids) - 2) // 8192 + 1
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement_commit", help="full commit holding the observed PLE timing record")
    parser.add_argument("measurement_record", type=Path, help="original measurement receipt holding asset identities")
    parser.add_argument("helper", type=Path, help="built ple_replay_spans executable")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.measurement_commit):
        parser.error("a full immutable measurement commit is required")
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
    if identity(path) != artifact["identity"]:
        raise ValueError("measured PLE file identity changed")
    gguf = GGUFFile(path)
    tensor, = gguf.find("per_layer_token_embd.weight")
    if tensor.shape != [160, 320001536] or tensor.type_name != "IQ4_NL":
        raise ValueError("the replay helper requires the measured IQ4_NL PLE table")
    helper = args.helper.resolve(strict=True)
    helper_sha = digest(helper.read_bytes())
    ids = request_tokens(assets, corpus, read, sample["request_sha256"])
    chunks, spans = sampled_spans(helper, ids, gguf.data_start + tensor.offset, path.stat().st_size)
    if identity(path) != artifact["identity"] or digest(helper.read_bytes()) != helper_sha:
        raise ValueError("file identity changed during planning")

    route = first["routes"][0]
    print(json.dumps(dict(
        measurement_commit=args.measurement_commit, helper_sha256=helper_sha,
        input_tokens=read, batched_tokens=read - 1, body_sha256=sample["request_sha256"],
        token_ids_sha256=digest(json.dumps(ids, separators=(",", ":")).encode()),
        file=artifact, recorded_requests=route["read_jobs"], recorded_bytes=route["requested_read_bytes"],
        scope="Production record planner with the measured tokens and an empty PLE row cache.",
        chunk_fields=["chunk", "read_jobs", "requested_bytes"], chunks=chunks,
        span_fields=["chunk", "offset", "length", "required_bytes"], spans=spans)))


if __name__ == "__main__":
    main()
