"""Screen bounded PLE record residency on four held-out 118785-token prompts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

import ple_replay_spans as replay


KEY = "dflash2_prefill_ple_resident_census_v1"
RANKED_KEY = "dflash2_prefill_ple_ranked2_replay_v1"
CENSUS_PROOF = "19c29b72354862694baa1ed8b251cbad201270f7"
RANKED_ORDER = ("staged", "ranked", "ranked", "staged")
MEASUREMENT = "f5cff31f24e794285afdf4ff5d5261169861dbdb"
MEASUREMENT_RECEIPT = "2b20e19b140579f9219c416a98623f45e405d15d11d58b138b672d555ab08eff"
SEED_REFERENCE = "94fe09708a2069222fe40a19e488fe3065f155c4"
TOKENS = 118785
CHUNKS = 15
EARLY_CHUNKS = 4
GIB = 1 << 30
CAPACITIES = (GIB // 2, GIB, 2 * GIB, 4 * GIB)
RECORD_BYTES = replay.RECORD_BYTES
REFERENCE_BODY = "8aca834dae0db1f6731a2c817c463c61f9fbff320b39b253b900e91e2b03d249"
CORPORA = {
    **replay.corpora.CORPORA,
    "operations-prose": (
        "c0ffaf9821d90951bab2fb7b1d6f70f75b2275d99aa5772222cde7fbd6879695",
        ("docs/AI_SETUP.md", "docs/ORCA.md", "docs/TROUBLESHOOTING.md",
         "docs/ARTIFACT_RETENTION.md", "docs/BENCHMARKS.md",
         "docs/SYCL_USM_ATOMICS.md", "docs/SYCL_RESEARCH.md",
         "docs/UPSTREAM_INTEGRATION.md", "docs/SYCL_NATIVE16_PREFILL.md"),
    ),
    "python-server": (
        "9322f428fd0ce5aa31e709eacc8e0b8c3eb0ec6795b0136510adc6ee7e9a133d",
        ("serve/server.py", "serve/frontend.py", "serve/test_frontend.py", "serve/test_server.py"),
    ),
}


def git_file(revision, path):
    return subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=replay.ROOT, timeout=10)


def replay_inputs(receipt, helper):
    measured = json.loads(git_file(MEASUREMENT, replay.RESULT))[replay.KEY]
    if measured["plan"]["read"] != TOKENS or not measured["processes"][1]["ownership_closed"]:
        raise ValueError("require the closed measured PLE request")
    receipt_bytes = receipt.read_bytes()
    if replay.digest(receipt_bytes) != MEASUREMENT_RECEIPT:
        raise ValueError("model receipt changed")
    assets = json.loads(receipt_bytes)["model_assets"]
    if replay.corpora.bank.signature(assets) != measured["model_assets_sha256"]:
        raise ValueError("asset identities differ from the measured request")
    shard, = (Path(p) for p in assets if p.endswith("IQ3_S-00002-of-00002.gguf"))
    identity = assets[str(shard)]["identity"]
    if replay.identity(shard) != identity:
        raise ValueError("PLE shard changed")
    gguf = replay.GGUFFile(shard)
    tensor, = gguf.find("per_layer_token_embd.weight")
    if tensor.shape != [160, 320001536] or tensor.type_name != "IQ4_NL":
        raise ValueError("unexpected model table geometry")
    offset = gguf.data_start + tensor.offset
    commands, hashes = {}, {}
    for name, (expected, paths) in CORPORA.items():
        corpus = b"\n\n".join(git_file(replay.corpora.CORPUS_REVISION, p) for p in paths)
        if replay.digest(corpus) != expected:
            raise ValueError(f"committed corpus differs for {name}")
        token_prefix = name != "technical-prose"
        try:
            ids, body = replay.exact_replay_request(assets, corpus, TOKENS, token_prefix=token_prefix)
        except ValueError as error:
            raise ValueError(f"cannot prepare {name}: {error}") from error
        if name == "technical-prose" and body != REFERENCE_BODY:
            raise ValueError("technical prose differs from the measured replay request")
        command, tokens = replay.planner_input(helper, ids, offset, identity["bytes"])
        commands[name] = (command, tokens)
        hashes[name] = dict(corpus_sha256=expected, body_sha256=body, token_prefix=token_prefix,
                            token_ids_sha256=replay.digest(json.dumps(ids, separators=(",", ":")).encode()))
    if len({m["token_ids_sha256"] for m in hashes.values()}) != len(CORPORA):
        raise ValueError("require four distinct prompts")
    return commands, hashes, shard, identity


def census(command, tokens, file_bytes, environment):
    payload = subprocess.check_output([*command, "--record-census"], input=tokens,
                                      text=True, timeout=30, env=environment)
    header, *lines = payload.splitlines()
    if int(header) != CHUNKS or not lines:
        raise ValueError("require the complete grouped request")
    records = {}
    previous_chunk = 0
    page_bytes = replay.os.sysconf("SC_PAGE_SIZE")
    for line in lines:
        record, first, last, length = map(int, line.split())
        if (not previous_chunk <= first <= last < CHUNKS or record in records
                or not 0 <= record * RECORD_BYTES < file_bytes or not 0 < length <= RECORD_BYTES
                or length % page_bytes):
            raise ValueError("record census failed extent or order check")
        records[record] = (first, last, length)
        previous_chunk = first
    return records


def coverage(records, seed):
    selected = [records[record] for record in seed if record in records]
    return dict(first=sum(first == 0 for first, _, _ in selected),
                first_four=sum(first < EARLY_CHUNKS for first, _, _ in selected),
                all=len(selected), shared_later=sum(last > first for first, last, _ in selected),
                requested_bytes=sum(length for _, _, length in selected))


def rank_training(censuses, held_out):
    scores = Counter()
    for name, records in censuses.items():
        if name != held_out:
            scores.update({record: EARLY_CHUNKS - first for record, (first, _, _) in records.items()
                           if first < EARLY_CHUNKS})
    return sorted(scores, key=lambda record: (-scores[record], record))


def seed_runs(seed):
    ordered = sorted(seed)
    return int(bool(ordered)) + sum(a + 1 != b for a, b in zip(ordered, ordered[1:]))


def compare(censuses, file_bytes, prefix_rates):
    totals, folds = {}, {}
    for name, records in censuses.items():
        totals[name] = coverage(records, records)
        ranked = [r for r in rank_training(censuses, name) if (r + 1) * RECORD_BYTES <= file_bytes]
        if len(ranked) < max(CAPACITIES) // RECORD_BYTES:
            raise ValueError("training records cannot fill the largest seed")
        folds[name] = []
        for capacity in CAPACITIES:
            count = capacity // RECORD_BYTES
            folds[name].append(dict(capacity_bytes=capacity, ranked_runs=seed_runs(ranked[:count]),
                                    prefix_preparation_reference_s=sorted(capacity / rate for rate in prefix_rates),
                                    prefix=coverage(records, range(count)),
                                    ranked=coverage(records, ranked[:count])))
    eligible = [size for i, size in enumerate(CAPACITIES)
                if all(rows[i]["ranked"]["first"] > rows[i]["prefix"]["first"]
                       and rows[i]["ranked"]["first_four"] * RECORD_BYTES >= GIB for rows in folds.values())]
    return dict(totals=totals, held_out=folds, next_capacity_bytes=min(eligible, default=None))


def ranked_fixture(censuses, hashes, file_bytes):
    anchor = json.loads(git_file(CENSUS_PROOF, replay.RESULT))[KEY]
    size = anchor["decision"]["selected_capacity_bytes"]
    if size != 2 * GIB or anchor["prepared"]["workloads"] != hashes or not anchor["ownership_closed"]:
        raise ValueError("require the original four held-out input identities and 2 GiB decision")
    held_out = "technical-prose"
    count = size // RECORD_BYTES
    ranked = [r for r in rank_training(censuses, held_out) if (r + 1) * RECORD_BYTES <= file_bytes]
    records = sorted(ranked[:count])
    if len(records) != count:
        raise ValueError("rank could not fill the committed seed extent")
    expected, = (row for row in anchor["held_out"][held_out] if row[0] == size)
    expected = dict(zip(anchor["held_out_fields"], expected, strict=True))
    payload = "".join(f"{record}\n" for record in records).encode("ascii")
    runs = seed_runs(records)
    coverage_by_arm = {"prefix": coverage(censuses[held_out], range(count)),
                       "ranked": coverage(censuses[held_out], records)}
    if runs != expected["ranked_seed_runs"] or any(
            expected[f"{arm}_{field}"] != value
            for arm, covered in coverage_by_arm.items() for field, value in covered.items()):
        raise ValueError("reconstructed seed coverage differs from the committed census")
    # Break a contiguous source run at each 1 MiB submission boundary.
    reads, run = 0, 0
    previous = -2
    for record in records:
        if record != previous + 1 or run == (1 << 20) // RECORD_BYTES:
            reads, run = reads + 1, 0
        run += 1
        previous = record
    return payload, dict(seed_sha256=replay.digest(payload), size_bytes=size, runs=runs,
                         coverage=coverage_by_arm, ranked_preparation_reads=reads)


def ranked_replay(command, tokens, assets, identity, recipe, fixture, seed_file):
    chunks, _ = replay.sampled_spans(command, tokens, CHUNKS, identity["bytes"])
    if len(chunks) != CHUNKS or sum(row[1] for row in chunks) != 215633:
        raise ValueError("timing input differs from the measured grouped request")
    prefix, ranked = fixture["coverage"]["prefix"], fixture["coverage"]["ranked"]
    expected = {"staged": (prefix["all"], prefix["requested_bytes"], 2048),
                "ranked": (ranked["all"], ranked["requested_bytes"], fixture["ranked_preparation_reads"])}
    return replay.compare_storage(command, tokens, chunks, identity, assets, recipe,
                                  [(16, method) for method in RANKED_ORDER],
                                  match_direct_cache=True, prefix_mib=2048,
                                  ranked_seed=(seed_file, fixture["seed_sha256"]),
                                  resident_expectations=expected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "census", "prepare-ranked", "replay-ranked"))
    p.add_argument("measurement_receipt", type=Path)
    p.add_argument("build_record", type=Path)
    p.add_argument("--prepared-commit")
    args = p.parse_args()
    helper = Path(json.loads(args.build_record.read_text())["compiler_argv"][-1]).resolve(strict=True)
    helper_sha = replay.digest(helper.read_bytes())
    recipe = replay.verify_build(args.build_record, helper, helper_sha)
    ranked = args.stage in ("prepare-ranked", "replay-ranked")
    comparison = "ranked-replay" if ranked else "resident-census"
    if recipe["measurement_commit"] != MEASUREMENT or recipe.get("storage_comparison") != comparison:
        p.error("require the matching frozen recipe")
    commands, hashes, shard, identity = replay_inputs(args.measurement_receipt, helper)
    prepared = dict(source_commit=recipe["source_commit"], helper_sha256=helper_sha,
                    recipe_sha256=replay.digest(args.build_record.read_bytes()), workloads=hashes)
    if args.stage == "prepare":
        print(json.dumps(prepared))
        return
    if args.stage != "prepare-ranked":
        if not re.fullmatch(r"[0-9a-f]{40}", args.prepared_commit or ""):
            p.error("this measurement requires its committed preparation")
        committed = json.loads(git_file(args.prepared_commit, replay.RESULT))[RANKED_KEY if ranked else KEY]
        if committed["prepared"] != prepared:
            raise ValueError("build or exact workload changed after preparation")
        for path, expected in committed["frontend_inputs"].items():
            if replay.digest(Path(path).read_bytes()) != expected:
                raise ValueError(f"frontend input changed: {path}")
    censuses = {name: census(command, tokens, identity["bytes"], recipe["environment"])
                for name, (command, tokens) in commands.items()}
    old = censuses["technical-prose"]
    if (len(old), coverage(old, old)["first"], sum(v[2] for v in old.values())) != (215633, 66614, 16846680064):
        raise ValueError("original request does not reproduce the known plan")
    if ranked:
        payload, fixture = ranked_fixture(censuses, hashes, identity["bytes"])
        seed_file = args.build_record.parent / "ranked-records.txt"
        if args.stage == "prepare-ranked":
            with seed_file.open("xb") as stream:
                stream.write(payload)
            seed_file.chmod(0o400)
            print(json.dumps(dict(prepared=prepared, fixture=fixture)))
            return
        if committed["fixture"] != fixture or seed_file.read_bytes() != payload:
            raise ValueError("the exact ranked record list differs from the frozen inputs")
        assets = json.loads(args.measurement_receipt.read_bytes())["model_assets"]
        command, tokens = commands["technical-prose"]
        result = ranked_replay(command, tokens, assets, identity, recipe, fixture, seed_file)
        print(json.dumps(dict(prepared=prepared, fixture=fixture, replay=result)))
        return
    reference = json.loads(git_file(SEED_REFERENCE, replay.RESULT))["dflash2_prefill_ple_prefix20_replay_v1"]
    rates = sorted(20 * GIB / (r["preparation_ns"] / 1e9) for r in reference["samples"] if r["method"] == "staged")
    if len(rates) != 2 or replay.identity(shard) != identity or replay.digest(helper.read_bytes()) != helper_sha:
        raise ValueError("calibration assets changed during the census")
    print(json.dumps(dict(**prepared, comparison=compare(censuses, identity["bytes"], rates))))


if __name__ == "__main__":
    main()
