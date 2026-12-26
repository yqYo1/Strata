"""Read completed idle survey receipts without accessing Harbor agent transcripts."""
import argparse
import csv
import json
from pathlib import Path
import sys


def ratio(n, d, factor):
    return round(n * factor / d, 2) if d else ""


FIELDS = ("task reward status seconds calls input read reused hit_pct pp output tg accepted offered "
          "accept_pct prompt_ms decode_ms route_policy revision").split()
PARTIAL = {"partial_cpu_sampler", "partial_engine_watchdog", "partial_agent_timeout"}


def record(task, receipt):
    source = [receipt.get("route_policy") or "unrecorded", receipt["revision"]]
    status = receipt.get("status")
    if receipt.get("performance_complete") is False:
        status = status or "partial_performance"
    if status in PARTIAL or receipt.get("performance_complete") is False:
        return [task, receipt["reward"]["reward"], status, round(receipt["seconds"], 3),
                *([""] * 13), *source]
    t = receipt["totals"]
    prompt = t["prompt_tokens"]
    reused = t["reused"]
    read = receipt["read"]
    if prompt != read + reused or len(receipt["turns"]) != t["requests"]:
        raise ValueError(task)
    return [task, receipt["reward"]["reward"], receipt["exception"] or "complete",
            round(receipt["seconds"], 3), t["requests"], prompt, read, reused,
            ratio(reused, prompt, 100), ratio(read, t["prompt_ms"], 1000), t["output_tokens"],
            ratio(t["output_tokens"], t["decode_ms"], 1000), t["drafts_accepted"], t["drafts_offered"],
            ratio(t["drafts_accepted"], t["drafts_offered"], 100),
            t["prompt_ms"], t["decode_ms"], *source]


def read_task(directory, task, eligible, finished):
    paths = [directory / (task + suffix) for suffix in (".json", ".partial.json")]
    found = [p for p in paths if p.is_file()]
    if len(found) > 1 or (found and not eligible):
        raise ValueError(task)
    if not found:
        status = ("unscored" if finished else "pending") if eligible else "excluded"
        return [task, "", status] + [""] * (len(FIELDS) - 3)
    result = json.loads(found[0].read_text())
    if result["task"] != task or (found[0] == paths[1] and result.get("performance_complete") is not False):
        raise ValueError(found[0])
    return record(task, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    tasks = json.loads(Path(__file__).with_name("terminal_tasks.json").read_text())
    active = args.directory / "active.json"
    finished = active.exists() and json.loads(active.read_text()).get("complete") is True
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    done = []
    measured = 0
    for task, digest in tasks.items():
        values = read_task(args.directory, task, bool(digest), finished)
        writer.writerow(values)
        if values[1] != "":
            done.append(values[1])
            measured += values[4] != ""
    count = sum(map(bool, tasks.values()))
    print(f"{len(done)}/{count} scored, reward sum {sum(done)}, {measured} measured, "
          f"{len(tasks)-count} excluded", file=sys.stderr)


if __name__ == "__main__":
    main()
