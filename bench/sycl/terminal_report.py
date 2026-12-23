"""Read completed idle survey receipts without accessing Harbor agent transcripts."""
import argparse
import csv
import json
from pathlib import Path
import sys


def ratio(n, d, factor):
    return round(n * factor / d, 2) if d else ""


def record(task, receipt):
    if receipt.get("status")=="partial_cpu_sampler":
        # A verified score survives incomplete request sampling.
        return [task,receipt["reward"]["reward"],receipt["status"],
                round(receipt["seconds"],3)]+[""]*11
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
            ratio(t["drafts_accepted"], t["drafts_offered"], 100)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    tasks = json.loads(Path(__file__).with_name("terminal_tasks.json").read_text())
    writer = csv.writer(sys.stdout)
    writer.writerow("task reward status seconds calls input read reused hit_pct pp output tg accepted offered accept_pct".split())
    done = []
    for task, digest in tasks.items():
        path = args.directory / (task + ".json")
        if digest and path.is_file():
            result = json.loads(path.read_text())
            if result["task"] != task:
                raise ValueError(path)
            values = record(task, result)
            writer.writerow(values)
            done.append(values[1])
    count = sum(map(bool, tasks.values()))
    print(f"{len(done)}/{count} scored, reward sum {sum(done)}, {len(tasks)-count} excluded", file=sys.stderr)


if __name__ == "__main__":
    main()
