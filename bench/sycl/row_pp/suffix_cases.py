"""Frozen independent short prefill spans with four causal next-token labels."""

import hashlib
import json

SOURCE = "93d38602f3b44679ae298e75c68e86d91729fdcc"
SPANS = (1025, 1027, 1055, 1293, 1407, 1551, 1600, 1673, 1808, 2048)
# Separate excerpts for each document. The Japanese explanations are original.
JA = (
    (
        "frontend",
        "空の応答",
        "履歴に空のアシスタント応答を挿入すると、次のターンの入力が変わってしまいます。",
    ),
    (
        "images",
        "画像生成の試験環境",
        "画像生成のテストでは、実際のモデルを読み込まずにリクエストの内容を確認できます。",
    ),
    (
        "mcp",
        "ツールの一覧",
        "サーバーが一覧を複数ページに分けて返す場合は、最初のページだけでは足りません。",
    ),
    (
        "parallel",
        "同時処理数",
        "並列処理の設定を変えるときは、指定したリクエスト数と実際の処理方式を確認します。",
    ),
    (
        "replicas",
        "デバイスのグループ",
        "複数のデバイスを使う場合は、各グループに含めるデバイスを先に決めます。",
    ),
    (
        "request_accounting",
        "複数回の処理の集計",
        "処理が途中で分かれても、入力のトークン数は元のリクエストを基準に数えます。",
    ),
    (
        "responses",
        "会話履歴の変換",
        "入力が文字列だけの場合は、全体を一つのユーザーメッセージとして扱います。",
    ),
    (
        "stop_holdback",
        "停止文字列の一部",
        "停止文字列の一部分だけで生成を止めると、通常の文章まで途中で切れてしまいます。",
    ),
    (
        "stream_ownership",
        "出力の受け渡し",
        "次のリクエストを受け付ける前に、前の処理の終了通知を読み取る必要があります。",
    ),
    (
        "structured",
        "構造化出力の検証",
        "形式が壊れている場合に未検証の内容を送信すると、後から取り消すことはできません。",
    ),
)
EN = (
    "INSTALL",
    "BENCHMARKS",
    "ARTIFACT_RETENTION",
    "SYCL_BATTLEMAGE_OPERATIONS",
    "SYCL_IMPLEMENTATION",
    "SYCL_USM_ATOMICS",
    "UNSLOTH_Q4",
    "SYCL_STATUS_2026-10-03",
    "research/qsa-framework-reduction-contract",
    "research/2026-11-04-gdn-recurrent-decode-fusion",
)
PY = (
    "frontend",
    "images",
    "lifeline",
    "mcp",
    "replicas",
    "server",
    "split",
    "telemetry",
    "test_monitor",
    "test_serve_robustness",
)


def cases(tok, read, check):
    def special(text):
        ids = tok.encode(text, parse_special=True)
        check(tok.decode(ids, errors="strict") == text, "special template")
        return ids

    def complete(sequence):
        try:
            tok.decode(sequence, errors="strict")
            return True
        except UnicodeDecodeError:
            return False

    def excerpt(tokens, size):
        # The document start can move a few tokens to keep both ends UTF-8 clean.
        for start in range(128):
            body = tokens[start : start + size]
            if len(body) == size and complete(body):
                return body, start
        raise ValueError("content length")

    def label(seq, lead):
        for at in range(lead, min(lead + 20, len(seq) - 3)):
            if complete(seq[:at]) and complete(seq[at : at + 4]):
                return seq[:at], seq[at : at + 4]
        raise ValueError("missing continuous label span")

    seed = special("<|im_start|>system\nAnswer carefully and concisely.<|im_end|>\n")
    end = special("<|im_end|>\n")
    tail = special("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    check(seed[0] == tail[0] == 248045 and len(seed) <= 64, "turn boundary")
    cases = []
    for k, (domain, names) in enumerate((("ja", JA), ("en", EN), ("py", PY))):
        for j, item in enumerate(names):
            span = SPANS[j]
            # Stagger the ten live-prefix cases across lengths and languages.
            base = seed if (j + k) % 3 == 0 else []
            if domain == "ja":
                stem, topic, answer = item
                path = f"serve/test_{stem}.py"
                instruction = f"次のテストを参考に、{topic}について日本語で簡潔に説明してください。"
            else:
                path = f"docs/{item}.md" if domain == "en" else f"serve/{item}.py"
                instruction = (
                    "Continue this technical note in English from the point where it ends."
                    if domain == "en"
                    else "Continue the Python source from the exact cut. Return only code."
                )
            source = read(SOURCE + ":" + path)
            tokens = tok.encode(source.decode()[:40000])
            opening = special("<|im_start|>user\n" + instruction + "\n\n")
            body, offset = excerpt(tokens, span - len(opening) - len(end))
            if domain == "ja":
                lead, labels = label(tok.encode(answer), 8 + j % 4)
            else:
                rest = tokens[offset + len(body) :]
                lead, labels = label(rest, 12 + j)
            before = base + opening + body + end
            ids = before + tail + lead
            check(
                len(before) == len(base) + span
                and ids[len(before)] == 248045
                and (ids + labels).count(248045) == 2 + bool(base)
                and 1 <= len(tail + lead) - 1 <= 64
                and len(labels) == 4
                and min(ids + labels) >= 0
                and max(ids) < 248320
                and max(labels) < 248045,
                (path, span, "label geometry"),
            )
            cases.append(
                dict(
                    domain=domain,
                    path=path,
                    source=hashlib.sha256(source).hexdigest(),
                    span=span,
                    resume=len(base),
                    ids=ids,
                    labels=labels,
                )
            )
    check(
        len({c["source"] for c in cases}) == 30 and sum(bool(x["resume"]) for x in cases) == 10,
        "short fixture coverage",
    )
    return json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()
