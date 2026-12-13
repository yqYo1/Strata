"""Fixed long-output workloads; MTP categories require observed proposal counts."""
from __future__ import annotations

import math
import re

MIN_OUTPUT_TOKENS = 1024
MAX_OUTPUT_TOKENS = 16384
NEAR_CAPACITY_OUTPUT_TOKENS = 11520
OUTPUT_TOKEN_CHOICES = (NEAR_CAPACITY_OUTPUT_TOKENS, 16384, 24576, 32768, 65536)
CONTEXT_RESERVE = 256
PREFLIGHT_CONTEXT_RESERVE = 512
MIN_BODY_CHARS = 512  # presence/substance check, deliberately not a token-count estimate
MIN_INPUT_TOKENS = 32768
TARGET_INPUT_TOKENS = 33792  # calibration is approximate; check actual usage afterwards
MIN_DRAFTS = 256
WORKLOAD_VERSION = 5
THINKING = True
SAMPLING_PROFILES = ("greedy", "qwen-thinking")
DEFAULT_SAMPLING_SEED = 1
STANDARD_INPUT_CASE = "standard-v5-33k"
SPLIT_INPUT_CASE = "split-v1-96k"
DOSSIER_INPUT_CASE = "methods-v1-33k"
NEAR_CAPACITY_INPUT_CASE = "near-capacity-v1-249857"
Q8_CROSSOVER_INPUT_CASE = "near-capacity-v1-233600"
ALIGNED_CUT_INPUT_CASE = "aligned-cut-v1-196609"
EXACT_INPUT_CASES = (NEAR_CAPACITY_INPUT_CASE, Q8_CROSSOVER_INPUT_CASE, ALIGNED_CUT_INPUT_CASE)
INPUT_CASES = (STANDARD_INPUT_CASE, SPLIT_INPUT_CASE, DOSSIER_INPUT_CASE, *EXACT_INPUT_CASES)
NEAR_CAPACITY_INPUT_TOKENS = 249857
Q8_CROSSOVER_INPUT_TOKENS = 233600
ALIGNED_CUT_INPUT_TOKENS = 196609
SPLIT_TARGET_INPUT_TOKENS = 98304
SPLIT_MIN_INPUT_TOKENS = 90114
SPLIT_MAX_INPUT_TOKENS = 117489
COUNTED_INPUTS = {
    SPLIT_INPUT_CASE: ("split-v1", SPLIT_TARGET_INPUT_TOKENS, SPLIT_MIN_INPUT_TOKENS, SPLIT_MAX_INPUT_TOKENS),
    DOSSIER_INPUT_CASE: ("methods-v1", TARGET_INPUT_TOKENS, MIN_INPUT_TOKENS, 40960),
    NEAR_CAPACITY_INPUT_CASE: ("near-capacity-v2-chat-warmup", NEAR_CAPACITY_INPUT_TOKENS,
                               NEAR_CAPACITY_INPUT_TOKENS, NEAR_CAPACITY_INPUT_TOKENS),
    Q8_CROSSOVER_INPUT_CASE: ("near-capacity-v1-233600", Q8_CROSSOVER_INPUT_TOKENS,
                              Q8_CROSSOVER_INPUT_TOKENS, Q8_CROSSOVER_INPUT_TOKENS),
    ALIGNED_CUT_INPUT_CASE: ("aligned-cut-v1-196609", ALIGNED_CUT_INPUT_TOKENS,
                             ALIGNED_CUT_INPUT_TOKENS, ALIGNED_CUT_INPUT_TOKENS),
}


def validate_exact_body_hashes(hashes, input_case, workload, runs):
    if not hashes:
        return
    # The dossier has a fixed payload per run, even when --long-generation-workload
    # is omitted. It has a count range, so keep it out of EXACT_INPUT_CASES.
    dossier = input_case == DOSSIER_INPUT_CASE
    workload_count = 1 if workload or dossier else len(WORKLOADS)
    if (input_case not in EXACT_INPUT_CASES and not dossier) or len(hashes) != runs * workload_count:
        raise ValueError("supply one body SHA-256 per exact or dossier generation request")
    if any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in hashes):
        raise ValueError("expected body SHA-256 must be 64 lowercase hexadecimal digits")


def word_list_messages(name, tag, background):
    return [{"role": "system", "content": "Follow the final task. The background word list is "
             "irrelevant reference data. Do not summarize it. Complete the task in detail."},
            {"role": "user", "content": f"[{tag}]\n<background>\n{background}\n</background>"
             f"\n\nTask:\n{WORKLOADS[name]['instruction']}"}]


DOSSIER_TASK = (
    "Write an evidence synthesis for the fictional instrument commissioning board. Cover every field "
    "site in the dossier. For each site, identify the two reports that can be compared directly, compute "
    "the change in out-of-tolerance events per 100 inspections, and explain why the other reports are "
    "excluded from that comparison. Keep all counts, units, cohorts and observation windows traceable "
    "to report IDs. Use the maintenance notes and the audit extracts to discuss alternative explanations "
    "and missingness. Treat the extracts as selected examples, not denominators. Then rank the sites "
    "by strength of evidence, give two concrete counterexamples to a pooled improvement claim, and "
    "propose a follow-up study with a decision threshold and a check for missing inspections. Include "
    "an evidence table and a substantial technical narrative, not just an outline."
)


def methods_dossier_messages(run, nonce):
    """Generate the deterministic methods packet without calibration or external data."""
    sites = (
        "Alder quay", "Brick freight shed", "Cairn tunnel", "Dune service yard", "Elm archive",
        "Flint warehouse", "Gable washroom", "Haven workshop", "Iris depot", "Juniper control room",
        "Kestrel loading bay", "Linden ferry terminal", "Maple pumping station", "Nacre cold room",
        "Orchard substation", "Pine dispatch office", "Quartz hangar", "Reed repair shop",
        "Slate transfer dock", "Tern sorting hall", "Umbra test chamber", "Vale equipment shed",
        "Willow assembly room", "Yarrow inspection booth",
    )
    notes = (
        "The rain shield was reinstalled between inspections. Compare only supervised visits before "
        "closing the ticket; nighttime observations use a shortened checklist.",
        "The logger continued collecting during a power interruption. The operator wrote times on the "
        "paper backup in local time. The summary export uses UTC.",
        "Labels declared as replacements were transcribed from the rack roster. Two positions were "
        "moved to an adjoining bench, which kept its original station code.",
        "The contractor delivered a spreadsheet with a second total that counts inspections in progress. "
        "The signed inspection register counts only completed records.",
        "One test rig was relocated to a quieter room. The median dashboard score is based on one "
        "result per instrument after retries, while the quality ledger includes the retry flags.",
        "The stockroom issued a different batch of reference strips. Its stated resolution is unchanged, "
        "and the qualification log retains the lot number and rounding convention.",
    )
    sections = []
    for i, site in enumerate(sites):
        site_id = f"S{i + 1:02d}"
        window = (7, 14, 28)[i % 3]
        limit = (2, 3, 5, 8)[i % 4]
        revision = ("R17", "K4", "V31", "J12", "L90")[i % 5]
        base_count = 96 + (i * 37) % 174
        follow_count = 88 + (i * 53) % 190
        base_bad = 5 + (i * 7) % 37
        follow_bad = 3 + (i * 11) % 40
        note = notes[i % len(notes)]
        heading = (
            f"## {site} ({site_id})\n"
            f"Protocol {revision}-{site_id} applies to fixed instruments. The threshold is an absolute "
            f"deviation greater than {limit} engineering units from the inspected reference. Count only "
            "completed inspections with both an instrument reading and a reference reading. Count one "
            "event per inspection even if several readings cross the threshold. Pair a baseline with a "
            "follow-up only when cohort, threshold, denominator and window agree."
        )
        report_ids = [f"{site_id}-{(31 * i + 23 * j) % 97:02d}" for j in range(5)]
        reports = [
            f"Report {report_ids[0]}. The signed baseline ledger for the {window}-day fixed-instrument "
            f"window contains {base_count} completed inspections and {base_bad} out-of-tolerance events. "
            f"The reference revision was {revision}. Visit identifiers are unique within the period, "
            "but the same instrument can be inspected more than once. Incomplete checks are kept on a "
            "separate exceptions sheet and carry no gate outcome. The supervising technician verified "
            "reference readings against the daily sign-off file before releasing the ledger.",
            f"Bulletin {report_ids[1]}. An unsigned dashboard snapshot reports {base_bad + 3} events "
            f"among {base_count + 19} open and completed tickets. Its time filter covers "
            f"{window + 2} days, and the portable-instrument rack is included. A carryover flag means "
            "a finding was still open at midnight, not that another inspection occurred. The export "
            "contains explanatory comments but lacks the per-record field indicating a completed check.",
            f"Report {report_ids[2]}. The follow-up register uses the same {window}-day window length, "
            f"fixed-instrument cohort, {limit}-unit limit and {revision} reference. It records "
            f"{follow_count} completed inspections, with {follow_bad} out-of-tolerance events. "
            "The new fixture was installed after the baseline window. The technician tracked the "
            "number of failed sign-offs separately because missing references might concentrate in "
            "the busiest shift. The reported denominator is completed inspections, not scheduled visits.",
            f"Appendix {report_ids[3]}. The regional contractor quotes {follow_bad + 5} exceedances from "
            f"{follow_count + 11} measurements. A measurement is an individual probe reading, even "
            "when several were taken in one visit. This reconstruction uses a percent-relative "
            "limit and the portable as well as fixed racks. It is included as a cross-check of the "
            "reporting system. It cannot yield a visit-level rate without the original visit identifiers.",
            f"Maintenance note {report_ids[4]}. {note} This note documents field conditions and "
            "may explain a difference in measured rates. It supplies neither a new denominator "
            "nor a corrected event count. If an effect depends on the unsigned dashboard, mark "
            "that claim as tentative in the synthesis."
        ]
        offset = i % len(reports)
        rows = [f"Audit extract {site_id}-A. Selected paperwork rows from both periods.",
                "Ticket | period | shift | rack | instrument reading | reference reading | closure"]
        for j in range(32):
            ticket = f"{site_id}/{(149 * i + 73 * j) % 997:03d}"
            period = ("before", "after")[(i + j) % 2]
            shift = ("morning", "evening", "overnight")[(i + j * 2) % 3]
            rack = "portable" if (i * 3 + j) % 7 == 0 else "fixed"
            reference = 110 + (i * 19 + j * 29) % 213
            reading = reference + (j * 13 + i * 7) % 17 - 8
            status = ("unverified", "duplicate", "open", "signed", "signed", "signed")[(i + j * 5) % 6]
            reference_field = str(reference) if status != "unverified" else "missing"
            rows.append(f"{ticket} | {period} | {shift} | {rack} | {reading} | {reference_field} | {status}")
        sections.append("\n\n".join([heading, *reports[offset:], *reports[:offset], "\n".join(rows)]))
    return [
        {"role": "system", "content": "Use the provided fictional source documents. Cite their IDs and show calculations."},
        {"role": "user", "content": f"[methods-v1 run {run} {nonce}]\n"
         + "\n\n".join(sections) + "\n\nTask:\n" + DOSSIER_TASK},
    ]

WORKLOADS = {
    "regular-code": {
        "expected_mtp": "strong",
        "instruction": (
            "Write a complete Python module containing 80 small unit tests for an integer identity function. "
            "Start with import unittest and def identity(value): return value. Then define class "
            "TestIdentity(unittest.TestCase). Write a separate test_000 through test_079 method, in order, "
            "each with self.assertEqual(identity(N), N), where N is that method's index. "
            "Use the same formatting for every method. Include every method explicitly; do not use loops, "
            "ellipsis or a summary. Finish with the usual unittest.main guard. "
            "Give the full module rather than a short example."
        ),
    },
    "varied-prose": {
        "expected_mtp": "weak",
        "instruction": (
            "日本語で4000字以上の独創的な短編小説を最初から最後まで詳しく書いてください。"
            "舞台は架空の港町の夜市です。旅先で道に迷った一人の時計修理職人が、"
            "古い方位磁針を売る店主と出会い、見知らぬ人に宛てた手紙を預かります。"
            "夜市を歩きながら手紙の届け先を探し、夜明けまでに小さな旅を終える物語にしてください。"
            "主人公の視点で、屋台の食べ物、海辺の天気、町の音や匂い、出会う人との会話を"
            "具体的に描いてください。主人公が何を感じ、なぜ次の行動を選んだかを、"
            "出来事の中で自然に伝えてください。複雑な謎や厳密な仕掛けは必要ありません。"
            "箇条書き、構想、要約、執筆方針の説明ではなく、始まりから結末までの小説本文を"
            "十分な長さで出力してください。"
        ),
    },
}


def sampling_plan(profile="greedy", seed=None):
    """Keep legacy wire requests; opt in to a separate reproducible distribution.

    Qwen/Qwen3.8-Flash-Next generation_config at de4b8e4d43b917e7706784d8bb445c9af86a3540
    supplies temperature/top-p/top-k. Neutral penalties and positive seeds are
    explicit benchmark controls, not a claim of bit-identical model output.
    """
    if profile not in SAMPLING_PROFILES:
        raise ValueError("unsupported long-generation sampling profile")
    if profile == "greedy":
        if seed is not None:
            raise ValueError("a long-generation seed requires qwen-thinking sampling")
        return dict(profile=profile, version=1, request_parameters={"temperature": 0}, seed_policy="unused")
    seed = DEFAULT_SAMPLING_SEED if seed is None else seed
    if type(seed) is not int or not 1 <= seed <= (1 << 63) - 1:
        raise ValueError("long-generation seed must be an integer in 1..2**63-1")
    return dict(profile=profile, version=1, seed_policy="base-plus-run; same seed for both workloads",
        request_parameters=dict(temperature=1.0, top_p=.95, top_k=20, min_p=0.0,
            repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
            penalty_last_n=0, seed=seed))


def sampling_request(plan, run):
    """Fresh overrides; greedy keeps chat_body's defaults and existing wire bytes."""
    if type(run) is not int or run < 0:
        raise ValueError("long-generation run must be a nonnegative integer")
    if plan["profile"] == "greedy":
        return {}
    parameters = dict(plan["request_parameters"])
    parameters["seed"] += run
    if parameters["seed"] > (1 << 63) - 1:
        raise ValueError("long-generation seed plus run exceeds 2**63-1")
    return parameters


def sample_eligibility(raw, sample, minimum=MIN_OUTPUT_TOKENS,
                       maximum=MAX_OUTPUT_TOKENS, context=None):
    """No stream-piece fallback, short/EOS success or absent clock can pass this gate."""
    if type(maximum) is not int or maximum not in OUTPUT_TOKEN_CHOICES:
        raise ValueError("unsupported long-generation output budget")
    reasons = []
    usage = raw.get("usage") or {}
    generated = usage.get("completion_tokens")
    if not sample.get("ok") or not raw.get("done_received") or raw.get("finish_reason") not in ("stop", "length"):
        reasons.append("response did not finish normally")
    if type(generated) is not int or not minimum <= generated <= maximum:
        reasons.append(f"actual completion usage is outside {minimum}..{maximum} tokens")
    if len(raw.get("text") or "") < MIN_BODY_CHARS:
        reasons.append("thinking did not leave at least 512 characters of answer body")
    if not raw.get("reasoning_text"):
        reasons.append("thinking output is absent")
    prompt = usage.get("prompt_tokens")
    if type(prompt) is not int or prompt < MIN_INPUT_TOKENS:
        reasons.append("actual input is below 32768 tokens or unreported")
    if context is not None and (type(context) is not int or type(prompt) is not int or
                                prompt + maximum + CONTEXT_RESERVE > context):
        reasons.append("actual input leaves insufficient context for the requested output budget")
    if sample.get("reused_tokens") != 0:
        reasons.append("fresh-prefix reuse is nonzero or unreported")
    for field in ("decode_tps", "decode_ms"):
        value = sample.get(field)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            reasons.append(f"{field} is absent or invalid")
    if sample.get("decode_tps_source") != "engine":
        reasons.append("engine decode clock is missing")
    speed_reasons = list(reasons)
    offered, accepted = sample.get("drafts_offered"), sample.get("drafts_accepted")
    counters_ok = (type(offered) is int and type(accepted) is int and 0 <= accepted <= offered)
    rate = accepted / offered if counters_ok and offered > 0 else None
    if not counters_ok or offered < MIN_DRAFTS:
        reasons.append("MTP counters are missing, invalid or below 256 offered drafts")
    return {"eligible": not reasons, "agreement_eligible": not reasons,
            "speed_eligible": not speed_reasons, "speed_ineligible_reasons": speed_reasons, "ineligible_reasons": reasons, "acceptance_rate": rate,
            "usage_generated_tokens": generated, "completion_includes_thinking": True}


def classify_pair(workloads, runs):
    """Predeclared conservative bands, independent of the candidate's measured speed."""
    regular = workloads["regular-code"]["requests"]
    reasoning = workloads["varied-prose"]["requests"]
    enough = runs >= 3 and all(len(rows) == runs and all(r["eligible"] for r in rows)
                              for rows in (regular, reasoning))
    strong = enough and all(r["acceptance_rate"] >= .60 for r in regular)
    weak = enough and all(r["acceptance_rate"] <= .40 for r in reasoning)
    return {"qualified": bool(strong and weak), "strong_case_confirmed": bool(strong),
            "weak_case_confirmed": bool(weak), "minimum_runs": 3,
            "strong_min_acceptance": .60, "weak_max_acceptance": .40,
            "scope": "Observed draft agreement only; prompts do not guarantee an MTP regime or prove speedup."}


def run_eligible(sample, speed_only=False):
    """Explicit throughput runs may have zero drafts; agreement stays separate."""
    offered, accepted = sample.get("drafts_offered"), sample.get("drafts_accepted")
    valid = type(offered) is int and type(accepted) is int and 0 <= accepted <= offered
    return bool(valid and sample.get("speed_eligible" if speed_only else "eligible") is True)


def split_sample_eligibility(raw, sample, proof, maximum=MAX_OUTPUT_TOKENS, context=None):
    """Qualify client counts/body only; native split admission remains a separate gate."""
    return counted_sample_eligibility(raw, sample, proof, SPLIT_INPUT_CASE, maximum, context)


def counted_sample_eligibility(raw, sample, proof, input_case, maximum=MAX_OUTPUT_TOKENS, context=None):
    """Qualify the counted wire request without assuming a native prefill route."""
    _, target, lower, upper = COUNTED_INPUTS[input_case]
    result = sample_eligibility(raw, sample, maximum=maximum, context=context)
    errors = []
    prompt = (raw.get("usage") or {}).get("prompt_tokens")
    read = (raw.get("timings") or {}).get("prompt_n")
    if (type(prompt) is not int or type(read) is not int or prompt != read or
            not lower <= prompt <= upper):
        errors.append(f"{input_case} needs matching actual prompt/read counts in {lower}..{upper}")
    if type(context) is not int or context <= 0:
        errors.append(f"{input_case} needs known context and output room")
    for field in ("prompt_ms", "prompt_tps", "decode_ms", "decode_tps"):
        value = sample.get(field)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            errors.append(f"{field} is absent or invalid for {input_case}")
    if sample.get("prompt_tps_source") != "engine":
        errors.append("engine prefill clock is missing")
    proof = proof if isinstance(proof, dict) else {}
    sha = proof.get("body_sha256")
    if (not isinstance(sha, str) or len(sha) != 64 or
            any(c not in "0123456789abcdef" for c in sha) or
            raw.get("request_sha256") != sha or sample.get("request_sha256") != sha or
            proof.get("input_case") != input_case or
            type(proof.get("counted_input_tokens")) is not int or
            proof.get("counted_input_tokens") != prompt):
        errors.append("timed body/count differs from the count-only preflight")
    result["speed_ineligible_reasons"].extend(errors)
    result["ineligible_reasons"].extend(errors)
    result.update(eligible=not result["ineligible_reasons"],
        agreement_eligible=not result["ineligible_reasons"],
        speed_eligible=not result["speed_ineligible_reasons"],
        input_case=input_case, target_input_tokens=target,
        counted_input_tokens=proof.get("counted_input_tokens"), count_preflight_body_sha256=sha,
        native_route_qualified=False, timing_frontend_state="post-count-preflight")
    return result
