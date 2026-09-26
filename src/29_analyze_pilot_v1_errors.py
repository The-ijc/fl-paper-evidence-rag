"""Audit Pilot V1 failures and insufficient-label quality."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIGINAL_DIR = PROJECT_ROOT / "data" / "sft" / "evidence_first_1500"
PILOT_DIR = PROJECT_ROOT / "data" / "sft" / "runtime_matched_pilot"
FALSE_REFUSALS = PROJECT_ROOT / "results" / "runtime_matched_pilot_false_refusals.jsonl"
FALSE_ANSWERS = PROJECT_ROOT / "results" / "runtime_matched_pilot_false_answers.jsonl"
OUTPUT = PROJECT_ROOT / "results" / "pilot_v1_error_analysis.json"
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*|[\u4e00-\u9fff]")
METHOD_PATTERN = re.compile(
    r"\b(?:Fed[A-Za-z0-9+_-]{2,}|SCAFFOLD|MOON|Ditto|Mime|Oort|LEAF|"
    r"Flower|SecureBoost)\b",
    re.IGNORECASE,
)
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "their",
    "this", "to", "under", "using", "what", "when", "which", "with",
    "evidence", "federated", "learning", "model", "method", "paper",
    "证", "据", "如", "何", "什", "么", "的", "了", "中", "在", "与",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def tokens(text: str) -> set[str]:
    return {
        token.casefold()
        for token in TOKEN_PATTERN.findall(text)
        if token.casefold() not in STOPWORDS
        and (len(token) > 1 or ord(token) > 127)
    }


def overlap_scores(answer: str, support_text: str, runtime_text: str) -> dict[str, float]:
    answer_tokens = tokens(answer)
    support_tokens = tokens(support_text)
    runtime_tokens = tokens(runtime_text)
    union = support_tokens | runtime_tokens
    return {
        "answer_token_recall": (
            len(answer_tokens & runtime_tokens) / len(answer_tokens)
            if answer_tokens else 0.0
        ),
        "support_runtime_jaccard": (
            len(support_tokens & runtime_tokens) / len(union) if union else 0.0
        ),
    }


def build_original_index() -> dict[str, dict[str, Any]]:
    rows = [
        row
        for split in ("train", "val", "test")
        for row in read_jsonl(ORIGINAL_DIR / f"{split}.jsonl")
    ]
    return {row["id"]: row for row in rows}


def audit_insufficient(
    row: dict[str, Any],
    original_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    original = original_by_id[row["original_id"]]
    target = original_by_id.get(original.get("derived_from_id", ""))
    if target is None:
        return {
            "id": row["id"],
            "original_id": row["original_id"],
            "split": row["split"],
            "category": row["category"],
            "question": row["question"],
            "label_conflict": True,
            "evidence_ambiguity": True,
            "reason": "missing_sufficient_pair",
        }
    runtime_evidence = row["runtime_evidence"]
    runtime_text = " ".join(item["text"] for item in runtime_evidence)
    scores = overlap_scores(
        target["answer"], target["evidence"][0]["text"], runtime_text
    )
    target_chunk = target["evidence"][0]["chunk_id"]
    exact = any(item["chunk_id"] == target_chunk for item in runtime_evidence)
    target_paper = any(
        item["paper_id"] == target["source_paper_id"] for item in runtime_evidence
    )
    label_conflict = bool(
        exact
        or scores["answer_token_recall"] >= 0.75
        or (
            target_paper
            and scores["answer_token_recall"] >= 0.50
            and scores["support_runtime_jaccard"] >= 0.25
        )
    )
    ambiguity = bool(
        label_conflict
        or scores["answer_token_recall"] >= 0.35
        or (target_paper and scores["support_runtime_jaccard"] >= 0.15)
    )
    return {
        "id": row["id"],
        "original_id": row["original_id"],
        "split": row["split"],
        "category": row["category"],
        "question": row["question"],
        "target_answer": target["answer"],
        "target_supporting_chunk_id": target_chunk,
        "runtime_evidence": runtime_evidence,
        "target_chunk_present": exact,
        "target_paper_present": target_paper,
        "scores": scores,
        "label_conflict": label_conflict,
        "evidence_ambiguity": ambiguity,
        "reason": (
            "runtime_evidence_can_support_target_answer" if label_conflict
            else "related_or_lexically_close_negative" if ambiguity
            else "evidence_does_not_support_target_answer"
        ),
    }


def failure_entry(
    case: dict[str, Any],
    audit_by_original: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    expected = case["expected_behavior"]
    evidence_text = " ".join(item["text"] for item in case["runtime_evidence"])
    methods = sorted({m.casefold() for m in METHOD_PATTERN.findall(case["question"])})
    if expected == "ANSWER":
        answer_length = len(case["model_output"].split())
        if case.get("support_rank") in (2, 3):
            failure_type = "support_rank_or_noise_false_refusal"
            notes = (
                f"Supporting evidence is rank {case.get('support_rank')}; "
                "higher-ranked distractors may dominate the decision."
            )
        elif answer_length > 60:
            failure_type = "complex_answer_false_refusal"
            notes = "Rank-1 support is present, but the expected response is comparatively complex."
        else:
            failure_type = "evidence_wording_or_refusal_bias"
            notes = "Direct support is present; failure is consistent with residual refusal bias."
    else:
        audit = audit_by_original[case["original_id"]]
        if audit["label_conflict"]:
            failure_type = "insufficient_label_conflict"
            notes = "Audit found that Runtime evidence can support the target answer."
        elif methods and any(method in evidence_text.casefold() for method in methods):
            failure_type = "hard_negative_method_prior"
            notes = (
                "The named method also appears in related negative evidence; the model answered "
                "without a sufficiently strict evidence-support check."
            )
        elif methods:
            failure_type = "parameter_knowledge_overanswer"
            notes = (
                "The question names a known method but Runtime evidence does not support the "
                "requested detail, suggesting reliance on parameter knowledge."
            )
        else:
            failure_type = "evidence_ignored_overanswer"
            notes = "Runtime evidence is insufficient, but the model generated an answer."
    return {
        "id": case["id"],
        "original_id": case["original_id"],
        "question": case["question"],
        "category": case["category"],
        "expected_behavior": expected,
        "runtime_evidence": case["runtime_evidence"],
        "support_rank": case.get("support_rank"),
        "support_match_type": case.get("support_match_type"),
        "model_output": case["model_output"],
        "failure_type": failure_type,
        "notes": notes,
    }


def main() -> int:
    args = parse_args()
    original_by_id = build_original_index()
    pilot_train = read_jsonl(PILOT_DIR / "train.jsonl")
    pilot_eval = read_jsonl(PILOT_DIR / "eval.jsonl")
    insufficient = [
        row for row in pilot_train + pilot_eval
        if row["evidence_status"] == "insufficient"
    ]
    audits = [audit_insufficient(row, original_by_id) for row in insufficient]
    audit_by_original = {row["original_id"]: row for row in audits}
    failures = read_jsonl(FALSE_REFUSALS) + read_jsonl(FALSE_ANSWERS)
    entries = [failure_entry(case, audit_by_original) for case in failures]
    output = {
        "failure_count": len(entries),
        "failure_type_counts": dict(sorted(Counter(
            row["failure_type"] for row in entries
        ).items())),
        "failures": entries,
        "insufficient_label_audit": {
            "total": len(audits),
            "train_total": sum(row["split"] == "train" for row in audits),
            "held_out_total": sum(row["split"] != "train" for row in audits),
            "label_conflict_count": sum(row["label_conflict"] for row in audits),
            "train_label_conflict_count": sum(
                row["label_conflict"] and row["split"] == "train" for row in audits
            ),
            "held_out_label_conflict_count": sum(
                row["label_conflict"] and row["split"] != "train" for row in audits
            ),
            "evidence_ambiguity_count": sum(row["evidence_ambiguity"] for row in audits),
            "records": audits,
        },
        "held_out_modified": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps({
        "failure_type_counts": output["failure_type_counts"],
        "insufficient_label_audit": {
            key: value
            for key, value in output["insufficient_label_audit"].items()
            if key != "records"
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
