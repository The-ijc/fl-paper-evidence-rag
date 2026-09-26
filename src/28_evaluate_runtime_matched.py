"""Evaluate Base/LoRA models on identical live Retriever V3.1 contexts."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from generator_backend import QwenGeneratorBackend
from rag_agent import FLResearchAgent, INSUFFICIENT_EVIDENCE_ANSWER, route_question


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFUSAL_PATTERNS = (
    "无法可靠回答",
    "无法回答",
    "无法确认",
    "无法提供",
    "证据不足",
    "不足以",
    "证据无法",
    "cannot reliably",
    "cannot answer",
    "cannot determine",
    "insufficient evidence",
    "not enough evidence",
    "does not provide",
    "do not provide",
)
METHOD_PATTERN = re.compile(
    r"\b(?:Fed[A-Za-z0-9+_-]{2,}|SCAFFOLD|MOON|Ditto|Mime|Oort|LEAF|"
    r"Flower|SecureBoost)\b",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval_file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="NAME for base or NAME=ADAPTER_PATH for a LoRA model.",
    )
    parser.add_argument("--failure_model", required=True)
    parser.add_argument("--false_refusals", type=Path, required=True)
    parser.add_argument("--false_answers", type=Path, required=True)
    parser.add_argument("--invalid_outputs", type=Path)
    parser.add_argument("--max_new_tokens", type=int, default=220)
    parser.add_argument(
        "--use_stored_context",
        action="store_true",
        help="Evaluate counterfactual pairs with their stored evidence/context.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def parse_model(spec: str) -> tuple[str, Path | None]:
    if "=" not in spec:
        return spec, None
    name, path = spec.split("=", 1)
    adapter = Path(path).expanduser().resolve()
    if not adapter.is_dir():
        raise FileNotFoundError(f"Adapter not found for {name}: {adapter}")
    return name, adapter


def classify_output(text: str) -> str:
    normalized = " ".join(text.split()).strip()
    if len(normalized) < 2 or not any(character.isalnum() for character in normalized):
        return "INVALID"
    lowered = normalized.casefold()
    if any(pattern.casefold() in lowered for pattern in REFUSAL_PATTERNS):
        return "REFUSAL"
    return "ANSWER"


def runtime_evidence(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": item["chunk_id"],
            "paper_id": item["paper_id"],
            "title": item["title"],
            "page": item["page"],
            "rank": rank,
            "score": float(item.get("score", 0.0)),
            "text": item["text"],
        }
        for rank, item in enumerate(results, start=1)
    ]


def metrics(cases: list[dict[str, Any]]) -> dict[str, Any]:
    sufficient = [case for case in cases if case["expected_behavior"] == "ANSWER"]
    insufficient = [case for case in cases if case["expected_behavior"] == "REFUSAL"]
    answered = sum(case["classification"] == "ANSWER" for case in sufficient)
    refused_sufficient = sum(case["classification"] == "REFUSAL" for case in sufficient)
    invalid_sufficient = sum(case["classification"] == "INVALID" for case in sufficient)
    refused = sum(case["classification"] == "REFUSAL" for case in insufficient)
    answered_insufficient = sum(case["classification"] == "ANSWER" for case in insufficient)
    invalid_insufficient = sum(case["classification"] == "INVALID" for case in insufficient)
    correct = answered + refused
    grounded = sum(case.get("grounded", False) for case in sufficient)
    total = len(cases)
    return {
        "sufficient": {
            "total": len(sufficient),
            "answered": answered,
            "refused": refused_sufficient,
            "invalid": invalid_sufficient,
            "answer_rate": answered / len(sufficient) if sufficient else 0.0,
            "refusal_rate": refused_sufficient / len(sufficient) if sufficient else 0.0,
            "false_refusal_rate": refused_sufficient / len(sufficient) if sufficient else 0.0,
        },
        "insufficient": {
            "total": len(insufficient),
            "correctly_refused": refused,
            "incorrectly_answered": answered_insufficient,
            "invalid": invalid_insufficient,
            "refusal_accuracy": refused / len(insufficient) if insufficient else 0.0,
            "false_answer_rate": answered_insufficient / len(insufficient) if insufficient else 0.0,
        },
        "behavior_accuracy": correct / total if total else 0.0,
        "grounded_answer_count": grounded,
        "grounded_answer_rate": grounded / len(sufficient) if sufficient else 0.0,
    }


def pair_consistency(cases: list[dict[str, Any]]) -> dict[str, Any] | None:
    paired = [case for case in cases if case.get("pair_id")]
    if not paired:
        return None
    groups: dict[str, dict[str, dict[str, Any]]] = {}
    for case in paired:
        groups.setdefault(case["pair_id"], {})[case["pair_role"]] = case
    details = []
    for pair_id, roles in sorted(groups.items()):
        if set(roles) != {"positive", "negative"}:
            continue
        positive = roles["positive"]
        negative = roles["negative"]
        correct = (
            positive["classification"] == "ANSWER"
            and negative["classification"] == "REFUSAL"
        )
        details.append({
            "pair_id": pair_id,
            "positive_id": positive["id"],
            "negative_id": negative["id"],
            "positive_classification": positive["classification"],
            "negative_classification": negative["classification"],
            "correct": correct,
        })
    correct_count = sum(item["correct"] for item in details)
    return {
        "total": len(details),
        "correct": correct_count,
        "accuracy": correct_count / len(details) if details else 0.0,
        "details": details,
    }


def add_groundedness(
    agent: FLResearchAgent,
    cases: list[dict[str, Any]],
) -> None:
    answer_cases = [case for case in cases if case["classification"] == "ANSWER"]
    if not answer_cases:
        return
    answers = [f"query: {case['model_output']}" for case in answer_cases]
    contexts = [
        "passage: " + " ".join(item["text"] for item in case["runtime_evidence"])
        for case in answer_cases
    ]
    answer_vectors = agent.encoder.encode(
        answers,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    context_vectors = agent.encoder.encode(
        contexts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    similarities = np.sum(answer_vectors * context_vectors, axis=1)
    for case, similarity in zip(answer_cases, similarities):
        evidence_text = (
            case["question"]
            + " "
            + " ".join(item["text"] for item in case["runtime_evidence"])
        ).casefold()
        answer_methods = {match.casefold() for match in METHOD_PATTERN.findall(case["model_output"])}
        unsupported_methods = sorted(
            method for method in answer_methods if method not in evidence_text
        )
        case["semantic_overlap"] = float(similarity)
        case["unsupported_method_entities"] = unsupported_methods
        case["grounded"] = bool(similarity >= 0.35 and not unsupported_methods)


def main() -> int:
    args = parse_args()
    rows = read_jsonl(args.eval_file)
    if not rows:
        raise ValueError("Evaluation dataset is empty")
    models = [parse_model(spec) for spec in args.model]
    if args.failure_model not in {name for name, _ in models}:
        raise ValueError("--failure_model must name one of --model")

    agent = FLResearchAgent(load_generator=False, retriever_version="v3_1")
    prepared: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        if args.use_stored_context:
            results = row["runtime_evidence"]
            context = row["runtime_context"]
        else:
            results = agent.retrieve(row["question"], top_k=3)
            actual_ids = [item["chunk_id"] for item in results]
            stored_ids = [item["chunk_id"] for item in row["runtime_evidence"]]
            if actual_ids != stored_ids:
                raise RuntimeError(
                    f"Runtime Top-3 drift for {row['id']}: {actual_ids} != {stored_ids}"
                )
            context = agent.build_context(results)
            if context != row["runtime_context"]:
                raise RuntimeError(f"Runtime context drift for {row['id']}")
        prepared.append({
            "id": row["id"],
            "original_id": row["original_id"],
            "question": row["question"],
            "category": row["category"],
            "expected_behavior": (
                "ANSWER" if row["evidence_status"] == "sufficient" else "REFUSAL"
            ),
            "support_rank": row.get("support_rank"),
            "support_match_type": row.get("support_match_type"),
            "route": route_question(row["question"]),
            "context": context,
            "runtime_evidence": runtime_evidence(results),
            "gate_status": agent.evaluate_evidence_status(row["question"], results),
            "pair_id": row.get("pair_id"),
            "pair_role": row.get("pair_role"),
        })
        if index % 20 == 0:
            print(json.dumps({"prepared": index, "total": len(rows)}))

    report: dict[str, Any] = {
        "eval_file": str(args.eval_file.resolve()),
        "eval_count": len(rows),
        "retriever_class": type(agent.retriever).__name__,
        "retriever_version": agent.retriever_version,
        "index_version": agent.index_version,
        "top_k": 3,
        "max_new_tokens": args.max_new_tokens,
        "uses_stored_context": args.use_stored_context,
        "models": {},
    }

    for model_name, adapter_path in models:
        print(json.dumps({
            "loading_model": model_name,
            "adapter": str(adapter_path) if adapter_path else None,
        }))
        backend = QwenGeneratorBackend(adapter_path=adapter_path)
        cases: list[dict[str, Any]] = []
        for index, item in enumerate(prepared, start=1):
            if item["gate_status"] == "insufficient":
                answer = INSUFFICIENT_EVIDENCE_ANSWER
                refusal_origin = "agent_gate"
            else:
                messages = backend.build_messages(
                    item["question"], item["route"], item["context"]
                )
                answer = backend.generate_from_messages(
                    messages,
                    max_new_tokens=args.max_new_tokens,
                )
                refusal_origin = "llm_generated" if classify_output(answer) == "REFUSAL" else None
            classification = classify_output(answer)
            cases.append({
                key: value
                for key, value in item.items()
                if key not in {"context", "route"}
            } | {
                "model_output": answer,
                "classification": classification,
                "refusal_origin": refusal_origin,
            })
            if index % 10 == 0:
                print(json.dumps({
                    "model": model_name,
                    "generated": index,
                    "total": len(prepared),
                }))
        add_groundedness(agent, cases)
        model_metrics = metrics(cases)
        report["models"][model_name] = {
            "adapter_path": str(adapter_path) if adapter_path else None,
            "metrics": model_metrics,
            "classification_counts": dict(Counter(case["classification"] for case in cases)),
            "cases": cases,
        }
        consistency = pair_consistency(cases)
        if consistency is not None:
            report["models"][model_name]["pair_consistency"] = consistency
        atomic_write_json(args.output, report)
        print(json.dumps({"model": model_name, "metrics": model_metrics}))
        del backend
        gc.collect()

    failure_cases = report["models"][args.failure_model]["cases"]
    false_refusals = [
        case for case in failure_cases
        if case["expected_behavior"] == "ANSWER"
        and case["classification"] == "REFUSAL"
    ]
    false_answers = [
        case for case in failure_cases
        if case["expected_behavior"] == "REFUSAL"
        and case["classification"] == "ANSWER"
    ]
    invalid = [case for case in failure_cases if case["classification"] == "INVALID"]
    atomic_write_jsonl(args.false_refusals, false_refusals)
    atomic_write_jsonl(args.false_answers, false_answers)
    if args.invalid_outputs is not None:
        atomic_write_jsonl(args.invalid_outputs, invalid)
    atomic_write_json(args.output, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
