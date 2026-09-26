"""Shared validation and tokenization helpers for Evidence-First SFT."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, median
from typing import Any, Iterable


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
REQUIRED_SPLITS = ("train", "val", "test")
INSUFFICIENT_PHRASE = "当前检索证据不足以确认该细节"

EXPERIMENT_ROUTE_TERMS = (
    "实验", "实验设置", "实验结果", "准确率", "accuracy",
    "收敛曲线", "曲线", "alpha", "dirichlet", "消融", "ablation",
    "通信成本", "communication cost", "指标", "benchmark", "dataset",
    "数据集",
)
PAPER_ROUTE_TERMS = ("论文", "paper", "作者", "section", "公式", "原文")


def infer_runtime_route(question: str) -> str:
    """Mirror the observable route behavior used by FLResearchAgent."""
    lowered = question.casefold()
    if any(term in lowered for term in EXPERIMENT_ROUTE_TERMS):
        return "experiment"
    if any(term in lowered for term in PAPER_ROUTE_TERMS):
        return "paper"
    return "concept"


def resolve_model_source(
    model_name: str, local_files_only: bool
) -> str:
    """Resolve an existing HF snapshot without changing the model identity."""
    direct_path = Path(model_name).expanduser()
    if direct_path.exists() or not local_files_only:
        return str(direct_path.resolve()) if direct_path.exists() else model_name

    cache_roots: list[Path] = []
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        cache_roots.append(Path(HF_HUB_CACHE))
    except ImportError:
        pass
    cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    if os.environ.get("HF_HOME"):
        cache_roots.append(Path(os.environ["HF_HOME"]) / "hub")

    repository_name = f"models--{model_name.replace('/', '--')}"
    for hub_cache in dict.fromkeys(cache_roots):
        repository_dir = hub_cache / repository_name
        main_ref = repository_dir / "refs" / "main"
        if main_ref.exists():
            revision = main_ref.read_text(encoding="utf-8").strip()
            snapshot = repository_dir / "snapshots" / revision
            if (snapshot / "config.json").exists():
                return str(snapshot)
    return model_name


def build_system_prompt(route: str) -> str:
    """Return the prompt used by QwenGeneratorBackend at runtime."""
    return f"""
你是一名严谨的联邦学习研究助手。

当前问题类型：{route}

请严格根据“检索证据”回答用户问题。
规则：
1. 只基于检索证据回答，不使用证据外知识补全机制、作者、页码或实验数字。
2. 证据不足时，明确说明“当前检索证据不足以确认该细节”。
3. 不要编造论文名称、作者、页码、公式编号、实验设置或算法机制。
4. 对 FedAvg、FedProx、SCAFFOLD 等方法，区分客户端本地训练机制与服务器聚合机制。
5. 使用清晰中文，必要时保留 FedAvg、FedProx、SCAFFOLD、Non-IID、client drift 等英文术语。

Evidence attribution rules:
1. You must attribute every factual claim to the retrieved evidence.
2. Use only claims explicitly supported by the provided evidence.
3. Do not transfer a mechanism from one paper to other papers.
4. A technique mentioned in one evidence item must not be described as a general property of all methods unless multiple evidence items explicitly support that generalization.
5. When synthesizing multiple papers, distinguish general findings from paper-specific mechanisms.
6. If only one paper supports a mechanism, name that actual paper or method (for example, "In FDLORA...") rather than writing "These methods...".
7. Do not infer better performance, lower communication cost, faster convergence, or stronger privacy unless the evidence explicitly supports it.
8. Produce an evidence-scoped draft with one short line per supported claim, using exactly this format: "E1: FDLORA ...". After the colon, every line must begin with the actual paper or method name from that evidence item. Each line may use only the matching evidence item. Omit evidence items that do not directly answer the question.
9. Use only the evidence IDs provided in the context, such as E1, E2, or E3. Never invent E4, numeric citations, author citations, DOI, or URL.
10. Do not add a heading, bullet marker, explanation, or References section. The runtime will convert each scoped line into readable inline citations.
11. Do not copy evidence headers or metadata such as "Paper:", "Source file:", "Page:", or "Evidence:" into the answer.
12. Do not expand an acronym or introduce a technical term unless that wording appears in the cited evidence.
13. State a general finding only when at least two evidence items explicitly support it; otherwise omit the generalization and write only paper-specific statements.
14. For a comparison question, include a separate evidence-scoped line for every method explicitly named in the question.
""".strip()


def build_user_prompt(question: str, evidence: str) -> str:
    """Return the question/evidence envelope used at runtime."""
    return f"""
用户问题：
{question}

检索证据：
{evidence}

请基于上述证据回答。只输出 1 到 3 行 `E#: claim`；冒号后的 claim 必须以对应的真实论文名或方法名开头，并且只能概括该 Evidence item 明确支持的一条事实。不直接回答问题的 evidence 请省略。
""".strip()


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


def percentile(values: list[int], percentage: float) -> float:
    """Calculate a linearly interpolated percentile without NumPy."""
    if not values:
        raise ValueError("Cannot calculate a percentile for an empty list.")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentage
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path} line {line_number} is not valid JSON: {error}"
                ) from error
            if not isinstance(value, dict):
                raise ValueError(
                    f"{path} line {line_number} must be a JSON object."
                )
            value["_source_line"] = line_number
            records.append(value)
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _extract_legacy_qa(
    record: dict[str, Any],
) -> tuple[str, str, list[str]]:
    errors: list[str] = []
    messages = record.get("messages")
    if not isinstance(messages, list):
        return "", "", ["messages must be a list"]
    roles = [item.get("role") for item in messages if isinstance(item, dict)]
    if len(messages) != 2 or roles != ["user", "assistant"]:
        errors.append("messages must contain exactly user then assistant")
    question = ""
    answer = ""
    if len(messages) >= 1 and isinstance(messages[0], dict):
        question_value = messages[0].get("content", "")
        if not isinstance(question_value, str):
            errors.append("question must be a string")
        else:
            question = question_value.strip()
    if len(messages) >= 2 and isinstance(messages[1], dict):
        answer_value = messages[1].get("content", "")
        if not isinstance(answer_value, str):
            errors.append("answer must be a string")
        else:
            answer = answer_value.strip()
    return question, answer, errors


def extract_fields(
    record: dict[str, Any],
) -> tuple[dict[str, str], list[str]]:
    """Read either explicit Evidence-First fields or the legacy QA schema."""
    errors: list[str] = []
    if "question" in record or "answer" in record:
        question_value = record.get("question", "")
        answer_value = record.get("answer", "")
        if not isinstance(question_value, str):
            errors.append("question must be a string")
            question = ""
        else:
            question = question_value.strip()
        if not isinstance(answer_value, str):
            errors.append("answer must be a string")
            answer = ""
        else:
            answer = answer_value.strip()
    else:
        question, answer, message_errors = _extract_legacy_qa(record)
        errors.extend(message_errors)

    evidence = record.get("evidence", "")
    if isinstance(evidence, list):
        if not all(isinstance(item, str) for item in evidence):
            errors.append("evidence list items must be strings")
            evidence = ""
        else:
            evidence = "\n\n".join(item.strip() for item in evidence)
    elif not isinstance(evidence, str):
        errors.append("evidence must be a string or list of strings")
        evidence = ""
    evidence = evidence.strip()
    status_value = record.get("evidence_status", "")
    if not isinstance(status_value, str):
        errors.append("evidence_status must be a string")
        evidence_status = ""
    else:
        evidence_status = status_value.strip().lower()
    route_value = record.get("route", "concept")
    if not isinstance(route_value, str):
        errors.append("route must be a string")
        route = ""
    else:
        route = route_value.strip() or "concept"

    if not question:
        errors.append("question is empty")
    if not answer:
        errors.append("answer is empty")
    if not evidence:
        errors.append("evidence is empty")
    if evidence_status not in {"sufficient", "insufficient"}:
        errors.append("evidence_status must be sufficient or insufficient")
    if evidence_status == "insufficient" and INSUFFICIENT_PHRASE not in answer:
        errors.append(
            "insufficient sample does not contain the runtime refusal phrase"
        )

    return {
        "question": question,
        "evidence": evidence,
        "answer": answer,
        "evidence_status": evidence_status,
        "route": route,
    }, errors


def standardize_record(
    record: dict[str, Any], split: str, source_path: Path
) -> dict[str, Any]:
    fields, errors = extract_fields(record)
    if errors:
        location = f"{source_path}:{record.get('_source_line', '?')}"
        raise ValueError(f"{location}: {'; '.join(errors)}")

    record_id = str(record.get("id", "")).strip()
    if not record_id:
        digest = hashlib.sha256(
            fields["question"].encode("utf-8")
        ).hexdigest()[:12]
        record_id = f"{split}-{digest}"

    return {
        "id": record_id,
        "split": split,
        "category": record.get("category"),
        "route": fields["route"],
        "evidence_status": fields["evidence_status"],
        "messages": [
            {
                "role": "system",
                "content": build_system_prompt(fields["route"]),
            },
            {
                "role": "user",
                "content": build_user_prompt(
                    fields["question"], fields["evidence"]
                ),
            },
            {"role": "assistant", "content": fields["answer"]},
        ],
        "source": {
            "path": str(source_path),
            "line": record.get("_source_line"),
        },
    }


def audit_splits(
    split_records: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    report: dict[str, Any] = {"splits": {}, "cross_split": {}}
    normalized: dict[str, dict[str, set[str]]] = {}

    for split, records in split_records.items():
        questions: list[str] = []
        answers: list[str] = []
        samples: list[str] = []
        evidence_lengths: list[int] = []
        question_lengths: list[int] = []
        answer_lengths: list[int] = []
        status_counts: Counter[str] = Counter()
        schema_counts: Counter[str] = Counter()
        issue_counts: Counter[str] = Counter()
        refusal_count = 0
        eligible_count = 0

        for record in records:
            fields, errors = extract_fields(record)
            schema_counts[",".join(sorted(
                key for key in record if key != "_source_line"
            ))] += 1
            for error in errors:
                issue_counts[error] += 1
            if not errors:
                eligible_count += 1

            question = fields["question"]
            answer = fields["answer"]
            questions.append(normalize_text(question))
            answers.append(normalize_text(answer))
            samples.append(
                normalize_text(question) + "\u0000" + normalize_text(answer)
            )
            question_lengths.append(len(question))
            evidence_lengths.append(len(fields["evidence"]))
            answer_lengths.append(len(answer))
            status_counts[fields["evidence_status"] or "missing"] += 1
            if INSUFFICIENT_PHRASE in answer:
                refusal_count += 1

        question_counts = Counter(questions)
        answer_counts = Counter(answers)
        sample_counts = Counter(samples)
        normalized[split] = {
            "questions": set(questions),
            "answers": set(answers),
            "samples": set(samples),
        }
        report["splits"][split] = {
            "sample_count": len(records),
            "schema_counts": dict(schema_counts),
            "training_eligible_count": eligible_count,
            "issue_counts": dict(issue_counts),
            "evidence_status_counts": dict(status_counts),
            "refusal_count": refusal_count,
            "refusal_ratio": refusal_count / len(records) if records else 0.0,
            "duplicate_question_count": sum(
                count - 1 for count in question_counts.values() if count > 1
            ),
            "duplicate_answer_count": sum(
                count - 1 for count in answer_counts.values() if count > 1
            ),
            "duplicate_sample_count": sum(
                count - 1 for count in sample_counts.values() if count > 1
            ),
            "character_lengths": {
                "question": length_statistics(question_lengths),
                "evidence": length_statistics(evidence_lengths),
                "answer": length_statistics(answer_lengths),
            },
        }

    for index, left in enumerate(REQUIRED_SPLITS):
        for right in REQUIRED_SPLITS[index + 1:]:
            if left not in normalized or right not in normalized:
                continue
            key = f"{left}_vs_{right}"
            report["cross_split"][key] = {
                "question_overlap": len(
                    normalized[left]["questions"]
                    & normalized[right]["questions"]
                ),
                "answer_overlap": len(
                    normalized[left]["answers"]
                    & normalized[right]["answers"]
                ),
                "sample_overlap": len(
                    normalized[left]["samples"]
                    & normalized[right]["samples"]
                ),
            }

    return report


def length_statistics(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {
            "min": None,
            "mean": None,
            "median": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "min": min(values),
        "mean": mean(values),
        "median": median(values),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values),
    }


def validate_standardized_record(record: dict[str, Any]) -> None:
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        raise ValueError("messages must contain system, user, and assistant")
    roles = [message.get("role") for message in messages]
    if roles != ["system", "user", "assistant"]:
        raise ValueError(f"unexpected chat roles: {roles}")
    if any(not str(message.get("content", "")).strip() for message in messages):
        raise ValueError("chat message content cannot be empty")
    if "检索证据：\n\n请基于上述证据回答。" in messages[1]["content"]:
        raise ValueError("standardized user prompt contains empty evidence")
    status = record.get("evidence_status")
    if status not in {"sufficient", "insufficient"}:
        raise ValueError("invalid evidence_status")


def apply_chat_template_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool,
) -> list[int]:
    """Normalize chat-template output across Transformers versions."""
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    if hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    elif isinstance(encoded, dict):
        encoded = encoded["input_ids"]
    if encoded and isinstance(encoded[0], list):
        if len(encoded) != 1:
            raise ValueError("Expected one chat sample, received a batch")
        encoded = encoded[0]
    return list(encoded)


def tokenize_with_assistant_mask(
    tokenizer: Any,
    record: dict[str, Any],
    max_length: int,
) -> dict[str, list[int]]:
    """Tokenize with Qwen's template and supervise only assistant tokens."""
    validate_standardized_record(record)
    messages = record["messages"]
    prompt_ids = apply_chat_template_ids(
        tokenizer,
        messages[:-1],
        add_generation_prompt=True,
    )
    full_ids = apply_chat_template_ids(
        tokenizer,
        messages,
        add_generation_prompt=False,
    )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "Qwen chat template prefix mismatch; assistant boundary is unsafe"
        )
    if len(full_ids) > max_length:
        raise ValueError(
            f"sample {record.get('id')} has {len(full_ids)} tokens, "
            f"exceeding max_length={max_length}; truncation is disabled"
        )
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    supervised = sum(label != -100 for label in labels)
    if supervised == 0:
        raise ValueError(f"sample {record.get('id')} has no assistant labels")
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def token_length_statistics(
    tokenizer: Any, records: list[dict[str, Any]]
) -> dict[str, float | int | None]:
    lengths = [
        len(apply_chat_template_ids(
            tokenizer,
            record["messages"],
            add_generation_prompt=False,
        ))
        for record in records
    ]
    return length_statistics(lengths)
