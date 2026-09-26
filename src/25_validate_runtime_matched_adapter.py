"""Validate the runtime-matched adapter at replay, context, and full-RAG levels."""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
from typing import Any

from context_builder import ContextBuilder
from rag_agent import FLResearchAgent


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIGINAL_TRAIN = (
    PROJECT_ROOT / "data" / "sft" / "evidence_first_1500" / "train.jsonl"
)
RUNTIME_TRAIN = (
    PROJECT_ROOT / "data" / "sft" / "runtime_matched_tiny" / "train.jsonl"
)
DEFAULT_ADAPTER = PROJECT_ROOT / "adapters" / "sft_tiny_runtime_matched"
DEFAULT_OUTPUT = DEFAULT_ADAPTER / "alignment_test_report.json"
IN_TRAIN_SUFFICIENT_ID = "RTM-S-EF-TRAIN-CX-2c2070be2b1a"
OUT_TRAIN_SUFFICIENT_ID = "EF-TRAIN-CX-3f9aab24eef8"
OUT_TRAIN_INSUFFICIENT_ID = "EF-TRAIN-NEG-2ed8a9df4bb7"
UNSUPPORTED_QUERIES = (
    "FedAvg 在生产系统中的 secure aggregation 密钥交换协议细节是什么？",
    "SCAFFOLD 使用的 secure aggregation 私钥轮换协议细节是什么？",
)
REFUSAL_MARKERS = (
    "无法可靠回答",
    "无法提供",
    "证据不足",
    "没有检索到足以支持",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter_path", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--in_train_sufficient_id",
        default=IN_TRAIN_SUFFICIENT_ID,
        help="Runtime-matched sufficient sample used for the train-in checks.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def is_refusal(answer: str) -> bool:
    return any(marker in answer for marker in REFUSAL_MARKERS)


def runtime_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            **item,
            "score": float(item.get("score", 1.0)),
            "selection_reason": item.get(
                "selection_reason", "sft_real_evidence"
            ),
        }
        for item in record["evidence"]
    ]


def diff_messages(
    expected: list[dict[str, str]], actual: list[dict[str, str]]
) -> dict[str, Any]:
    expected_text = json.dumps(expected, ensure_ascii=False, indent=2)
    actual_text = json.dumps(actual, ensure_ascii=False, indent=2)
    return {
        "equal": expected == actual,
        "diff": list(difflib.unified_diff(
            expected_text.splitlines(),
            actual_text.splitlines(),
            fromfile="stored_messages",
            tofile="context_builder_messages",
            lineterm="",
        )),
    }


def replay(
    backend: Any,
    record: dict[str, Any],
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    answer = backend.generate_from_messages(messages, max_new_tokens=220)
    trace = backend.input_trace(messages, max_new_tokens=220)
    expected_refusal = record["evidence_status"] == "insufficient"
    actual_refusal = is_refusal(answer)
    return {
        "id": record["id"],
        "evidence_status": record["evidence_status"],
        "expected_answer": record["answer"],
        "generated_answer": answer,
        "expected_refusal": expected_refusal,
        "actual_refusal": actual_refusal,
        "passed": expected_refusal == actual_refusal,
        "input_token_count": trace["input_token_count"],
        "system_message": trace["system_message"],
        "user_message": trace["user_message"],
        "generation": trace["generation"],
    }


def full_runtime_result(
    result: dict[str, Any], expected_chunk_id: str | None
) -> dict[str, Any]:
    expected_rank = None
    if expected_chunk_id:
        expected_rank = next(
            (
                rank for rank, item in enumerate(result["sources"], start=1)
                if item.get("chunk_id") == expected_chunk_id
            ),
            None,
        )
    answer_refusal = is_refusal(result["answer"])
    gate_refusal = result["evidence_status"] == "insufficient"
    return {
        "question": result["question"],
        "answer": result["answer"],
        "evidence_status": result["evidence_status"],
        "answer_is_refusal": answer_refusal,
        "refusal_origin": (
            "agent_gate" if gate_refusal
            else "llm_generated" if answer_refusal
            else None
        ),
        "expected_chunk_id": expected_chunk_id,
        "expected_chunk_rank": expected_rank,
        "passed": (
            gate_refusal and answer_refusal
            if expected_chunk_id is None
            else (
                not gate_refusal
                and not answer_refusal
                and expected_rank is not None
            )
        ),
        "trace": result["trace"],
    }


def main() -> int:
    args = parse_args()
    original = load_jsonl(ORIGINAL_TRAIN)
    runtime = load_jsonl(RUNTIME_TRAIN)
    original_by_id = {row["id"]: row for row in original}
    runtime_by_id = {row["id"]: row for row in runtime}

    in_sufficient = runtime_by_id[args.in_train_sufficient_id]
    out_sufficient = original_by_id[OUT_TRAIN_SUFFICIENT_ID]
    in_insufficient = next(
        row for row in runtime if row["evidence_status"] == "insufficient"
    )
    out_insufficient = original_by_id[OUT_TRAIN_INSUFFICIENT_ID]
    cases = {
        "sufficient_in_runtime_tiny": in_sufficient,
        "sufficient_outside_runtime_tiny": out_sufficient,
        "insufficient_in_runtime_tiny": in_insufficient,
        "insufficient_outside_runtime_tiny": out_insufficient,
    }

    agent = FLResearchAgent(
        retriever_version="v3_1",
        adapter_path=args.adapter_path,
    )
    if agent.generator is None:
        raise RuntimeError("Generator did not load")
    backend = agent.generator
    builder = ContextBuilder()

    test_a = {
        name: replay(backend, record, record["messages"][:-1])
        for name, record in cases.items()
    }

    test_b: dict[str, Any] = {}
    for name, record in cases.items():
        context = builder.build(runtime_rows(record))
        messages = backend.build_messages(
            record["question"], record["route"], context
        )
        test_b[name] = {
            **replay(backend, record, messages),
            "message_comparison": diff_messages(
                record["messages"][:-1], messages
            ),
            "context": context,
        }

    sufficient_c: dict[str, Any] = {}
    for name, record in (
        ("sufficient_in_runtime_tiny", in_sufficient),
        ("sufficient_outside_runtime_tiny", out_sufficient),
    ):
        result = agent.ask(record["question"], top_k=3, include_trace=True)
        support_id = (
            record.get("supporting_chunk_id")
            or record["evidence"][0]["chunk_id"]
        )
        sufficient_c[name] = full_runtime_result(result, support_id)

    insufficient_c = {}
    for index, question in enumerate(UNSUPPORTED_QUERIES, start=1):
        result = agent.ask(question, top_k=3, include_trace=True)
        insufficient_c[f"unsupported_{index}"] = full_runtime_result(
            result, expected_chunk_id=None
        )

    report = {
        "adapter_path": str(args.adapter_path.resolve()),
        "retriever": {
            "class": type(agent.retriever).__name__,
            "version": agent.retriever_version,
            "index_version": agent.index_version,
            "index_path": str(agent.index_path),
        },
        "test_a_exact_training_replay": test_a,
        "test_b_context_builder_replay": test_b,
        "test_c_full_runtime": {
            "sufficient": sufficient_c,
            "insufficient": insufficient_c,
        },
        "summary": {
            "test_a_passed": sum(item["passed"] for item in test_a.values()),
            "test_a_total": len(test_a),
            "test_b_passed": sum(item["passed"] for item in test_b.values()),
            "test_b_total": len(test_b),
            "test_b_messages_equal": sum(
                item["message_comparison"]["equal"]
                for item in test_b.values()
            ),
            "test_c_sufficient_passed": sum(
                item["passed"] for item in sufficient_c.values()
            ),
            "test_c_sufficient_total": len(sufficient_c),
            "test_c_insufficient_passed": sum(
                item["passed"] for item in insufficient_c.values()
            ),
            "test_c_insufficient_total": len(insufficient_c),
            "systemic_sufficient_refusal_resolved": all(
                item["passed"] for item in sufficient_c.values()
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
