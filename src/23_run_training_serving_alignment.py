"""Run exact-message, ContextBuilder, and full-RAG alignment diagnostics."""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
from statistics import mean
from typing import Any

from context_builder import ContextBuilder
from rag_agent import FLResearchAgent


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_ROOT / "data" / "sft" / "evidence_first_1500" / "train.jsonl"
DEFAULT_ADAPTER = PROJECT_ROOT / "adapters" / "sft_tiny_overfit_1500"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "training_serving_alignment_baseline.json"
SUFFICIENT_ID = "EF-TRAIN-CX-3f9aab24eef8"
INSUFFICIENT_ID = "EF-TRAIN-NEG-2ed8a9df4bb7"
UNSUPPORTED_QUERY = (
    "FedAvg 在生产系统中的 secure aggregation 密钥交换协议细节是什么？"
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
    parser.add_argument("--sufficient_id", default=SUFFICIENT_ID)
    parser.add_argument("--insufficient_id", default=INSUFFICIENT_ID)
    parser.add_argument("--top_k", type=int, default=3)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def is_refusal(answer: str) -> bool:
    return any(marker in answer for marker in REFUSAL_MARKERS)


def evidence_as_retrieval_rows(sample: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            **item,
            "score": 1.0,
            "selection_reason": "sft_real_evidence",
        }
        for item in sample["evidence"]
    ]


def message_diff(
    training_messages: list[dict[str, str]],
    runtime_messages: list[dict[str, str]],
) -> dict[str, Any]:
    training_system = training_messages[0]["content"]
    training_user = training_messages[1]["content"]
    runtime_system = runtime_messages[0]["content"]
    runtime_user = runtime_messages[1]["content"]
    return {
        "system_equal": training_system == runtime_system,
        "user_equal": training_user == runtime_user,
        "system_diff": list(difflib.unified_diff(
            training_system.splitlines(),
            runtime_system.splitlines(),
            fromfile="training_system",
            tofile="runtime_system",
            lineterm="",
        )),
        "user_diff": list(difflib.unified_diff(
            training_user.splitlines(),
            runtime_user.splitlines(),
            fromfile="training_user",
            tofile="runtime_user",
            lineterm="",
        )),
    }


def replay(
    backend: Any,
    sample: dict[str, Any],
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    answer = backend.generate_from_messages(messages, max_new_tokens=220)
    trace = backend.input_trace(messages, max_new_tokens=220)
    expected_refusal = sample["evidence_status"] == "insufficient"
    actual_refusal = is_refusal(answer)
    return {
        "sample_id": sample["id"],
        "evidence_status": sample["evidence_status"],
        "expected_answer": sample["answer"],
        "generated_answer": answer,
        "expected_refusal": expected_refusal,
        "actual_refusal": actual_refusal,
        "passed": actual_refusal == expected_refusal,
        "input_token_count": trace["input_token_count"],
        "system_message": trace["system_message"],
        "user_message": trace["user_message"],
        "generation": trace["generation"],
        "model": trace["model"],
    }


def compact_full_runtime(
    result: dict[str, Any],
    expected_chunk_id: str | None,
    expected_refusal: bool | None,
) -> dict[str, Any]:
    answer_refusal = is_refusal(result["answer"])
    expected_rank = None
    if expected_chunk_id is not None:
        expected_rank = next(
            (
                rank for rank, item in enumerate(result["sources"], start=1)
                if item.get("chunk_id") == expected_chunk_id
            ),
            None,
        )
    gate_refusal = result["evidence_status"] == "insufficient"
    if gate_refusal:
        refusal_origin = "agent_gate"
    elif answer_refusal:
        refusal_origin = "llm_generated"
    else:
        refusal_origin = None
    passed = None
    if expected_refusal is not None:
        passed = answer_refusal == expected_refusal
    return {
        "question": result["question"],
        "evidence_status": result["evidence_status"],
        "answer": result["answer"],
        "answer_is_refusal": answer_refusal,
        "refusal_origin": refusal_origin,
        "expected_refusal": expected_refusal,
        "passed": passed,
        "expected_chunk_id": expected_chunk_id,
        "expected_chunk_rank": expected_rank,
        "runtime_evidence_chunk_count": len(result["sources"]),
        "trace": result["trace"],
    }


def main() -> int:
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("--top_k must be positive")
    rows = load_jsonl(TRAIN_PATH)
    by_id = {row["id"]: row for row in rows}
    sufficient = by_id[args.sufficient_id]
    insufficient = by_id[args.insufficient_id]
    if sufficient["evidence_status"] != "sufficient":
        raise ValueError("Selected sufficient sample has the wrong status")
    if insufficient["evidence_status"] != "insufficient":
        raise ValueError("Selected insufficient sample has the wrong status")

    agent = FLResearchAgent(
        retriever_version="v3_1",
        adapter_path=args.adapter_path,
    )
    if agent.generator is None:
        raise RuntimeError("Generator did not load")
    backend = agent.generator

    test_a = {
        "sufficient": replay(
            backend, sufficient, sufficient["messages"][:-1]
        ),
        "insufficient": replay(
            backend, insufficient, insufficient["messages"][:-1]
        ),
    }

    builder = ContextBuilder()
    sufficient_context = builder.build(
        evidence_as_retrieval_rows(sufficient)
    )
    insufficient_context = builder.build(
        evidence_as_retrieval_rows(insufficient)
    )
    sufficient_messages = backend.build_messages(
        sufficient["question"], sufficient["route"], sufficient_context
    )
    insufficient_messages = backend.build_messages(
        insufficient["question"],
        insufficient["route"],
        insufficient_context,
    )
    test_b = {
        "sufficient": replay(
            backend, sufficient, sufficient_messages
        ),
        "insufficient": replay(
            backend, insufficient, insufficient_messages
        ),
        "sufficient_message_diff": message_diff(
            sufficient["messages"][:-1], sufficient_messages
        ),
        "insufficient_message_diff": message_diff(
            insufficient["messages"][:-1], insufficient_messages
        ),
    }

    sufficient_runtime = agent.ask(
        sufficient["question"],
        top_k=args.top_k,
        include_trace=True,
    )
    contextual_insufficient_runtime = agent.ask(
        insufficient["question"],
        top_k=args.top_k,
        include_trace=True,
    )
    unsupported_runtime = agent.ask(
        UNSUPPORTED_QUERY,
        top_k=args.top_k,
        include_trace=True,
    )
    test_c = {
        "sufficient": compact_full_runtime(
            sufficient_runtime,
            sufficient["evidence"][0]["chunk_id"],
            expected_refusal=False,
        ),
        "contextual_insufficient_training_question": compact_full_runtime(
            contextual_insufficient_runtime,
            insufficient["evidence"][0]["chunk_id"],
            expected_refusal=None,
        ),
        "unsupported_query": compact_full_runtime(
            unsupported_runtime,
            expected_chunk_id=None,
            expected_refusal=True,
        ),
    }

    report = {
        "adapter_path": str(args.adapter_path.resolve()),
        "retriever": {
            "requested_version": "v3_1",
            "class": type(agent.retriever).__name__,
            "index_version": agent.index_version,
            "index_path": str(agent.index_path),
        },
        "selected_samples": {
            "sufficient": sufficient["id"],
            "insufficient": insufficient["id"],
        },
        "test_a_exact_training_replay": test_a,
        "test_b_context_builder_replay": test_b,
        "test_c_full_runtime": test_c,
        "distribution": {
            "training_average_evidence_chunks_per_sample": mean(
                len(row["evidence"]) for row in rows
            ),
            "selected_training_sufficient_chunks": len(
                sufficient["evidence"]
            ),
            "selected_training_insufficient_chunks": len(
                insufficient["evidence"]
            ),
            "runtime_top_k": args.top_k,
            "runtime_sufficient_chunks": len(sufficient_runtime["sources"]),
            "runtime_contextual_insufficient_chunks": len(
                contextual_insufficient_runtime["sources"]
            ),
        },
        "context_distribution_mismatch_confirmed": (
            test_a["sufficient"]["passed"]
            and test_b["sufficient"]["passed"]
            and not test_c["sufficient"]["passed"]
        ),
        "notes": [
            "An insufficient dataset label is conditional on the supplied negative evidence.",
            "The same question can become sufficient when live retrieval returns supporting evidence.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "test_a": {
            key: value["passed"] for key, value in test_a.items()
        },
        "test_b": {
            "sufficient": test_b["sufficient"]["passed"],
            "insufficient": test_b["insufficient"]["passed"],
            "sufficient_messages_equal": (
                test_b["sufficient_message_diff"]["system_equal"]
                and test_b["sufficient_message_diff"]["user_equal"]
            ),
        },
        "test_c": {
            "sufficient": test_c["sufficient"]["passed"],
            "sufficient_refusal_origin": test_c["sufficient"]["refusal_origin"],
            "supporting_chunk_rank": test_c["sufficient"]["expected_chunk_rank"],
            "unsupported": test_c["unsupported_query"]["passed"],
        },
        "context_distribution_mismatch_confirmed": report[
            "context_distribution_mismatch_confirmed"
        ],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
