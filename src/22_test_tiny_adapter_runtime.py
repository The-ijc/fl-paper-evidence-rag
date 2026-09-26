"""Run the tiny adapter through FLResearchAgent with frozen Retriever V3.1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import rag_agent as rag_agent_module
from rag_agent import FLResearchAgent
from retriever_v3_1 import RetrieverV31


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ADAPTER = PROJECT_ROOT / "adapters" / "sft_tiny_overfit_1500"
TRAIN_PATH = PROJECT_ROOT / "data" / "sft" / "evidence_first_1500" / "train.jsonl"
TINY_SUFFICIENT_ID = "EF-TRAIN-CX-2c2070be2b1a"
REFUSAL_MARKERS = (
    "无法可靠回答",
    "无法提供",
    "证据不足",
    "没有检索到足以支持",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter_path", type=Path, default=DEFAULT_ADAPTER)
    return parser.parse_args()


def compact_result(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "question": result["question"],
        "route": result["route"],
        "evidence_status": result["evidence_status"],
        "answer": result["answer"],
        "index_version": result["index_version"],
        "index_path": result["index_path"],
        "sources": [
            {
                "rank": rank,
                "chunk_id": source.get("chunk_id"),
                "paper_id": source.get("paper_id"),
                "title": source.get("title"),
                "page": source.get("page"),
                "selection_reason": source.get("selection_reason"),
                "score": source.get("score"),
            }
            for rank, source in enumerate(result["sources"], start=1)
        ],
    }


def main() -> int:
    args = parse_args()
    original_retriever = rag_agent_module.Retriever
    try:
        # Constructor injection only: no frozen retriever/runtime file is edited.
        rag_agent_module.Retriever = RetrieverV31
        agent = FLResearchAgent(adapter_path=args.adapter_path)
    finally:
        rag_agent_module.Retriever = original_retriever

    if not isinstance(agent.retriever, RetrieverV31):
        raise RuntimeError("FLResearchAgent did not receive RetrieverV31")
    if agent.index_version != "v3_1_hybrid":
        raise RuntimeError(
            f"Unexpected active index version: {agent.index_version}"
        )
    if agent.generator is None:
        raise RuntimeError("Generator backend was not loaded")

    training_rows = [
        json.loads(line)
        for line in TRAIN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sufficient_sample = next(
        row for row in training_rows if row["id"] == TINY_SUFFICIENT_ID
    )
    sufficient = agent.ask(sufficient_sample["question"], top_k=1)
    insufficient = agent.ask(
        "FedAvg 在生产系统中的 secure aggregation 密钥交换协议细节是什么？",
        top_k=3,
    )
    sufficient_success = (
        sufficient["evidence_status"] == "sufficient"
        and bool(sufficient["answer"].strip())
        and not any(
            marker in sufficient["answer"] for marker in REFUSAL_MARKERS
        )
    )
    insufficient_success = (
        insufficient["evidence_status"] == "insufficient"
        and any(
            marker in insufficient["answer"] for marker in REFUSAL_MARKERS
        )
    )
    expected_chunk_id = sufficient_sample["evidence"][0]["chunk_id"]
    expected_chunk_rank = next(
        (
            rank
            for rank, source in enumerate(sufficient["sources"], start=1)
            if source.get("chunk_id") == expected_chunk_id
        ),
        None,
    )

    report = {
        "runtime_load_success": True,
        "agent_class": type(agent).__name__,
        "retriever_class": type(agent.retriever).__name__,
        "retriever_profile": agent.retriever.profile,
        "index_version": agent.index_version,
        "index_path": str(agent.index_path),
        "generator": agent.generator.get_model_info(),
        "adapter_model_class": type(agent.model).__name__,
        "sufficient_test_success": sufficient_success,
        "insufficient_test_success": insufficient_success,
        "sufficient_expected_chunk_id": expected_chunk_id,
        "sufficient_expected_chunk_rank": expected_chunk_rank,
        "sufficient": compact_result(sufficient),
        "insufficient": compact_result(insufficient),
        "note": (
            "RetrieverV31 was injected for this smoke test because the frozen "
            "FLResearchAgent default still imports the legacy Retriever. The "
            "sufficient test is false when generation returns a refusal even "
            "though the evidence gate accepts the query."
        ),
    }
    output_path = args.adapter_path / "runtime_test_report.json"
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
