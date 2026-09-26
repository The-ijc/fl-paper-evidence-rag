"""Build a 32/8 runtime-shaped alignment set without changing the 1500 set."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any

from rag_agent import FLResearchAgent, route_question
from sft_pipeline import (
    MODEL_NAME,
    apply_chat_template_ids,
    build_system_prompt,
    build_user_prompt,
    length_statistics,
    resolve_model_source,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_TRAIN = (
    PROJECT_ROOT / "data" / "sft" / "evidence_first_1500" / "train.jsonl"
)
OUTPUT_DIR = PROJECT_ROOT / "data" / "sft" / "runtime_matched_tiny"
SEED = 20260925
SUFFICIENT_COUNT = 32
INSUFFICIENT_COUNT = 8
TOP_K = 3
METHOD_PATTERN = re.compile(
    r"\b(?:Fed(?!erat(?:ed|ion))[A-Za-z0-9+_-]{2,}|SCAFFOLD|MOON|Ditto|"
    r"Mime|Oort|LEAF|Flower|SecureBoost)\b",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_train", type=Path, default=SOURCE_TRAIN)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--model_name", default=MODEL_NAME)
    parser.add_argument(
        "--local_files_only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def trace_evidence(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": item["chunk_id"],
        "paper_id": item["paper_id"],
        "title": item["title"],
        "page": item["page"],
        "text": item["text"],
        "source_file": item["source_file"],
        "score": float(item.get("score", 0.0)),
        "selection_reason": item.get("selection_reason", "hybrid_rank"),
    }


def build_messages(
    question: str,
    route: str,
    context: str,
    answer: str,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": build_system_prompt(route)},
        {"role": "user", "content": build_user_prompt(question, context)},
        {"role": "assistant", "content": answer},
    ]


def make_sufficient(
    source: dict[str, Any],
    results: list[dict[str, Any]],
    context: str,
    support_rank: int,
) -> dict[str, Any]:
    route = route_question(source["question"])
    return {
        "id": f"RTM-S-{source['id']}",
        "split": "train",
        "category": source["category"],
        "question": source["question"],
        "evidence_status": "sufficient",
        "evidence": [trace_evidence(item) for item in results],
        "answer": source["answer"],
        "route": route,
        "messages": build_messages(
            source["question"], route, context, source["answer"]
        ),
        "source_type": "runtime_matched_from_existing_sufficient",
        "original_sample_id": source["id"],
        "original_answer_unchanged": True,
        "supporting_chunk_id": source["evidence"][0]["chunk_id"],
        "supporting_chunk_rank": support_rank,
        "context_origin": "live_retriever_v3_1_top3",
    }


def explicit_methods(text: str) -> set[str]:
    return {match.casefold() for match in METHOD_PATTERN.findall(text)}


def negative_context(
    agent: FLResearchAgent,
    source: dict[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    blocked_paper = source["source_paper_id"]
    blocked_methods = explicit_methods(source["question"])
    live = agent.retrieve(source["question"], top_k=20)

    first = {
        **source["evidence"][0],
        "score": float(live[0]["score"]) if live else 0.02,
        "selection_reason": "hybrid_rank",
    }
    selected = [first]
    selected_chunks = {first["chunk_id"]}
    for item in live:
        if len(selected) >= TOP_K:
            break
        if item["chunk_id"] in selected_chunks:
            continue
        if item["paper_id"] == blocked_paper:
            continue
        item_text = " ".join([
            item.get("paper_id", ""),
            item.get("title", ""),
            item.get("text", ""),
        ]).casefold()
        if blocked_methods and any(method in item_text for method in blocked_methods):
            continue
        selected.append(item)
        selected_chunks.add(item["chunk_id"])
    if len(selected) != TOP_K:
        raise ValueError(f"Could not build safe negative Top-{TOP_K} for {source['id']}")
    return selected, agent.build_context(selected)


def make_insufficient(
    source: dict[str, Any],
    results: list[dict[str, Any]],
    context: str,
) -> dict[str, Any]:
    route = route_question(source["question"])
    return {
        "id": f"RTM-I-{source['id']}",
        "split": "train",
        "category": source["category"],
        "question": source["question"],
        "evidence_status": "insufficient",
        "evidence": [trace_evidence(item) for item in results],
        "answer": source["answer"],
        "route": route,
        "messages": build_messages(
            source["question"], route, context, source["answer"]
        ),
        "source_type": "runtime_matched_from_existing_insufficient",
        "original_sample_id": source["id"],
        "original_answer_unchanged": True,
        "blocked_supporting_paper": source["source_paper_id"],
        "context_origin": "v3_1_runtime_serialized_negative_top3",
    }


def select_sufficient(
    agent: FLResearchAgent,
    rows: list[dict[str, Any]],
    seed: int,
) -> list[dict[str, Any]]:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["evidence_status"] == "sufficient":
            by_category[row["category"]].append(row)
    for category, candidates in by_category.items():
        candidates.sort(
            key=lambda row: stable_int(f"{seed}|sufficient|{category}|{row['id']}")
        )

    selected: list[dict[str, Any]] = []
    positions: Counter[str] = Counter()
    categories = sorted(by_category)
    while len(selected) < SUFFICIENT_COUNT:
        made_progress = False
        for category in categories:
            candidates = by_category[category]
            while positions[category] < len(candidates):
                source = candidates[positions[category]]
                positions[category] += 1
                results = agent.retrieve(source["question"], top_k=TOP_K)
                if agent.evaluate_evidence_status(source["question"], results) != "sufficient":
                    continue
                support_id = source["evidence"][0]["chunk_id"]
                support_rank = next(
                    (
                        rank for rank, item in enumerate(results, start=1)
                        if item["chunk_id"] == support_id
                    ),
                    None,
                )
                if support_rank is None:
                    continue
                selected.append(make_sufficient(
                    source,
                    results,
                    agent.build_context(results),
                    support_rank,
                ))
                made_progress = True
                break
            if len(selected) >= SUFFICIENT_COUNT:
                break
        if not made_progress:
            raise ValueError("Could not select 32 runtime-supported samples")
    return selected


def select_insufficient(
    agent: FLResearchAgent,
    rows: list[dict[str, Any]],
    seed: int,
) -> list[dict[str, Any]]:
    candidates = [
        row for row in rows if row["evidence_status"] == "insufficient"
    ]
    candidates.sort(
        key=lambda row: stable_int(f"{seed}|insufficient|{row['id']}")
    )
    selected: list[dict[str, Any]] = []
    seen_categories: set[str] = set()
    ordered = sorted(
        candidates,
        key=lambda row: (
            row["category"] in seen_categories,
            stable_int(f"{seed}|negative-order|{row['id']}"),
        ),
    )
    for source in ordered:
        if source["category"] in seen_categories and len(seen_categories) < INSUFFICIENT_COUNT:
            continue
        try:
            results, context = negative_context(agent, source)
        except ValueError:
            continue
        selected.append(make_insufficient(source, results, context))
        seen_categories.add(source["category"])
        if len(selected) == INSUFFICIENT_COUNT:
            break
    if len(selected) != INSUFFICIENT_COUNT:
        raise ValueError(f"Selected only {len(selected)} insufficient rows")
    return selected


def main() -> int:
    args = parse_args()
    source_rows = read_jsonl(args.source_train)
    agent = FLResearchAgent(load_generator=False, retriever_version="v3_1")
    sufficient = select_sufficient(agent, source_rows, args.seed)
    insufficient = select_insufficient(agent, source_rows, args.seed)
    rows = sufficient + insufficient
    random.Random(args.seed).shuffle(rows)

    if Counter(row["evidence_status"] for row in rows) != Counter({
        "sufficient": SUFFICIENT_COUNT,
        "insufficient": INSUFFICIENT_COUNT,
    }):
        raise ValueError("Runtime-matched status quotas are incorrect")
    if any(len(row["evidence"]) != TOP_K for row in rows):
        raise ValueError("Every runtime-matched row must contain Top-3 evidence")
    if any(
        row["evidence_status"] == "sufficient"
        and row["supporting_chunk_rank"] not in (1, 2, 3)
        for row in rows
    ):
        raise ValueError("A sufficient row is missing its support chunk")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(args.output_dir / "train.jsonl", rows)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        resolve_model_source(args.model_name, args.local_files_only),
        local_files_only=args.local_files_only,
    )
    lengths = [
        len(apply_chat_template_ids(
            tokenizer, row["messages"], add_generation_prompt=False
        ))
        for row in rows
    ]
    max_length = next(
        (threshold for threshold in (1024, 1536, 2048) if max(lengths) <= threshold),
        int((max(lengths) + 127) // 128 * 128),
    )
    stats = {
        "total": len(rows),
        "status_counts": dict(Counter(
            row["evidence_status"] for row in rows
        )),
        "category_counts": dict(sorted(Counter(
            row["category"] for row in rows
        ).items())),
        "evidence_chunks_per_sample": TOP_K,
        "supporting_chunk_ranks": dict(sorted(Counter(
            row["supporting_chunk_rank"]
            for row in sufficient
        ).items())),
        "token_lengths": length_statistics(lengths),
        "selected_max_length": max_length,
        "source_train": str(args.source_train),
        "retriever_class": type(agent.retriever).__name__,
        "index_version": agent.index_version,
        "original_dataset_modified": False,
        "answers_modified": False,
        "notes": [
            "Sufficient contexts are unmodified live RetrieverV31 Top-3 results.",
            "Insufficient contexts preserve the original negative evidence and add two V3.1 candidates after excluding the supporting paper and explicit method overlap.",
        ],
    }
    atomic_write_json(args.output_dir / "dataset_stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
