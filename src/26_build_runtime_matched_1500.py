"""Build a resumable Runtime-matched version of the frozen 1500 dataset."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time
from typing import Any

from evidence_cleaning import clean_evidence_preview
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
SOURCE_DIR = PROJECT_ROOT / "data" / "sft" / "evidence_first_1500"
OUTPUT_DIR = PROJECT_ROOT / "data" / "sft" / "runtime_matched_1500"
METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "knowledge"
    / "processed"
    / "v3_100papers"
    / "fl_papers_v3_100papers_metadata.jsonl"
)
SPLITS = ("train", "val", "test")
TOP_K = 3

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*|[\u4e00-\u9fff]")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "their",
    "this", "to", "under", "using", "what", "when", "which", "with",
    "evidence", "federated", "learning", "model", "method", "paper",
    "证", "据", "如", "何", "什", "么", "的", "了", "中", "在", "与",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--model_name", default=MODEL_NAME)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--checkpoint_every", type=int, default=25)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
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
    replace_with_retry(temporary, path)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    replace_with_retry(temporary, path)


def replace_with_retry(source: Path, target: Path) -> None:
    for attempt in range(6):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.25 * (attempt + 1))


def content_tokens(text: str) -> set[str]:
    return {
        token.lower()
        for token in TOKEN_PATTERN.findall(text)
        if token.lower() not in STOPWORDS and (len(token) > 1 or ord(token) > 127)
    }


def support_scores(
    answer: str,
    original_text: str,
    candidate_text: str,
) -> dict[str, float]:
    answer_tokens = content_tokens(answer)
    original_tokens = content_tokens(original_text)
    candidate_tokens = content_tokens(candidate_text)
    answer_recall = (
        len(answer_tokens & candidate_tokens) / len(answer_tokens)
        if answer_tokens else 0.0
    )
    union = original_tokens | candidate_tokens
    evidence_jaccard = (
        len(original_tokens & candidate_tokens) / len(union) if union else 0.0
    )
    return {
        "answer_token_recall": answer_recall,
        "original_candidate_jaccard": evidence_jaccard,
    }


def is_same_paper_support(
    source: dict[str, Any],
    candidate: dict[str, Any],
) -> tuple[bool, dict[str, float]]:
    scores = support_scores(
        source["answer"],
        source["evidence"][0]["text"],
        candidate["text"],
    )
    supported = (
        scores["answer_token_recall"] >= 0.60
        or (
            scores["answer_token_recall"] >= 0.35
            and scores["original_candidate_jaccard"] >= 0.25
        )
    )
    return supported, scores


def trace_evidence(item: dict[str, Any], rank: int) -> dict[str, Any]:
    return {
        "chunk_id": item["chunk_id"],
        "paper_id": item["paper_id"],
        "title": item["title"],
        "page": item["page"],
        "text": item["text"],
        "source_file": item["source_file"],
        "rank": rank,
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


def validate_runtime_metadata(
    results: list[dict[str, Any]],
    metadata_by_chunk: dict[str, dict[str, Any]],
) -> None:
    if not results or len(results) > TOP_K:
        raise RuntimeError(
            f"Retriever returned an invalid result count: {len(results)}"
        )
    for item in results:
        stored = metadata_by_chunk.get(item["chunk_id"])
        if stored is None:
            raise RuntimeError(f"Unknown V3 chunk_id: {item['chunk_id']}")
        for key in ("paper_id", "title", "page", "source_file"):
            if item.get(key) != stored.get(key):
                raise RuntimeError(
                    f"V3 metadata mismatch for {item['chunk_id']} field {key}"
                )
        if item["text"] != clean_evidence_preview(stored["text"]):
            raise RuntimeError(f"V3 text mismatch for {item['chunk_id']}")


def locate_support(
    source: dict[str, Any],
    results: list[dict[str, Any]],
) -> tuple[int | None, str, dict[str, float] | None]:
    expected_chunk = source["evidence"][0]["chunk_id"]
    for rank, item in enumerate(results, start=1):
        if item["chunk_id"] == expected_chunk:
            return rank, "exact_chunk", None
    for rank, item in enumerate(results, start=1):
        if item["paper_id"] != source["source_paper_id"]:
            continue
        supported, scores = is_same_paper_support(source, item)
        if supported:
            return rank, "same_paper_support", scores
    return None, "not_supported", None


def rejection(
    source: dict[str, Any],
    reason: str,
    runtime_evidence: list[dict[str, Any]],
    **details: Any,
) -> dict[str, Any]:
    return {
        "id": f"RTM-REJECT-{source['id']}",
        "original_id": source["id"],
        "split": source["split"],
        "category": source["category"],
        "question": source["question"],
        "evidence_status": source["evidence_status"],
        "reason": reason,
        "runtime_evidence": runtime_evidence,
        **details,
    }


def aligned_record(
    source: dict[str, Any],
    runtime_evidence: list[dict[str, Any]],
    context: str,
    support_rank: int | None,
    support_match_type: str,
    support_diagnostics: dict[str, float] | None,
) -> dict[str, Any]:
    route = route_question(source["question"])
    return {
        "id": f"RTM-{source['id']}",
        "original_id": source["id"],
        "split": source["split"],
        "category": source["category"],
        "question": source["question"],
        "question_type": source.get("question_type"),
        "evidence_status": source["evidence_status"],
        "original_evidence": source["evidence"],
        "runtime_evidence": runtime_evidence,
        "evidence": runtime_evidence,
        "support_rank": support_rank,
        "support_match_type": support_match_type,
        "support_diagnostics": support_diagnostics,
        "runtime_context": context,
        "answer": source["answer"],
        "route": route,
        "messages": build_messages(source["question"], route, context, source["answer"]),
        "source_paper_id": source["source_paper_id"],
        "original_answer_unchanged": True,
        "retriever_version": "v3_1",
        "context_origin": "live_retriever_v3_1_top3",
    }


def split_stats(
    split: str,
    original: list[dict[str, Any]],
    aligned: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
) -> dict[str, Any]:
    sufficient_aligned = [x for x in aligned if x["evidence_status"] == "sufficient"]
    sufficient_rejected = [x for x in rejected if x["evidence_status"] == "sufficient"]
    rank_counts = Counter(x["support_rank"] for x in sufficient_aligned)
    match_counts = Counter(x["support_match_type"] for x in sufficient_aligned)
    rejection_counts = Counter(x["reason"] for x in rejected)
    return {
        "split": split,
        "original": len(original),
        "successfully_aligned": len(aligned),
        "rejected": len(rejected),
        "aligned_status": dict(Counter(x["evidence_status"] for x in aligned)),
        "rejected_status": dict(Counter(x["evidence_status"] for x in rejected)),
        "supporting_top1": rank_counts[1],
        "supporting_top2": rank_counts[2],
        "supporting_top3": rank_counts[3],
        "supporting_top3_total": sum(rank_counts.values()),
        "same_paper_support": match_counts["same_paper_support"],
        "no_support": sum(x["reason"] == "no_runtime_support" for x in sufficient_rejected),
        "rejection_reasons": dict(sorted(rejection_counts.items())),
    }


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sources_by_split = {
        split: read_jsonl(args.source_dir / f"{split}.jsonl") for split in SPLITS
    }
    all_sources = [row for split in SPLITS for row in sources_by_split[split]]
    source_by_id = {row["id"]: row for row in all_sources}
    metadata = read_jsonl(METADATA_PATH)
    metadata_by_chunk = {row["chunk_id"]: row for row in metadata}

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        resolve_model_source(args.model_name, local_files_only=True),
        local_files_only=True,
    )
    agent = FLResearchAgent(load_generator=False, retriever_version="v3_1")

    checkpoint_aligned_path = args.output_dir / "alignment_checkpoint.jsonl"
    checkpoint_rejected_path = args.output_dir / "rejected_checkpoint.jsonl"
    aligned = read_jsonl(checkpoint_aligned_path)
    rejected = read_jsonl(checkpoint_rejected_path)
    completed = {row["original_id"] for row in aligned + rejected}
    processed_since_checkpoint = 0

    for split in SPLITS:
        for source in sources_by_split[split]:
            if source["id"] in completed:
                continue
            results = agent.retrieve(source["question"], top_k=TOP_K)
            validate_runtime_metadata(results, metadata_by_chunk)
            runtime_evidence = [
                trace_evidence(item, rank)
                for rank, item in enumerate(results, start=1)
            ]
            context = agent.build_context(results)
            support_rank: int | None = None
            support_match_type = "not_supported"
            support_diagnostics = None

            if len(results) != TOP_K:
                rejected.append(rejection(
                    source,
                    "runtime_fewer_than_top3",
                    runtime_evidence,
                    retrieved_count=len(results),
                ))

            if (
                not (rejected and rejected[-1]["original_id"] == source["id"])
                and source["evidence_status"] == "sufficient"
            ):
                support_rank, support_match_type, support_diagnostics = locate_support(
                    source, results
                )
                if support_rank is None:
                    rejected.append(rejection(
                        source,
                        "no_runtime_support",
                        runtime_evidence,
                        support_rank=None,
                        support_match_type="not_supported",
                    ))
                elif agent.evaluate_evidence_status(source["question"], results) != "sufficient":
                    rejected.append(rejection(
                        source,
                        "runtime_gate_insufficient",
                        runtime_evidence,
                        support_rank=support_rank,
                        support_match_type=support_match_type,
                    ))
            elif not (rejected and rejected[-1]["original_id"] == source["id"]):
                target = source_by_id.get(source.get("derived_from_id", ""))
                if target is None:
                    rejected.append(rejection(
                        source,
                        "missing_sufficient_pair",
                        runtime_evidence,
                    ))
                else:
                    answer_rank, answer_match, answer_diagnostics = locate_support(
                        target, results
                    )
                    if answer_rank is not None:
                        rejected.append(rejection(
                            source,
                            "runtime_answerable",
                            runtime_evidence,
                            support_rank=answer_rank,
                            support_match_type=answer_match,
                            support_diagnostics=answer_diagnostics,
                        ))

            was_rejected = bool(rejected and rejected[-1]["original_id"] == source["id"])
            if not was_rejected:
                candidate = aligned_record(
                    source,
                    runtime_evidence,
                    context,
                    support_rank,
                    support_match_type,
                    support_diagnostics,
                )
                token_count = len(apply_chat_template_ids(
                    tokenizer, candidate["messages"], add_generation_prompt=False
                ))
                candidate["token_count"] = token_count
                candidate["training_max_length_eligible"] = (
                    token_count <= args.max_length
                )
                if token_count > args.max_length and split == "train":
                    rejected.append(rejection(
                        source,
                        "over_max_length",
                        runtime_evidence,
                        token_count=token_count,
                        max_length=args.max_length,
                        support_rank=support_rank,
                        support_match_type=support_match_type,
                    ))
                else:
                    aligned.append(candidate)

            completed.add(source["id"])
            processed_since_checkpoint += 1
            if processed_since_checkpoint >= args.checkpoint_every:
                atomic_write_jsonl(checkpoint_aligned_path, aligned)
                atomic_write_jsonl(checkpoint_rejected_path, rejected)
                print(json.dumps({
                    "completed": len(completed),
                    "aligned": len(aligned),
                    "rejected": len(rejected),
                }))
                processed_since_checkpoint = 0

    atomic_write_jsonl(checkpoint_aligned_path, aligned)
    atomic_write_jsonl(checkpoint_rejected_path, rejected)
    for split in SPLITS:
        atomic_write_jsonl(
            args.output_dir / f"{split}.jsonl",
            [row for row in aligned if row["split"] == split],
        )
    atomic_write_jsonl(args.output_dir / "rejected.jsonl", rejected)

    paper_sets = {
        split: {
            row["source_paper_id"]
            for row in aligned
            if row["split"] == split
        }
        for split in SPLITS
    }
    overlaps = {
        "train_val": sorted(paper_sets["train"] & paper_sets["val"]),
        "train_test": sorted(paper_sets["train"] & paper_sets["test"]),
        "val_test": sorted(paper_sets["val"] & paper_sets["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Paper-level leakage detected: {overlaps}")

    stats = {
        "source_dir": str(args.source_dir.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "retriever_class": type(agent.retriever).__name__,
        "retriever_version": agent.retriever_version,
        "index_version": agent.index_version,
        "top_k": TOP_K,
        "max_length": args.max_length,
        "max_length_policy": (
            "Train rejects records over max_length; Val/Test retain them for "
            "full-generation evaluation and mark training eligibility false."
        ),
        "splits": {},
        "overall": {
            "original": len(all_sources),
            "successfully_aligned": len(aligned),
            "rejected": len(rejected),
            "aligned_status": dict(Counter(x["evidence_status"] for x in aligned)),
            "rejection_reasons": dict(sorted(Counter(
                x["reason"] for x in rejected
            ).items())),
            "token_lengths": length_statistics([x["token_count"] for x in aligned]),
        },
        "paper_level_leakage": any(overlaps.values()),
        "paper_overlap": overlaps,
        "metadata_traceability_errors": 0,
        "original_dataset_modified": False,
        "answers_modified": False,
    }
    for split in SPLITS:
        stats["splits"][split] = split_stats(
            split,
            sources_by_split[split],
            [x for x in aligned if x["split"] == split],
            [x for x in rejected if x["split"] == split],
        )
    atomic_write_json(args.output_dir / "runtime_alignment_stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
