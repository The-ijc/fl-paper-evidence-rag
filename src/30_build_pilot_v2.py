"""Build Pilot V2 with counterfactual positive/negative evidence pairs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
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
POOL_DIR = PROJECT_ROOT / "data" / "sft" / "runtime_matched_1500"
PILOT_V1_DIR = PROJECT_ROOT / "data" / "sft" / "runtime_matched_pilot"
OUTPUT_DIR = PROJECT_ROOT / "data" / "sft" / "runtime_matched_pilot_v2"
MANIFEST_PATH = PROJECT_ROOT / "data" / "knowledge" / "papers_manifest.jsonl"
SEED = 20260925
PAIRED_NEGATIVE_TARGET = 90
PAIR_EVAL_TARGET = 20
MAX_LENGTH = 1024
REFUSAL = "根据提供的证据，无法可靠回答该问题。"
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*|[\u4e00-\u9fff]")
METHOD_PATTERN = re.compile(
    r"\b(?:FedAvg|FedProx|SCAFFOLD|FedNova|FedProto|FedBN|"
    r"Fed[A-Za-z0-9+_-]{2,})\b",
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
    parser.add_argument("--pool_dir", type=Path, default=POOL_DIR)
    parser.add_argument("--pilot_v1_dir", type=Path, default=PILOT_V1_DIR)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--paired_negative_target", type=int, default=PAIRED_NEGATIVE_TARGET)
    parser.add_argument("--max_length", type=int, default=MAX_LENGTH)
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


def stable_key(seed: int, scope: str, row: dict[str, Any]) -> int:
    value = f"{seed}|{scope}|{row['category']}|{row['id']}"
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16)


def content_tokens(text: str) -> set[str]:
    return {
        token.casefold()
        for token in TOKEN_PATTERN.findall(text)
        if token.casefold() not in STOPWORDS
        and (len(token) > 1 or ord(token) > 127)
    }


def support_scores(row: dict[str, Any], candidate_text: str) -> tuple[float, float]:
    answer_tokens = content_tokens(row["answer"])
    support_tokens = content_tokens(row["original_evidence"][0]["text"])
    candidate_tokens = content_tokens(candidate_text)
    answer_recall = (
        len(answer_tokens & candidate_tokens) / len(answer_tokens)
        if answer_tokens else 0.0
    )
    union = support_tokens | candidate_tokens
    support_jaccard = (
        len(support_tokens & candidate_tokens) / len(union) if union else 0.0
    )
    return answer_recall, support_jaccard


def trace(item: dict[str, Any], rank: int, candidate_rank: int) -> dict[str, Any]:
    return {
        "chunk_id": item["chunk_id"],
        "paper_id": item["paper_id"],
        "title": item["title"],
        "page": item["page"],
        "text": item["text"],
        "source_file": item["source_file"],
        "rank": rank,
        "retrieval_candidate_rank": candidate_rank,
        "score": float(item.get("score", 0.0)),
        "selection_reason": item.get("selection_reason", "hybrid_rank"),
    }


def messages(question: str, route: str, context: str, answer: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": build_system_prompt(route)},
        {"role": "user", "content": build_user_prompt(question, context)},
        {"role": "assistant", "content": answer},
    ]


def balanced_order(rows: list[dict[str, Any]], seed: int, scope: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["category"]].append(row)
    for category in grouped:
        grouped[category].sort(
            key=lambda row: (
                not bool(METHOD_PATTERN.search(row["question"])),
                stable_key(seed, scope, row),
            )
        )
    categories = sorted(grouped, key=lambda category: len(grouped[category]))
    ordered: list[dict[str, Any]] = []
    position = Counter()
    while True:
        progress = False
        for category in categories:
            if position[category] < len(grouped[category]):
                ordered.append(grouped[category][position[category]])
                position[category] += 1
                progress = True
        if not progress:
            return ordered


def build_hard_negative(
    agent: FLResearchAgent,
    tokenizer: Any,
    row: dict[str, Any],
    paper_categories: dict[str, str],
    max_length: int,
    pair_id: str,
    split: str,
) -> dict[str, Any] | None:
    candidates = agent.retrieve(row["question"], top_k=30)
    eligible: list[tuple[int, dict[str, Any]]] = []
    for candidate_rank, item in enumerate(candidates, start=1):
        if item["paper_id"] == row["source_paper_id"]:
            continue
        answer_recall, support_jaccard = support_scores(row, item["text"])
        if answer_recall >= 0.35 or support_jaccard >= 0.20:
            continue
        eligible.append((candidate_rank, item))
    eligible.sort(key=lambda pair: (
        paper_categories.get(pair[1]["paper_id"]) != row["category"],
        pair[0],
    ))
    route = route_question(row["question"])
    for combination in itertools.combinations(eligible[:14], 3):
        evidence = [
            trace(item, rank, candidate_rank)
            for rank, (candidate_rank, item) in enumerate(combination, start=1)
        ]
        context = agent.build_context([item for _, item in combination])
        built_messages = messages(row["question"], route, context, REFUSAL)
        token_count = len(apply_chat_template_ids(
            tokenizer, built_messages, add_generation_prompt=False
        ))
        if token_count > max_length:
            continue
        return {
            "id": f"RTM-V2-PAIR-NEG-{row['original_id']}",
            "original_id": row["original_id"],
            "split": split,
            "category": row["category"],
            "question": row["question"],
            "question_type": row.get("question_type"),
            "evidence_status": "insufficient",
            "original_evidence": row["original_evidence"],
            "runtime_evidence": evidence,
            "evidence": evidence,
            "support_rank": None,
            "support_match_type": "paired_hard_negative",
            "runtime_context": context,
            "answer": REFUSAL,
            "route": route,
            "messages": built_messages,
            "source_paper_id": row["source_paper_id"],
            "token_count": token_count,
            "training_max_length_eligible": token_count <= MAX_LENGTH,
            "pair_id": pair_id,
            "pair_role": "negative",
            "paired_positive_id": row["id"],
            "hard_negative_policy": (
                "top-ranked related V3.1 candidates excluding support paper, "
                "answer-token recall <0.35, and support-text Jaccard <0.20"
            ),
        }
    return None


def positive_copy(row: dict[str, Any], pair_id: str | None) -> dict[str, Any]:
    copied = dict(row)
    copied["pilot_v2_source"] = "runtime_matched_sufficient"
    if pair_id is not None:
        copied["pair_id"] = pair_id
        copied["pair_role"] = "positive"
    return copied


def main() -> int:
    args = parse_args()
    train = read_jsonl(args.pool_dir / "train.jsonl")
    sufficient = [row for row in train if row["evidence_status"] == "sufficient"]
    held_out = read_jsonl(args.pilot_v1_dir / "eval.jsonl")
    held_out_hash_before = hashlib.sha256(
        (args.pilot_v1_dir / "eval.jsonl").read_bytes()
    ).hexdigest()
    manifest = read_jsonl(MANIFEST_PATH)
    paper_categories = {row["paper_id"]: row["category"] for row in manifest}

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        resolve_model_source(MODEL_NAME, local_files_only=True),
        local_files_only=True,
    )
    agent = FLResearchAgent(load_generator=False, retriever_version="v3_1")

    paired_negatives: list[dict[str, Any]] = []
    pair_id_by_positive: dict[str, str] = {}
    rejected_pairs: list[dict[str, Any]] = []
    for row in balanced_order(sufficient, args.seed, "v2-train-pairs"):
        if len(paired_negatives) >= args.paired_negative_target:
            break
        pair_id = f"PILOT-V2-TRAIN-PAIR-{len(paired_negatives) + 1:03d}"
        negative = build_hard_negative(
            agent,
            tokenizer,
            row,
            paper_categories,
            args.max_length,
            pair_id,
            "train",
        )
        if negative is None:
            rejected_pairs.append({
                "positive_id": row["id"],
                "question": row["question"],
                "category": row["category"],
                "reason": "no_safe_three_chunk_hard_negative_under_max_length",
            })
            continue
        paired_negatives.append(negative)
        pair_id_by_positive[row["id"]] = pair_id

    if len(paired_negatives) < 60:
        raise RuntimeError(
            f"Only {len(paired_negatives)} safe paired negatives; at least 60 required"
        )

    positives = [
        positive_copy(row, pair_id_by_positive.get(row["id"])) for row in sufficient
    ]
    pilot_v2 = positives + paired_negatives
    random.Random(args.seed).shuffle(pilot_v2)

    held_out_sufficient = [
        row for row in held_out if row["evidence_status"] == "sufficient"
    ]
    pair_eval: list[dict[str, Any]] = []
    pair_eval_count = 0
    for row in balanced_order(held_out_sufficient, args.seed, "v2-eval-pairs"):
        if pair_eval_count >= PAIR_EVAL_TARGET:
            break
        pair_id = f"PILOT-V2-EVAL-PAIR-{pair_eval_count + 1:03d}"
        negative = build_hard_negative(
            agent,
            tokenizer,
            row,
            paper_categories,
            32768,
            pair_id,
            row["split"],
        )
        if negative is None:
            continue
        positive = positive_copy(row, pair_id)
        positive["pair_role"] = "positive"
        pair_eval.extend([positive, negative])
        pair_eval_count += 1
    if pair_eval_count < PAIR_EVAL_TARGET:
        raise RuntimeError(f"Only {pair_eval_count} safe held-out evaluation pairs")

    train_original_ids = {row["original_id"] for row in pilot_v2}
    eval_original_ids = {row["original_id"] for row in pair_eval}
    overlap = sorted(train_original_ids & eval_original_ids)
    if overlap:
        raise RuntimeError(f"Pilot V2 train/pair-eval leakage: {overlap[:5]}")
    held_out_hash_after = hashlib.sha256(
        (args.pilot_v1_dir / "eval.jsonl").read_bytes()
    ).hexdigest()
    if held_out_hash_before != held_out_hash_after:
        raise RuntimeError("Frozen held-out evaluation set changed")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(args.output_dir / "train.jsonl", pilot_v2)
    atomic_write_jsonl(args.output_dir / "pair_eval.jsonl", pair_eval)
    atomic_write_jsonl(args.output_dir / "rejected_pairs.jsonl", rejected_pairs)
    stats = {
        "total": len(pilot_v2),
        "status_counts": dict(Counter(row["evidence_status"] for row in pilot_v2)),
        "paired_question_count": len(paired_negatives),
        "paired_training_record_count": len(paired_negatives) * 2,
        "category_counts": dict(sorted(Counter(row["category"] for row in pilot_v2).items())),
        "category_coverage": len({row["category"] for row in pilot_v2}),
        "token_lengths": length_statistics([row["token_count"] for row in pilot_v2]),
        "max_length": args.max_length,
        "pair_eval_questions": pair_eval_count,
        "pair_eval_records": len(pair_eval),
        "train_pair_eval_original_id_overlap": overlap,
        "held_out_eval_sha256": held_out_hash_after,
        "held_out_modified": False,
        "retriever_version": agent.retriever_version,
        "index_version": agent.index_version,
        "answers_modified": False,
        "notes": [
            "All 167 legal Runtime-matched sufficient Train records were retained.",
            "The requested 210 sufficient records were infeasible without duplication, truncation, or rejected evidence.",
            "Paired negatives use high-ranked related V3.1 candidates but are counterfactual contexts, not the live Top-3 for the answerable question.",
        ],
    }
    atomic_write_json(args.output_dir / "dataset_stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
