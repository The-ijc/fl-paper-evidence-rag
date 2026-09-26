"""Select deterministic Pilot train/eval sets from Runtime-matched splits."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "data" / "sft" / "runtime_matched_1500"
OUTPUT_DIR = PROJECT_ROOT / "data" / "sft" / "runtime_matched_pilot"
SEED = 20260925


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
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
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def stable_key(seed: int, scope: str, row: dict[str, Any]) -> int:
    value = f"{seed}|{scope}|{row['category']}|{row['id']}"
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16)


def balanced_select(
    rows: list[dict[str, Any]],
    status: str,
    total: int,
    per_category: int,
    seed: int,
    scope: str,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["evidence_status"] == status:
            grouped[row["category"]].append(row)
    for category in grouped:
        grouped[category].sort(key=lambda row: stable_key(seed, scope, row))

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    for category in sorted(grouped):
        for row in grouped[category][:per_category]:
            selected.append(row)
            selected_ids.add(row["id"])

    if len(selected) < total:
        remaining = sorted(
            (
                row
                for category_rows in grouped.values()
                for row in category_rows
                if row["id"] not in selected_ids
            ),
            key=lambda row: stable_key(seed, f"{scope}-fill", row),
        )
        selected.extend(remaining[: total - len(selected)])
    if len(selected) < total:
        raise RuntimeError(
            f"Not enough {status} rows for {scope}: "
            f"required={total}, available={len(selected)}"
        )
    return selected[:total]


def main() -> int:
    args = parse_args()
    train = read_jsonl(args.source_dir / "train.jsonl")
    validation = read_jsonl(args.source_dir / "val.jsonl")
    test = read_jsonl(args.source_dir / "test.jsonl")

    pilot_train = (
        balanced_select(train, "sufficient", 160, 8, args.seed, "pilot-train-s")
        + balanced_select(train, "insufficient", 40, 2, args.seed, "pilot-train-i")
    )
    validation_sufficient_count = sum(
        row["evidence_status"] == "sufficient" for row in validation
    )
    validation_sufficient_target = min(40, validation_sufficient_count)
    pilot_eval_sufficient = balanced_select(
        validation,
        "sufficient",
        validation_sufficient_target,
        2,
        args.seed,
        "pilot-eval-val-s",
    )
    sufficient_shortfall = 40 - len(pilot_eval_sufficient)
    if sufficient_shortfall:
        pilot_eval_sufficient.extend(balanced_select(
            test,
            "sufficient",
            sufficient_shortfall,
            1,
            args.seed,
            "pilot-eval-test-s",
        ))
    pilot_eval = pilot_eval_sufficient + balanced_select(
        validation, "insufficient", 20, 1, args.seed, "pilot-eval-val-i"
    )
    random.Random(args.seed).shuffle(pilot_train)
    random.Random(args.seed + 1).shuffle(pilot_eval)

    train_original_ids = {row["original_id"] for row in pilot_train}
    eval_original_ids = {row["original_id"] for row in pilot_eval}
    overlap = sorted(train_original_ids & eval_original_ids)
    if overlap:
        raise RuntimeError(f"Pilot train/eval leakage: {overlap[:5]}")
    if any(row["split"] != "train" for row in pilot_train):
        raise RuntimeError("Pilot train contains a non-train record")
    if any(row["split"] not in {"val", "test"} for row in pilot_eval):
        raise RuntimeError("Pilot eval must use only validation/test records")

    pilot_eval_ids = {row["id"] for row in pilot_eval}
    reserved_test = [row for row in test if row["id"] not in pilot_eval_ids]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(args.output_dir / "train.jsonl", pilot_train)
    atomic_write_jsonl(args.output_dir / "eval.jsonl", pilot_eval)
    atomic_write_jsonl(args.output_dir / "full_eval_test.jsonl", reserved_test)
    stats = {
        "seed": args.seed,
        "source_dir": str(args.source_dir.resolve()),
        "train": {
            "total": len(pilot_train),
            "status": dict(Counter(row["evidence_status"] for row in pilot_train)),
            "categories": dict(sorted(Counter(row["category"] for row in pilot_train).items())),
            "source_splits": dict(Counter(row["split"] for row in pilot_train)),
        },
        "eval": {
            "total": len(pilot_eval),
            "status": dict(Counter(row["evidence_status"] for row in pilot_eval)),
            "categories": dict(sorted(Counter(row["category"] for row in pilot_eval).items())),
            "source_splits": dict(Counter(row["split"] for row in pilot_eval)),
        },
        "train_eval_original_id_overlap": overlap,
        "pilot_eval_test_records_used": sum(
            row["split"] == "test" for row in pilot_eval
        ),
        "reserved_full_eval_test": {
            "total": len(reserved_test),
            "status": dict(Counter(
                row["evidence_status"] for row in reserved_test
            )),
            "pilot_eval_id_overlap": len(
                pilot_eval_ids & {row["id"] for row in reserved_test}
            ),
        },
    }
    atomic_write_json(args.output_dir / "selection_stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
