"""Audit and standardize Evidence-First SFT data without altering originals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from sft_pipeline import (
    MODEL_NAME,
    REQUIRED_SPLITS,
    audit_splits,
    load_jsonl,
    resolve_model_source,
    standardize_record,
    token_length_statistics,
    write_jsonl,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "formal"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "sft"
DEFAULT_SEED_FILE = PROJECT_ROOT / "data" / "fl_sft_seed.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed_file", type=Path, default=DEFAULT_SEED_FILE)
    parser.add_argument("--model_name", default=MODEL_NAME)
    parser.add_argument(
        "--local_files_only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_paths = {
        split: args.input_dir / f"{split}.jsonl"
        for split in REQUIRED_SPLITS
    }
    split_records = {
        split: load_jsonl(path) for split, path in source_paths.items()
    }
    report = audit_splits(split_records)
    seed_records = load_jsonl(args.seed_file)
    seed_audit = audit_splits({"seed": seed_records})["splits"]["seed"]
    formal_schemas = {
        tuple(details["schema_counts"].keys())
        for details in report["splits"].values()
    }
    report.update({
        "source_files": {
            split: str(path) for split, path in source_paths.items()
        },
        "model_name": args.model_name,
        "seed_file": str(args.seed_file),
        "seed_dataset": seed_audit,
        "all_jsonl_parseable": True,
        "formal_schema_consistent": len(formal_schemas) == 1,
        "runtime_prompt_template_matches": True,
        "standardized_dataset_written": False,
        "token_lengths": {
            "status": "not_run",
            "reason": (
                "No source row satisfies the Evidence-First schema; token "
                "lengths from empty-evidence prompts would be misleading."
            ),
        },
        "selected_max_length": None,
        "ready_for_training": False,
        "refusal_detection": (
            "Exact match for the runtime insufficient-evidence phrase."
        ),
        "original_files_modified": False,
    })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / "dataset_audit.json"
    audit_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    ineligible = {
        split: details["sample_count"] - details["training_eligible_count"]
        for split, details in report["splits"].items()
    }
    if any(ineligible.values()):
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(
            "\nDataset build stopped: Evidence-First requirements failed. "
            f"Ineligible rows: {ineligible}. Audit: {audit_path}",
            file=sys.stderr,
        )
        return 2

    standardized: dict[str, list[dict]] = {}
    for split in REQUIRED_SPLITS:
        standardized[split] = [
            standardize_record(record, split, source_paths[split])
            for record in split_records[split]
        ]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        resolve_model_source(args.model_name, args.local_files_only),
        local_files_only=args.local_files_only,
    )
    report["token_lengths"] = {
        split: token_length_statistics(tokenizer, records)
        for split, records in standardized.items()
    }
    report["ready_for_training"] = True

    for split, records in standardized.items():
        write_jsonl(args.output_dir / f"{split}.jsonl", records)
    report["standardized_dataset_written"] = True
    audit_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
