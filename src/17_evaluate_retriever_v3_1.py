import gc
import importlib.util
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
V3_DIR = PROJECT_ROOT / "data" / "knowledge" / "processed" / "v3_100papers"
INDEX_PATH = V3_DIR / "fl_papers_v3_100papers.faiss"
METADATA_PATH = V3_DIR / "fl_papers_v3_100papers_metadata.jsonl"
EVAL_PATH = PROJECT_ROOT / "data" / "evaluation" / "retrieval_eval_100papers.jsonl"
BASELINE_PATH = PROJECT_ROOT / "results" / "retrieval_eval_v3_100papers.json"
OUTPUT_JSON_PATH = PROJECT_ROOT / "results" / "retrieval_eval_v3_1_100papers.json"
OUTPUT_MD_PATH = PROJECT_ROOT / "results" / "retrieval_eval_v3_1_100papers.md"
ABLATION_JSON_PATH = PROJECT_ROOT / "results" / "retrieval_eval_v3_1_ablation.json"
ABLATION_MD_PATH = PROJECT_ROOT / "results" / "retrieval_eval_v3_1_ablation.md"
FAILURES_PATH = PROJECT_ROOT / "results" / "retrieval_eval_v3_1_failures.json"

sys.path.insert(0, str(SRC_DIR))

from retriever_v3_1 import (  # noqa: E402
    PROFILE_DENSE_BM25_RRF,
    PROFILE_DENSE_METADATA,
    PROFILE_FULL,
    RetrieverV31,
)


PROFILE_LABELS = {
    "v3_dense_existing_rules": "A. V3 Dense + existing rules",
    PROFILE_DENSE_METADATA: "B. V3.1 Dense + metadata",
    PROFILE_DENSE_BM25_RRF: "C. V3.1 Dense + BM25 + RRF",
    PROFILE_FULL: "D. V3.1 Full hybrid",
}
EVALUATED_PROFILES = [
    PROFILE_DENSE_METADATA,
    PROFILE_DENSE_BM25_RRF,
    PROFILE_FULL,
]


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def paper_ids_at_k(results: list[dict], top_k: int) -> list[str]:
    return list(
        dict.fromkeys(
            item.get("paper_id")
            for item in results[:top_k]
            if item.get("paper_id")
        )
    )


def hit_at_k(results: list[dict], expected: list[str], top_k: int) -> bool:
    return bool(set(paper_ids_at_k(results, top_k)).intersection(expected))


def strict_hit_at_k(
    results: list[dict],
    expected: list[str],
    top_k: int,
) -> bool:
    return set(expected).issubset(set(paper_ids_at_k(results, top_k)))


def serialize_results(results: list[dict]) -> list[dict]:
    fields = [
        "paper_id",
        "title",
        "source_file",
        "page",
        "chunk_id",
        "selection_reason",
        "dense_rank",
        "bm25_rank",
        "matched_entities",
    ]
    serialized = []
    for item in results:
        record = {field: item.get(field) for field in fields}
        for field in [
            "score",
            "dense_score",
            "bm25_score",
            "rrf_score",
            "metadata_boost",
            "specificity_score",
            "generic_penalty",
        ]:
            record[field] = round(float(item.get(field, 0.0)), 6)
        record["text_preview"] = item.get("text", "")[:320]
        serialized.append(record)
    return serialized


def summarize(records: list[dict], top_k: int) -> dict:
    hits = sum(record["hits"][f"top_{top_k}"] for record in records)
    total = len(records)
    return {
        "hits": hits,
        "total": total,
        "recall": round(hits / total, 4) if total else 0.0,
    }


def grouped_metrics(records: list[dict], field: str) -> dict:
    grouped = defaultdict(list)
    for record in records:
        grouped[record[field]].append(record)
    return {
        group: {
            f"top_{top_k}": summarize(group_records, top_k)
            for top_k in [1, 3, 5]
        }
        for group, group_records in sorted(grouped.items())
    }


def profile_summary(records: list[dict]) -> dict:
    comparison_records = [
        record
        for record in records
        if record["question_type"] == "comparison"
    ]
    strict_top_5_hits = sum(
        record["strict_hits"]["top_5"] for record in comparison_records
    )
    return {
        "case_count": len(records),
        "metrics": {
            f"top_{top_k}": summarize(records, top_k)
            for top_k in [1, 3, 5]
        },
        "question_type_metrics": grouped_metrics(records, "question_type"),
        "category_metrics": grouped_metrics(records, "category"),
        "comparison_strict_top_5": {
            "hits": strict_top_5_hits,
            "total": len(comparison_records),
            "recall": round(
                strict_top_5_hits / len(comparison_records),
                4,
            ) if comparison_records else 0.0,
        },
    }


def baseline_summary(baseline: dict) -> dict:
    records = baseline["records"]
    comparison_records = [
        record
        for record in records
        if record["question_type"] == "comparison"
    ]
    strict_hits = sum(
        set(record["expected_papers"]).issubset(
            set(paper_ids_at_k(record["retrieved"], 5))
        )
        for record in comparison_records
    )
    return {
        "case_count": len(records),
        "metrics": baseline["metrics"],
        "question_type_metrics": grouped_metrics(records, "question_type"),
        "category_metrics": grouped_metrics(records, "category"),
        "comparison_strict_top_5": {
            "hits": strict_hits,
            "total": len(comparison_records),
            "recall": round(strict_hits / len(comparison_records), 4),
        },
    }


def load_old_cases() -> list[dict]:
    path = SRC_DIR / "11_evaluate_v2_1_evidence_clean.py"
    spec = importlib.util.spec_from_file_location("old_v2_1_eval", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load old evaluation cases from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.EVAL_CASES


def evaluate_old_baseline(old_cases: list[dict]) -> dict:
    import retriever as baseline_module

    baseline_module.V2_1_INDEX_PATH = INDEX_PATH
    baseline_module.V2_1_METADATA_PATH = METADATA_PATH
    baseline_module.V2_1_INDEX_VERSION = "v3_100papers"
    retrieval = baseline_module.Retriever()
    records = []
    for case in old_cases:
        results = retrieval.retrieve(case["question"], top_k=3)
        expected_keywords = case["expected_source_keywords"]
        hit = any(
            any(
                keyword in item.get("source_file", "").lower()
                for keyword in expected_keywords
            )
            for item in results
        )
        records.append(
            {
                **case,
                "hit": hit,
                "retrieved": [
                    {
                        "paper_id": item.get("paper_id"),
                        "source_file": item.get("source_file"),
                        "score": round(float(item.get("score", 0.0)), 6),
                    }
                    for item in results
                ],
            }
        )
    hits = sum(record["hit"] for record in records)
    del retrieval
    gc.collect()
    return {
        "hits": hits,
        "total": len(records),
        "recall": round(hits / len(records), 4),
        "records": records,
    }


def resolve_old_expected_papers(
    retriever: RetrieverV31,
    keywords: list[str],
) -> list[str]:
    paper_ids = set()
    for keyword in keywords:
        keyword_lower = keyword.lower()
        paper_ids.update(retriever.alias_to_papers.get(keyword_lower, set()))
        for paper in retriever.manifest:
            metadata_text = f"{paper['paper_id']} {paper['title']}".lower()
            if keyword_lower in metadata_text:
                paper_ids.add(paper["paper_id"])
    return sorted(paper_ids)


def evaluate_old_v31(
    retriever: RetrieverV31,
    old_cases: list[dict],
    profile: str,
) -> dict:
    records = []
    for case in old_cases:
        expected_papers = resolve_old_expected_papers(
            retriever,
            case["expected_source_keywords"],
        )
        results = retriever.retrieve(
            case["question"],
            top_k=3,
            profile=profile,
        )
        retrieved_papers = set(paper_ids_at_k(results, 3))
        hit = bool(retrieved_papers.intersection(expected_papers))
        records.append(
            {
                **case,
                "expected_papers": expected_papers,
                "hit": hit,
                "retrieved": serialize_results(results),
            }
        )
    hits = sum(record["hit"] for record in records)
    return {
        "hits": hits,
        "total": len(records),
        "recall": round(hits / len(records), 4),
        "records": records,
    }


def classify_remaining_failure(
    record: dict,
    diagnostics: list[dict],
) -> tuple[list[str], str]:
    retrieved_ids = set(paper_ids_at_k(record["retrieved"], 5))
    expected_ids = set(record["expected_papers"])
    official_miss = not record["hits"]["top_5"]
    strict_miss = not expected_ids.issubset(retrieved_ids)
    failure_types = []

    if any(not item["in_v3_1_candidate_pool"] for item in diagnostics):
        failure_types.append("A_candidate_recall_failure")
    elif official_miss:
        failure_types.append("B_ranking_failure")

    if any(item.get("generic_penalty", 0.0) > 0 for item in record["retrieved"]):
        failure_types.append("C_generic_background_interference")
    if record["question_type"] == "method_mechanism" and official_miss:
        failure_types.append("E_mechanism_semantic_mismatch")
    if record["question_type"] == "comparison" and strict_miss:
        failure_types.append("F_comparison_multi_source_failure")
    if any(item["metadata_entity_match"] for item in diagnostics) and strict_miss:
        failure_types.append("G_metadata_weakness")

    notes = (
        "Expected paper missing from Dense Top-30, BM25 Top-30, and metadata entity candidates."
        if "A_candidate_recall_failure" in failure_types
        else "Expected paper entered the V3.1 candidate pool but did not survive final Top-5 ranking/coverage."
    )
    return failure_types, notes


def build_markdown(report: dict) -> str:
    lines = [
        "# Retriever V3.1 Evaluation and Ablation",
        "",
        "The frozen 60-case benchmark is evaluated without changing its questions or ground truth.",
        "",
        "## Ablation",
        "",
        "| Profile | Top-1 | Top-3 | Top-5 | Mechanism Top-5 | Comparison Top-5 | Strict Both Top-5 | Old 10 Top-3 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for profile, summary in report["profiles"].items():
        metrics = summary["metrics"]
        mechanism = summary["question_type_metrics"]["method_mechanism"]["top_5"]
        comparison = summary["question_type_metrics"]["comparison"]["top_5"]
        strict = summary["comparison_strict_top_5"]
        old = report["old_10_case"][profile]
        lines.append(
            f"| {PROFILE_LABELS[profile]} | {metrics['top_1']['recall']:.1%} | "
            f"{metrics['top_3']['recall']:.1%} | {metrics['top_5']['recall']:.1%} | "
            f"{mechanism['recall']:.1%} | {comparison['recall']:.1%} | "
            f"{strict['recall']:.1%} | {old['recall']:.1%} |"
        )

    full = report["profiles"][PROFILE_FULL]
    lines.extend(
        [
            "",
            "## V3.1 Full By Category",
            "",
            "| Category | Top-1 | Top-3 | Top-5 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for category, metrics in full["category_metrics"].items():
        lines.append(
            f"| {category} | {metrics['top_1']['recall']:.1%} | "
            f"{metrics['top_3']['recall']:.1%} | {metrics['top_5']['recall']:.1%} |"
        )

    lines.extend(["", "## Remaining Failures", ""])
    failures = report["remaining_failures"]
    if not failures:
        lines.append("No official Top-5 or strict comparison Top-5 failures.")
    else:
        for failure in failures:
            lines.append(
                f"- `{failure['id']}` ({failure['category']}): "
                f"{', '.join(failure['failure_type'])}. {failure['notes']}"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    cases = load_jsonl(EVAL_PATH)
    old_cases = load_old_cases()
    old_baseline = evaluate_old_baseline(old_cases)

    retriever = RetrieverV31()
    profile_records: dict[str, list[dict]] = {
        profile: [] for profile in EVALUATED_PROFILES
    }

    for number, case in enumerate(cases, start=1):
        status_parts = []
        for profile in EVALUATED_PROFILES:
            results = retriever.retrieve(
                case["question"],
                top_k=5,
                profile=profile,
            )
            hits = {
                f"top_{top_k}": hit_at_k(
                    results,
                    case["expected_papers"],
                    top_k,
                )
                for top_k in [1, 3, 5]
            }
            strict_hits = {
                f"top_{top_k}": strict_hit_at_k(
                    results,
                    case["expected_papers"],
                    top_k,
                )
                for top_k in [1, 3, 5]
            }
            profile_records[profile].append(
                {
                    **case,
                    "hits": hits,
                    "strict_hits": strict_hits,
                    "retrieved": serialize_results(results),
                }
            )
            status_parts.append(f"{profile}:T5={hits['top_5']}")
        print(f"[{number}/{len(cases)}] {case['id']} " + " ".join(status_parts))

    old_results = {
        "v3_dense_existing_rules": old_baseline,
        **{
            profile: evaluate_old_v31(retriever, old_cases, profile)
            for profile in EVALUATED_PROFILES
        },
    }

    full_records = profile_records[PROFILE_FULL]
    remaining_failures = []
    for record in full_records:
        official_miss = not record["hits"]["top_5"]
        strict_comparison_miss = (
            record["question_type"] == "comparison"
            and not record["strict_hits"]["top_5"]
        )
        if not official_miss and not strict_comparison_miss:
            continue
        diagnostics = retriever.diagnose_expected_papers(
            record["question"],
            record["expected_papers"],
        )
        for diagnostic in diagnostics:
            diagnostic["selected_top_5_rank"] = next(
                (
                    rank
                    for rank, item in enumerate(record["retrieved"], start=1)
                    if item.get("paper_id") == diagnostic["paper_id"]
                ),
                None,
            )
        failure_type, notes = classify_remaining_failure(record, diagnostics)
        remaining_failures.append(
            {
                "id": record["id"],
                "question": record["question"],
                "category": record["category"],
                "question_type": record["question_type"],
                "expected": record["expected_papers"],
                "retrieved": record["retrieved"],
                "candidate_diagnostics": diagnostics,
                "failure_type": failure_type,
                "notes": notes,
                "official_top_5_miss": official_miss,
                "strict_comparison_top_5_miss": strict_comparison_miss,
            }
        )

    profile_summaries = {
        "v3_dense_existing_rules": baseline_summary(baseline),
        **{
            profile: profile_summary(records)
            for profile, records in profile_records.items()
        },
    }
    report = {
        "benchmark": str(EVAL_PATH),
        "benchmark_case_count": len(cases),
        "baseline_result": str(BASELINE_PATH),
        "profiles": profile_summaries,
        "old_10_case": old_results,
        "remaining_failures": remaining_failures,
        "configuration": {
            "retriever": retriever.index_version,
            "embedding_model": "intfloat/multilingual-e5-small",
            "bm25": "local BM25 Okapi",
            "fusion": "Reciprocal Rank Fusion",
            "parameters": retriever.config.__dict__,
            "alias_count": len(retriever.alias_to_papers),
            "benchmark_specific_hard_code": False,
        },
    }

    full_report = {
        "index_version": retriever.index_version,
        **profile_summaries[PROFILE_FULL],
        "records": full_records,
    }
    OUTPUT_JSON_PATH.write_text(
        json.dumps(full_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    FAILURES_PATH.write_text(
        json.dumps(remaining_failures, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    ABLATION_JSON_PATH.write_text(
        json.dumps(
            {
                **report,
                "profile_records": profile_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    markdown = build_markdown(report)
    OUTPUT_MD_PATH.write_text(markdown, encoding="utf-8")
    ABLATION_MD_PATH.write_text(markdown, encoding="utf-8")
    print(json.dumps(profile_summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
