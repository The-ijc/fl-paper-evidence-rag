import json
import re
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from evidence_cleaning import clean_evidence_preview, is_quality_evidence_text


PROJECT_ROOT = Path(__file__).resolve().parent.parent
V3_DIR = PROJECT_ROOT / "data" / "knowledge" / "processed" / "v3_100papers"
INDEX_PATH = V3_DIR / "fl_papers_v3_100papers.faiss"
METADATA_PATH = V3_DIR / "fl_papers_v3_100papers_metadata.jsonl"
MANIFEST_PATH = PROJECT_ROOT / "data" / "knowledge" / "papers_manifest.jsonl"
BASELINE_PATH = PROJECT_ROOT / "results" / "retrieval_eval_v3_100papers.json"
OUTPUT_JSON_PATH = PROJECT_ROOT / "results" / "retrieval_eval_v3_failure_analysis.json"
OUTPUT_MD_PATH = PROJECT_ROOT / "results" / "retrieval_eval_v3_failure_analysis.md"

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
DENSE_DIAGNOSTIC_CUTOFF = 30

GENERIC_BACKGROUND_PATTERNS = [
    r"\bfederated learning(?: \(fl\))? is\b",
    r"\bfederated learning has been\b",
    r"\bdistributed machine learning\b",
    r"\bkeeping data local(?:ized)?\b",
    r"\bwithout sharing (?:the )?raw data\b",
    r"\bhas emerged as\b",
]

KNOWN_METHOD_TERMS = {
    "fedavg",
    "fedprox",
    "scaffold",
    "fednova",
    "fedbn",
    "ditto",
    "fedproto",
    "feddf",
    "fedasync",
}


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def normalize(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def detected_method_terms(question: str) -> list[str]:
    normalized = set(normalize(question).split())
    return sorted(KNOWN_METHOD_TERMS.intersection(normalized))


def generic_marker_count(text: str) -> int:
    text_lower = text.lower()
    return sum(
        bool(re.search(pattern, text_lower))
        for pattern in GENERIC_BACKGROUND_PATTERNS
    )


def build_failure_types(
    case: dict,
    expected_diagnostics: list[dict],
    retrieved: list[dict],
    manifest_by_id: dict[str, dict],
) -> list[str]:
    failure_types = []
    expected_in_corpus = all(
        item["paper_in_metadata"] for item in expected_diagnostics
    )
    expected_in_top30 = any(
        item.get("best_quality_semantic_rank") is not None
        and item["best_quality_semantic_rank"] <= DENSE_DIAGNOSTIC_CUTOFF
        for item in expected_diagnostics
    )

    if not expected_in_corpus:
        failure_types.append("A_candidate_recall_failure")
    elif not case["hits"]["top_5"]:
        failure_types.append("B_ranking_failure")

    if any(item["generic_marker_count"] for item in retrieved):
        failure_types.append("C_generic_background_interference")

    methods = detected_method_terms(case["question"])
    if methods:
        expected_metadata = " ".join(
            f"{manifest_by_id.get(paper_id, {}).get('title', '')} "
            f"{paper_id}"
            for paper_id in case["expected_papers"]
        ).lower()
        if any(method not in expected_metadata for method in methods):
            failure_types.append("D_method_alias_failure")

    if case["question_type"] == "method_mechanism" and not expected_in_top30:
        failure_types.append("E_mechanism_semantic_mismatch")

    if case["question_type"] == "comparison":
        retrieved_papers = {
            item.get("paper_id") for item in retrieved[:5]
        }
        if not set(case["expected_papers"]).issubset(retrieved_papers):
            failure_types.append("F_comparison_multi_source_failure")

    question_normalized = normalize(case["question"])
    title_or_alias_signal = bool(methods)
    for paper_id in case["expected_papers"]:
        title = manifest_by_id.get(paper_id, {}).get("title", "")
        if normalize(title) and normalize(title) in question_normalized:
            title_or_alias_signal = True
    if title_or_alias_signal and not case["hits"]["top_5"]:
        failure_types.append("G_metadata_weakness")

    return list(dict.fromkeys(failure_types))


def build_markdown(report: dict) -> str:
    summary = report["summary"]
    lines = [
        "# V3 Retrieval Failure Analysis",
        "",
        "This report analyzes the frozen V3 baseline without changing retrieval behavior.",
        "",
        "## Summary",
        "",
        f"- Top-1 misses: {summary['top_1_misses']}",
        f"- Top-3 misses: {summary['top_3_misses']}",
        f"- Top-5 misses: {summary['top_5_misses']}",
        f"- Strict comparison Top-5 incomplete: {summary['strict_comparison_top_5_incomplete']}",
        f"- Dense diagnostic cutoff: Top-{DENSE_DIAGNOSTIC_CUTOFF}",
        "- The baseline searches all FAISS vectors, so `paper_in_full_candidate_pool` means the paper has at least one indexed chunk.",
        "",
        "## Failure Taxonomy",
        "",
    ]
    for failure_type, count in summary["failure_type_counts"].items():
        lines.append(f"- `{failure_type}`: {count}")

    lines.extend(["", "## Top-5 Failures", ""])
    for record in report["failures"]:
        if record["hits"]["top_5"]:
            continue
        lines.extend(
            [
                f"### {record['id']} - {record['category']}",
                "",
                f"- Question: {record['question']}",
                f"- Query type: `{record['question_type']}`",
                f"- Expected: {', '.join(record['expected_papers'])}",
                f"- Failure types: {', '.join(record['failure_types'])}",
                "- Expected candidate diagnostics:",
            ]
        )
        for item in record["expected_diagnostics"]:
            lines.append(
                f"  - `{item['paper_id']}`: full_pool={item['paper_in_full_candidate_pool']}, "
                f"best_dense_rank={item['best_semantic_rank']}, "
                f"best_quality_rank={item['best_quality_semantic_rank']}, "
                f"best_score={item['best_semantic_score']}"
            )
        lines.append("- Retrieved Top-5:")
        for rank, item in enumerate(record["retrieved_top_5"], start=1):
            preview = item["text_preview"].replace("\n", " ")
            lines.append(
                f"  {rank}. `{item['paper_id']}` score={item['score']:.6f}; "
                f"{preview}"
            )
        lines.append("")

    lines.extend(["", "## Additional Strict Comparison Failures", ""])
    strict_only = [
        record
        for record in report["failures"]
        if record["hits"]["top_5"]
        and "F_comparison_multi_source_failure" in record["failure_types"]
    ]
    for record in strict_only:
        retrieved_ids = [
            item["paper_id"] for item in record["retrieved_top_5"]
        ]
        lines.append(
            f"- `{record['id']}` expected {record['expected_papers']}; "
            f"retrieved papers: {retrieved_ids}"
        )
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    metadata = load_jsonl(METADATA_PATH)
    manifest = load_jsonl(MANIFEST_PATH)
    manifest_by_id = {item["paper_id"]: item for item in manifest}
    chunk_by_id = {item["chunk_id"]: item for item in metadata}
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    failures = []
    for record in baseline["records"]:
        retrieved_top_5 = {
            item.get("paper_id") for item in record["retrieved"][:5]
        }
        strict_comparison_failure = (
            record["question_type"] == "comparison"
            and not set(record["expected_papers"]).issubset(retrieved_top_5)
        )
        if not record["hits"]["top_1"] or strict_comparison_failure:
            failures.append(record)

    encoder = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device="cpu",
        local_files_only=True,
    )
    index = faiss.read_index(str(INDEX_PATH))
    questions = [f"query: {record['question']}" for record in failures]
    query_embeddings = encoder.encode(
        questions,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    query_embeddings = np.asarray(query_embeddings, dtype=np.float32)
    scores, indices = index.search(query_embeddings, index.ntotal)

    analyzed = []
    failure_type_counts = Counter()
    for row_index, case in enumerate(failures):
        expected_set = set(case["expected_papers"])
        expected_diagnostics = []
        for paper_id in case["expected_papers"]:
            best_rank = None
            best_score = None
            best_quality_rank = None
            best_quality_score = None
            for rank, (score, vector_id) in enumerate(
                zip(scores[row_index], indices[row_index]),
                start=1,
            ):
                item = metadata[int(vector_id)]
                if item.get("paper_id") != paper_id:
                    continue
                if best_rank is None:
                    best_rank = rank
                    best_score = round(float(score), 6)
                if (
                    best_quality_rank is None
                    and is_quality_evidence_text(item.get("text", ""))
                ):
                    best_quality_rank = rank
                    best_quality_score = round(float(score), 6)
                    break
            expected_diagnostics.append(
                {
                    "paper_id": paper_id,
                    "paper_in_metadata": any(
                        item.get("paper_id") == paper_id for item in metadata
                    ),
                    "paper_in_full_candidate_pool": best_rank is not None,
                    "paper_in_dense_top_30": (
                        best_quality_rank is not None
                        and best_quality_rank <= DENSE_DIAGNOSTIC_CUTOFF
                    ),
                    "best_semantic_rank": best_rank,
                    "best_semantic_score": best_score,
                    "best_quality_semantic_rank": best_quality_rank,
                    "best_quality_semantic_score": best_quality_score,
                }
            )

        retrieved = []
        for item in case["retrieved"][:5]:
            metadata_item = chunk_by_id[item["chunk_id"]]
            text = metadata_item.get("text", "")
            retrieved.append(
                {
                    **item,
                    "title": metadata_item.get("title"),
                    "text_preview": clean_evidence_preview(text)[:320],
                    "generic_marker_count": generic_marker_count(text),
                    "is_expected_paper": item.get("paper_id") in expected_set,
                }
            )

        failure_types = build_failure_types(
            case,
            expected_diagnostics,
            retrieved,
            manifest_by_id,
        )
        failure_type_counts.update(failure_types)
        analyzed.append(
            {
                "id": case["id"],
                "question": case["question"],
                "category": case["category"],
                "question_type": case["question_type"],
                "difficulty": case["difficulty"],
                "expected_papers": case["expected_papers"],
                "hits": case["hits"],
                "expected_diagnostics": expected_diagnostics,
                "retrieved_top_5": retrieved,
                "failure_types": failure_types,
            }
        )

    report = {
        "baseline": {
            "path": str(BASELINE_PATH),
            "metrics": baseline["metrics"],
            "index_path": str(INDEX_PATH),
        },
        "summary": {
            "top_1_misses": sum(
                not record["hits"]["top_1"] for record in baseline["records"]
            ),
            "top_3_misses": sum(
                not record["hits"]["top_3"] for record in baseline["records"]
            ),
            "top_5_misses": sum(
                not record["hits"]["top_5"] for record in baseline["records"]
            ),
            "strict_comparison_top_5_incomplete": sum(
                record["question_type"] == "comparison"
                and not set(record["expected_papers"]).issubset(
                    {
                        item.get("paper_id")
                        for item in record["retrieved"][:5]
                    }
                )
                for record in baseline["records"]
            ),
            "analyzed_records": len(analyzed),
            "failure_type_counts": dict(sorted(failure_type_counts.items())),
        },
        "failures": analyzed,
    }
    OUTPUT_JSON_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    OUTPUT_MD_PATH.write_text(build_markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
