import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
V3_DIR = PROJECT_ROOT / "data" / "knowledge" / "processed" / "v3_100papers"
INDEX_PATH = V3_DIR / "fl_papers_v3_100papers.faiss"
METADATA_PATH = V3_DIR / "fl_papers_v3_100papers_metadata.jsonl"
EVAL_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "retrieval_eval_100papers.jsonl"
)
RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUT_JSON_PATH = RESULTS_DIR / "retrieval_eval_v3_100papers.json"
OUTPUT_MD_PATH = RESULTS_DIR / "retrieval_eval_v3_100papers.md"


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
    retrieved = set(paper_ids_at_k(results, top_k))
    return bool(retrieved.intersection(expected))


def summarize(records: list[dict], top_k: int) -> dict:
    hits = sum(record["hits"][f"top_{top_k}"] for record in records)
    return {
        "hits": hits,
        "total": len(records),
        "recall": round(hits / len(records), 4) if records else 0.0,
    }


def build_markdown(report: dict) -> str:
    lines = [
        "# FL100 Retrieval Evaluation",
        "",
        "The V3 index is evaluated with the unchanged V2.1 Retriever selection logic.",
        "",
        "## Overall",
        "",
        "| Metric | Hits | Cases | Recall |",
        "| --- | ---: | ---: | ---: |",
    ]
    for top_k in [1, 3, 5]:
        metric = report["metrics"][f"top_{top_k}"]
        lines.append(
            f"| Top-{top_k} | {metric['hits']} | {metric['total']} | "
            f"{metric['recall']:.1%} |"
        )

    lines.extend(
        [
            "",
            "## By Category",
            "",
            "| Category | Cases | Top-1 | Top-3 | Top-5 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for category, metrics in report["category_metrics"].items():
        lines.append(
            f"| {category} | {metrics['top_1']['total']} | "
            f"{metrics['top_1']['recall']:.1%} | "
            f"{metrics['top_3']['recall']:.1%} | "
            f"{metrics['top_5']['recall']:.1%} |"
        )

    failures = [
        record for record in report["records"] if not record["hits"]["top_5"]
    ]
    lines.extend(["", "## Top-5 Failures", ""])
    if failures:
        for record in failures:
            lines.append(
                f"- {record['id']} ({record['category']}): "
                f"{record['question']} Expected: "
                f"{', '.join(record['expected_papers'])}."
            )
    else:
        lines.append("No Top-5 failures.")
    return "\n".join(lines) + "\n"


def main() -> None:
    if not INDEX_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "V3 index is missing. Run 13_build_fl100_v3_index.py first."
        )
    if not EVAL_PATH.exists():
        raise FileNotFoundError(
            "FL100 evaluation data is missing. Run "
            "14_build_fl100_retrieval_eval.py first."
        )

    sys.path.insert(0, str(SRC_DIR))
    import retriever as retriever_module

    # Point the existing Retriever at V3 without changing its ranking behavior.
    retriever_module.V2_1_INDEX_PATH = INDEX_PATH
    retriever_module.V2_1_METADATA_PATH = METADATA_PATH
    retriever_module.V2_1_INDEX_VERSION = "v3_100papers"
    retrieval = retriever_module.Retriever()
    cases = load_jsonl(EVAL_PATH)
    records = []

    for number, case in enumerate(cases, start=1):
        results = retrieval.retrieve(case["question"], top_k=5)
        hits = {
            f"top_{top_k}": hit_at_k(
                results,
                case["expected_papers"],
                top_k,
            )
            for top_k in [1, 3, 5]
        }
        records.append(
            {
                **case,
                "hits": hits,
                "retrieved": [
                    {
                        "paper_id": item.get("paper_id"),
                        "source_file": item["source_file"],
                        "page": item["page"],
                        "chunk_id": item["chunk_id"],
                        "score": round(float(item["score"]), 6),
                        "selection_reason": item.get(
                            "selection_reason",
                            "semantic",
                        ),
                    }
                    for item in results
                ],
            }
        )
        print(
            f"[{number}/{len(cases)}] {case['id']} "
            f"Top-1={hits['top_1']} Top-3={hits['top_3']} Top-5={hits['top_5']}"
        )

    grouped = defaultdict(list)
    for record in records:
        grouped[record["category"]].append(record)
    report = {
        "index_version": "v3_100papers",
        "retrieval_algorithm": "unchanged V2.1 Retriever",
        "case_count": len(records),
        "difficulty_distribution": dict(
            Counter(record["difficulty"] for record in records)
        ),
        "question_type_distribution": dict(
            Counter(record["question_type"] for record in records)
        ),
        "metrics": {
            f"top_{top_k}": summarize(records, top_k)
            for top_k in [1, 3, 5]
        },
        "category_metrics": {
            category: {
                f"top_{top_k}": summarize(category_records, top_k)
                for top_k in [1, 3, 5]
            }
            for category, category_records in sorted(grouped.items())
        },
        "records": records,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    OUTPUT_MD_PATH.write_text(build_markdown(report), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
