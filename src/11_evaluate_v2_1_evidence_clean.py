import json
import sys
from pathlib import Path

from evidence_cleaning import contains_garbage_marker
from rag_agent import FLResearchAgent, route_question


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

V1_HISTORY_PATH = RESULTS_DIR / "retrieval_eval_top3.json"
V2_HISTORY_PATH = RESULTS_DIR / "retrieval_eval_v2_comparison.json"
OUTPUT_JSON_PATH = RESULTS_DIR / "retrieval_eval_v2_1_evidence_clean.json"
OUTPUT_MD_PATH = RESULTS_DIR / "retrieval_eval_v2_1_evidence_clean.md"

TOP_K = 3

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


EVAL_CASES = [
    {
        "id": "R01",
        "question": "FedAvg 的核心聚合思想是什么？",
        "expected_source_keywords": ["fedavg"],
    },
    {
        "id": "R02",
        "question": "FedProx 为什么能够缓解 Non-IID 数据下的 client drift？",
        "expected_source_keywords": ["fedprox"],
    },
    {
        "id": "R03",
        "question": "SCAFFOLD 中控制变量的作用是什么？",
        "expected_source_keywords": ["scaffold"],
    },
    {
        "id": "R04",
        "question": "FedNova 主要解决客户端本地训练步数不一致导致的什么问题？",
        "expected_source_keywords": ["fednova"],
    },
    {
        "id": "R05",
        "question": "FedBN 为什么不聚合 Batch Normalization 参数？",
        "expected_source_keywords": ["fedbn"],
    },
    {
        "id": "R06",
        "question": "Ditto 如何兼顾全局共享知识和客户端个性化？",
        "expected_source_keywords": ["ditto"],
    },
    {
        "id": "R07",
        "question": "FedProto 为什么使用类别原型进行通信？",
        "expected_source_keywords": ["fedproto"],
    },
    {
        "id": "R08",
        "question": "FedDF 如何利用知识蒸馏聚合客户端模型？",
        "expected_source_keywords": ["feddf"],
    },
    {
        "id": "R09",
        "question": "FedAsync 中的 staleness 为什么会影响模型更新？",
        "expected_source_keywords": ["fedasync"],
    },
    {
        "id": "R10",
        "question": "联邦学习中的统计异质性通常包含哪些类型？",
        "expected_source_keywords": ["kairouz"],
    },
]

MULTI_ALGORITHM_QUESTION = (
    "如果检索证据同时出现 FedProx 和 FedBN，回答如何缓解 Non-IID 时应该如何处理证据冲突？"
)
SECURITY_AGGREGATION_QUESTION = (
    "当前知识库是否足以回答 FedAvg 在生产系统中的安全聚合协议细节？"
)
FEDPROX_QUESTION = "FedProx 为什么能够缓解 Non-IID 数据下的 client drift？"


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"找不到历史结果文件：{path}")

    return json.loads(path.read_text(encoding="utf-8"))


def source_matches(source_file: str, keywords: list[str]) -> bool:
    source_lower = source_file.lower()
    return any(keyword in source_lower for keyword in keywords)


def is_hit(results: list[dict], keywords: list[str]) -> bool:
    return any(
        source_matches(item["source_file"], keywords)
        for item in results
    )


def serialize_sources(results: list[dict]) -> list[dict]:
    return [
        {
            "source_file": item["source_file"],
            "page": item["page"],
            "score": round(float(item["score"]), 4),
            "chunk_id": item.get("chunk_id"),
            "selection_reason": item.get("selection_reason", "semantic"),
            "matched_algorithm": item.get("matched_algorithm"),
            "semantic_rank": item.get("semantic_rank"),
            "has_garbage_marker": contains_garbage_marker(item.get("text", "")),
        }
        for item in results
    ]


def summarize_metric(hit_count: int, total: int) -> dict:
    return {
        "hit_count": hit_count,
        "total_cases": total,
        "hit_rate": round(hit_count / total, 4),
    }


def metric_from_history(history: dict, key: str | None = None) -> dict:
    if key:
        return history["metrics"][key]

    return {
        "hit_count": history["hit_count"],
        "total_cases": history["total_cases"],
        "hit_rate": history["hit_rate"],
    }


def build_markdown_report(report: dict) -> str:
    metrics = report["metrics"]
    lines = [
        "# Retrieval V2.1 Evidence-Clean Evaluation",
        "",
        "说明：V2.1 指标是 evidence-clean 索引 + agent 混合检索结果；V1/V2 指标读取历史结果文件，未覆盖旧结果。",
        "",
        "## Metrics",
        "",
        "| Metric | Hit Count | Total | Hit Rate |",
        "| --- | ---: | ---: | ---: |",
    ]

    for key, label in [
        ("v1_vector_history", "V1 pure vector Top-3"),
        ("v2_title_aware_vector_history", "V2 title-aware pure vector Top-3"),
        ("v2_1_evidence_clean_hybrid", "V2.1 evidence-clean hybrid Top-3"),
    ]:
        metric = metrics[key]
        lines.append(
            f"| {label} | {metric['hit_count']} | "
            f"{metric['total_cases']} | {metric['hit_rate']:.1%} |"
        )

    lines.extend(
        [
            "",
            "## Additional Checks",
            "",
            f"- Garbage marker count in V2.1 retrieval results: `{report['garbage_check']['garbage_result_count']}`",
            f"- Multi-algorithm FedProx + FedBN direct evidence: `{report['multi_algorithm_check']['contains_both_direct_sources']}`",
            f"- Security aggregation evidence_status: `{report['security_aggregation_check']['evidence_status']}`",
            f"- FedProx route: `{report['fedprox_route_check']['route']}`",
            "",
            "## V2.1 Per-Case Results",
            "",
            "| ID | Question | Expected | Hit | Top-3 Sources |",
            "| --- | --- | --- | --- | --- |",
        ]
    )

    for record in report["records"]:
        sources = "<br>".join(
            f"{idx + 1}. {source['source_file']} p.{source['page']} "
            f"{source['score']:.4f} {source['selection_reason']}"
            for idx, source in enumerate(record["retrieved_sources"])
        )
        lines.append(
            f"| {record['id']} | {record['question']} | "
            f"{', '.join(record['expected_source_keywords'])} | "
            f"{'HIT' if record['hit_at_top_k'] else 'MISS'} | {sources} |"
        )

    lines.extend(["", "## V2.1 Misses", ""])

    misses = [
        record
        for record in report["records"]
        if not record["hit_at_top_k"]
    ]

    if not misses:
        lines.append("V2.1 evidence-clean hybrid Top-3 无 MISS。")
    else:
        for record in misses:
            lines.append(f"- {record['id']}: {record['question']}")

    return "\n".join(lines) + "\n"


def main() -> None:
    v1_history = load_json(V1_HISTORY_PATH)
    v2_history = load_json(V2_HISTORY_PATH)
    agent = FLResearchAgent(load_generator=False)

    records = []
    hit_count = 0
    garbage_result_count = 0

    for case in EVAL_CASES:
        results = agent.retrieve(case["question"], top_k=TOP_K)
        hit = is_hit(results, case["expected_source_keywords"])

        if hit:
            hit_count += 1

        serialized_sources = serialize_sources(results)
        garbage_result_count += sum(
            1
            for source in serialized_sources
            if source["has_garbage_marker"]
        )

        records.append(
            {
                "id": case["id"],
                "question": case["question"],
                "expected_source_keywords": case["expected_source_keywords"],
                "hit_at_top_k": hit,
                "retrieved_sources": serialized_sources,
            }
        )

    multi_results = agent.retrieve(MULTI_ALGORITHM_QUESTION, top_k=TOP_K)
    multi_sources = serialize_sources(multi_results)
    has_fedprox_direct = any(
        source.get("selection_reason") == "direct_algorithm_source"
        and source.get("matched_algorithm") == "fedprox"
        for source in multi_sources
    )
    has_fedbn_direct = any(
        source.get("selection_reason") == "direct_algorithm_source"
        and source.get("matched_algorithm") == "fedbn"
        for source in multi_sources
    )

    security_results = agent.retrieve(SECURITY_AGGREGATION_QUESTION, top_k=TOP_K)
    security_status = agent.evaluate_evidence_status(
        SECURITY_AGGREGATION_QUESTION,
        security_results,
    )

    report = {
        "top_k": TOP_K,
        "index_version": agent.index_version,
        "index_path": str(agent.index_path),
        "historical_inputs": {
            "v1": str(V1_HISTORY_PATH),
            "v2": str(V2_HISTORY_PATH),
        },
        "metrics": {
            "v1_vector_history": metric_from_history(v1_history),
            "v2_title_aware_vector_history": metric_from_history(
                v2_history,
                "v2_title_aware_vector",
            ),
            "v2_1_evidence_clean_hybrid": summarize_metric(
                hit_count,
                len(EVAL_CASES),
            ),
        },
        "records": records,
        "garbage_check": {
            "patterns": ["<latexit", "sha1_base64", "/uni000"],
            "garbage_result_count": garbage_result_count,
        },
        "multi_algorithm_check": {
            "question": MULTI_ALGORITHM_QUESTION,
            "contains_fedprox_direct_source": has_fedprox_direct,
            "contains_fedbn_direct_source": has_fedbn_direct,
            "contains_both_direct_sources": has_fedprox_direct and has_fedbn_direct,
            "sources": multi_sources,
        },
        "security_aggregation_check": {
            "question": SECURITY_AGGREGATION_QUESTION,
            "evidence_status": security_status,
            "sources": serialize_sources(security_results),
        },
        "fedprox_route_check": {
            "question": FEDPROX_QUESTION,
            "route": route_question(FEDPROX_QUESTION),
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    OUTPUT_MD_PATH.write_text(
        build_markdown_report(report),
        encoding="utf-8",
    )

    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"JSON: {OUTPUT_JSON_PATH}")
    print(f"Markdown: {OUTPUT_MD_PATH}")


if __name__ == "__main__":
    main()
