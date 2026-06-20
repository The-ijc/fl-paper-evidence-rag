import json
import sys
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from rag_agent import (
    EMBEDDING_MODEL_NAME,
    FLResearchAgent,
    V1_INDEX_PATH,
    V1_METADATA_PATH,
    V2_INDEX_PATH,
    V2_METADATA_PATH,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"

LEGACY_V1_OUTPUT_PATH = RESULTS_DIR / "retrieval_eval_top3.json"
OUTPUT_JSON_PATH = RESULTS_DIR / "retrieval_eval_v2_comparison.json"
OUTPUT_MD_PATH = RESULTS_DIR / "retrieval_eval_v2_comparison.md"

TOP_K = 3

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


# 每道题都对应一篇应该被检索到的核心论文或综述证据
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


def load_metadata(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def source_matches(source_file: str, keywords: list[str]) -> bool:
    source_lower = source_file.lower()
    return any(keyword in source_lower for keyword in keywords)


def search_vector(
    encoder: SentenceTransformer,
    index: faiss.Index,
    metadata: list[dict],
    question: str,
    top_k: int,
) -> list[dict]:
    query_embedding = encoder.encode(
        [f"query: {question}"],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32,
    )

    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, vector_id in zip(scores[0], indices[0]):
        if vector_id == -1:
            continue

        item = metadata[vector_id].copy()
        item["score"] = float(score)
        item["selection_reason"] = "semantic"
        results.append(item)

    return results


def serialize_sources(results: list[dict]) -> list[dict]:
    return [
        {
            "source_file": item["source_file"],
            "page": item["page"],
            "score": round(float(item["score"]), 4),
            "chunk_id": item.get("chunk_id"),
            "selection_reason": item.get("selection_reason", "semantic"),
            "semantic_rank": item.get("semantic_rank"),
        }
        for item in results
    ]


def is_hit(results: list[dict], expected_keywords: list[str]) -> bool:
    return any(
        source_matches(
            source_file=item["source_file"],
            keywords=expected_keywords,
        )
        for item in results
    )


def summarize_metric(records: list[dict], key: str) -> dict:
    hit_count = sum(1 for record in records if record[key]["hit_at_top_k"])
    total = len(records)

    return {
        "hit_count": hit_count,
        "total_cases": total,
        "hit_rate": round(hit_count / total, 4),
    }


def format_hit(hit: bool) -> str:
    return "HIT" if hit else "MISS"


def build_markdown_report(report: dict) -> str:
    metrics = report["metrics"]
    records = report["records"]

    lines = [
        "# Retrieval V2 Comparison",
        "",
        "说明：V2 混合检索包含标题感知索引、查询补充和算法原论文优先规则重排，不能与纯向量检索混为一谈。",
        "",
        "## Metrics",
        "",
        "| Metric | Hit Count | Total | Hit Rate |",
        "| --- | ---: | ---: | ---: |",
    ]

    for key, label in [
        ("v1_vector", "V1 pure vector Top-3"),
        ("v2_title_aware_vector", "V2 title-aware pure vector Top-3"),
        ("v2_hybrid", "V2 hybrid Top-3"),
    ]:
        metric = metrics[key]
        lines.append(
            f"| {label} | {metric['hit_count']} | "
            f"{metric['total_cases']} | {metric['hit_rate']:.1%} |"
        )

    lines.extend(
        [
            "",
            "## Per-Case Results",
            "",
            "| ID | Question | Expected | V1 Vector | V2 Vector | V2 Hybrid | Hybrid Top-3 Sources |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for record in records:
        hybrid_sources = "<br>".join(
            f"{idx + 1}. {source['source_file']} p.{source['page']} "
            f"{source['score']:.4f} {source['selection_reason']}"
            for idx, source in enumerate(record["v2_hybrid"]["retrieved_sources"])
        )

        lines.append(
            "| {id} | {question} | {expected} | {v1} | {v2} | {hybrid} | {sources} |".format(
                id=record["id"],
                question=record["question"],
                expected=", ".join(record["expected_source_keywords"]),
                v1=format_hit(record["v1_vector"]["hit_at_top_k"]),
                v2=format_hit(record["v2_title_aware_vector"]["hit_at_top_k"]),
                hybrid=format_hit(record["v2_hybrid"]["hit_at_top_k"]),
                sources=hybrid_sources,
            )
        )

    miss_records = [
        record
        for record in records
        if not record["v2_hybrid"]["hit_at_top_k"]
    ]

    lines.extend(["", "## V2 Hybrid Misses", ""])

    if not miss_records:
        lines.append("V2 混合检索 Top-3 无 MISS。")
    else:
        for record in miss_records:
            lines.append(
                f"- {record['id']}: {record['question']} "
                f"(expected: {', '.join(record['expected_source_keywords'])})"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    if not V1_INDEX_PATH.exists():
        raise FileNotFoundError(f"找不到 V1 索引文件：{V1_INDEX_PATH}")

    if not V1_METADATA_PATH.exists():
        raise FileNotFoundError(f"找不到 V1 元数据文件：{V1_METADATA_PATH}")

    if not V2_INDEX_PATH.exists():
        raise FileNotFoundError(f"找不到 V2 索引文件：{V2_INDEX_PATH}")

    if not V2_METADATA_PATH.exists():
        raise FileNotFoundError(f"找不到 V2 元数据文件：{V2_METADATA_PATH}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("正在加载 Embedding 模型...")
    encoder = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device="cpu",
    )

    v1_index = faiss.read_index(str(V1_INDEX_PATH))
    v1_metadata = load_metadata(V1_METADATA_PATH)

    v2_index = faiss.read_index(str(V2_INDEX_PATH))
    v2_metadata = load_metadata(V2_METADATA_PATH)

    hybrid_agent = FLResearchAgent(load_generator=False)

    print(f"V1 向量数：{v1_index.ntotal}")
    print(f"V2 向量数：{v2_index.ntotal}")
    print(f"开始进行 Top-{TOP_K} 检索评测...\n")

    records = []

    for case in EVAL_CASES:
        v1_results = search_vector(
            encoder=encoder,
            index=v1_index,
            metadata=v1_metadata,
            question=case["question"],
            top_k=TOP_K,
        )
        v2_results = search_vector(
            encoder=encoder,
            index=v2_index,
            metadata=v2_metadata,
            question=case["question"],
            top_k=TOP_K,
        )
        hybrid_results = hybrid_agent.retrieve(
            question=case["question"],
            top_k=TOP_K,
        )

        record = {
            "id": case["id"],
            "question": case["question"],
            "expected_source_keywords": case["expected_source_keywords"],
            "v1_vector": {
                "hit_at_top_k": is_hit(
                    v1_results,
                    case["expected_source_keywords"],
                ),
                "retrieved_sources": serialize_sources(v1_results),
            },
            "v2_title_aware_vector": {
                "hit_at_top_k": is_hit(
                    v2_results,
                    case["expected_source_keywords"],
                ),
                "retrieved_sources": serialize_sources(v2_results),
            },
            "v2_hybrid": {
                "hit_at_top_k": is_hit(
                    hybrid_results,
                    case["expected_source_keywords"],
                ),
                "retrieved_sources": serialize_sources(hybrid_results),
            },
        }
        records.append(record)

        print("=" * 90)
        print(
            f"{case['id']} | "
            f"V1={format_hit(record['v1_vector']['hit_at_top_k'])} | "
            f"V2={format_hit(record['v2_title_aware_vector']['hit_at_top_k'])} | "
            f"Hybrid={format_hit(record['v2_hybrid']['hit_at_top_k'])}"
        )
        print("问题：", case["question"])

        for rank, item in enumerate(hybrid_results, start=1):
            print(
                f"Hybrid Top {rank}: "
                f"{item['source_file']} "
                f"| p.{item['page']} "
                f"| {item['score']:.4f} "
                f"| {item.get('selection_reason', 'semantic')}"
            )

    report = {
        "top_k": TOP_K,
        "note": "V2 hybrid includes title-aware embeddings, query expansion for statistical heterogeneity, and rule-based reranking for direct algorithm sources. It should not be compared as pure vector retrieval.",
        "legacy_v1_result_preserved": str(LEGACY_V1_OUTPUT_PATH),
        "paths": {
            "v1_index": str(V1_INDEX_PATH),
            "v1_metadata": str(V1_METADATA_PATH),
            "v2_index": str(V2_INDEX_PATH),
            "v2_metadata": str(V2_METADATA_PATH),
        },
        "metrics": {
            "v1_vector": summarize_metric(records, "v1_vector"),
            "v2_title_aware_vector": summarize_metric(
                records,
                "v2_title_aware_vector",
            ),
            "v2_hybrid": summarize_metric(records, "v2_hybrid"),
        },
        "records": records,
    }

    OUTPUT_JSON_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    OUTPUT_MD_PATH.write_text(
        build_markdown_report(report),
        encoding="utf-8",
    )

    metrics = report["metrics"]

    print("\n" + "=" * 90)
    print(
        "V1 纯向量 Top-3："
        f"{metrics['v1_vector']['hit_count']}/{metrics['v1_vector']['total_cases']} "
        f"= {metrics['v1_vector']['hit_rate']:.1%}"
    )
    print(
        "V2 标题感知纯向量 Top-3："
        f"{metrics['v2_title_aware_vector']['hit_count']}/"
        f"{metrics['v2_title_aware_vector']['total_cases']} "
        f"= {metrics['v2_title_aware_vector']['hit_rate']:.1%}"
    )
    print(
        "V2 混合检索 Top-3："
        f"{metrics['v2_hybrid']['hit_count']}/{metrics['v2_hybrid']['total_cases']} "
        f"= {metrics['v2_hybrid']['hit_rate']:.1%}"
    )
    print(f"详细 JSON 已保存：{OUTPUT_JSON_PATH}")
    print(f"Markdown 报告已保存：{OUTPUT_MD_PATH}")
    print("=" * 90)


if __name__ == "__main__":
    main()
