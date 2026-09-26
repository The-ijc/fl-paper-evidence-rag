import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from evidence_cleaning import clean_evidence_preview, is_quality_evidence_text


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "knowledge" / "processed"

V1_INDEX_PATH = PROCESSED_DIR / "fl_papers.faiss"
V1_METADATA_PATH = PROCESSED_DIR / "fl_papers_metadata.jsonl"

V2_INDEX_VERSION = "v2_title_aware"
V2_INDEX_PATH = PROCESSED_DIR / "fl_papers_v2_title_aware.faiss"
V2_METADATA_PATH = PROCESSED_DIR / "fl_papers_v2_title_aware_metadata.jsonl"

V2_1_INDEX_VERSION = "v2_1_evidence_clean"
V2_1_INDEX_PATH = PROCESSED_DIR / "fl_papers_v2_evidence_clean.faiss"
V2_1_METADATA_PATH = PROCESSED_DIR / "fl_papers_v2_evidence_clean_metadata.jsonl"

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"

MAX_RESULTS_PER_SOURCE = 2
DIRECT_SOURCE_MIN_SCORE = 0.68
DIRECT_SOURCE_MAX_SCORE_GAP = 0.16

ALGORITHM_SOURCE_HINTS = {
    "fedavg": ["fedavg"],
    "fedprox": ["fedprox"],
    "scaffold": ["scaffold"],
    "fednova": ["fednova"],
    "fedbn": ["fedbn"],
    "ditto": ["ditto"],
    "fedproto": ["fedproto"],
    "feddf": ["feddf"],
    "fedasync": ["fedasync"],
}

STATISTICAL_HETEROGENEITY_TERMS = [
    "统计异质",
    "statistical heterogeneity",
    "non-iid",
    "non iid",
    "nonidentical",
]

SECURITY_AGGREGATION_TERMS = [
    "安全聚合",
    "secure aggregation",
    "生产系统",
    "production",
    "协议细节",
    "protocol detail",
    "密钥",
    "key exchange",
]


def load_metadata(path: Path) -> list[dict]:
    """读取与 FAISS 向量编号一一对应的 metadata。"""
    with open(path, "r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def resolve_index_paths() -> tuple[Path, Path, str]:
    """V2.1 evidence-clean -> V2 title-aware -> V1."""
    if V2_1_INDEX_PATH.exists() and V2_1_METADATA_PATH.exists():
        return V2_1_INDEX_PATH, V2_1_METADATA_PATH, V2_1_INDEX_VERSION

    if V2_INDEX_PATH.exists() and V2_METADATA_PATH.exists():
        return V2_INDEX_PATH, V2_METADATA_PATH, V2_INDEX_VERSION

    return V1_INDEX_PATH, V1_METADATA_PATH, "v1_text_only"


def detect_algorithms(question: str) -> list[str]:
    question_lower = question.lower()
    return [
        algorithm_name
        for algorithm_name in ALGORITHM_SOURCE_HINTS
        if algorithm_name in question_lower
    ]


def question_mentions_algorithm(question_lower: str) -> bool:
    return any(
        algorithm_name in question_lower
        for algorithm_name in ALGORITHM_SOURCE_HINTS
    )


class Retriever:
    """Load the paper index and return ranked, quality-filtered evidence."""

    def __init__(self) -> None:
        self.index_path, self.metadata_path, self.index_version = (
            resolve_index_paths()
        )

        if not self.index_path.exists():
            raise FileNotFoundError(
                f"没有找到 FAISS 索引：{self.index_path}\n"
                "请先运行 05_build_faiss_index.py。"
            )

        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"没有找到索引元数据：{self.metadata_path}"
            )

        print("正在加载检索模型...")
        self.encoder = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device="cpu",
        )
        self.index = faiss.read_index(str(self.index_path))
        self.metadata = load_metadata(self.metadata_path)

    @staticmethod
    def get_algorithm_source_keywords(question: str) -> list[str]:
        matched_keywords = []

        for algorithm_name in detect_algorithms(question):
            matched_keywords.extend(ALGORITHM_SOURCE_HINTS[algorithm_name])

        return list(dict.fromkeys(matched_keywords))

    @staticmethod
    def source_matches_algorithm(item: dict, algorithm_name: str) -> bool:
        source_name = (
            f"{item.get('source_file', '')} "
            f"{item.get('source_stem', '')}"
        ).lower()

        return any(
            keyword in source_name
            for keyword in ALGORITHM_SOURCE_HINTS[algorithm_name]
        )

    @staticmethod
    def matches_source_hint(
        item: dict,
        source_keywords: list[str],
    ) -> bool:
        if not source_keywords:
            return False

        source_name = (
            f"{item.get('source_file', '')} "
            f"{item.get('source_stem', '')}"
        ).lower()

        return any(keyword in source_name for keyword in source_keywords)

    @staticmethod
    def build_query_for_embedding(question: str) -> str:
        """
        对中文统计异质性问题补充英文检索词。
        这只用于 agent 的混合检索，不计入纯向量指标。
        """
        question_lower = question.lower()

        if any(
            term in question_lower
            for term in STATISTICAL_HETEROGENEITY_TERMS
        ):
            return (
                f"{question} statistical heterogeneity non-IID "
                "unbalanced data label distribution feature distribution "
                "quantity skew concept drift clients"
            )

        return question

    @staticmethod
    def is_semantically_plausible_direct_source(
        item: dict,
        top_score: float,
    ) -> bool:
        score = float(item.get("score", 0.0))

        return (
            score >= DIRECT_SOURCE_MIN_SCORE
            and score >= top_score - DIRECT_SOURCE_MAX_SCORE_GAP
        )

    @staticmethod
    def is_security_aggregation_detail_question(question: str) -> bool:
        question_lower = question.lower()
        has_security_term = any(
            term in question_lower
            for term in SECURITY_AGGREGATION_TERMS
        )
        asks_detail = any(
            term in question_lower
            for term in [
                "细节",
                "detail",
                "实现",
                "implementation",
                "协议",
                "protocol",
            ]
        )

        return has_security_term and asks_detail

    def select_diverse_results(
        self,
        candidates: list[dict],
        top_k: int,
        matched_algorithms: list[str],
    ) -> list[dict]:
        """
        单算法问题优先对应原论文；多算法问题优先覆盖每个明确算法。
        所有直接原论文证据仍需通过语义阈值和质量过滤。
        """
        quality_candidates = [
            item
            for item in candidates
            if is_quality_evidence_text(item.get("text", ""))
        ]

        if not quality_candidates:
            return []

        selected = []
        selected_chunk_ids = set()
        source_counts: dict[str, int] = {}
        top_score = float(quality_candidates[0]["score"])
        semantic_top_chunk_ids = {
            item["chunk_id"]
            for item in quality_candidates[:top_k]
        }

        def add_item(
            item: dict,
            reason: str,
            matched_algorithm: str | None = None,
        ) -> bool:
            source_file = item["source_file"]

            if item["chunk_id"] in selected_chunk_ids:
                return False

            if source_counts.get(source_file, 0) >= MAX_RESULTS_PER_SOURCE:
                return False

            selected_item = item.copy()
            selected_item["selection_reason"] = reason

            if matched_algorithm:
                selected_item["matched_algorithm"] = matched_algorithm

            selected_item["text"] = clean_evidence_preview(
                selected_item["text"]
            )
            selected.append(selected_item)
            selected_chunk_ids.add(item["chunk_id"])
            source_counts[source_file] = source_counts.get(source_file, 0) + 1
            return True

        for algorithm_name in matched_algorithms:
            if len(selected) >= top_k:
                break

            for item in quality_candidates:
                if not self.source_matches_algorithm(item, algorithm_name):
                    continue

                if not self.is_semantically_plausible_direct_source(
                    item=item,
                    top_score=top_score,
                ):
                    continue

                if add_item(
                    item=item,
                    reason="direct_algorithm_source",
                    matched_algorithm=algorithm_name,
                ):
                    break

        if len(matched_algorithms) == 1:
            algorithm_name = matched_algorithms[0]

            for item in quality_candidates:
                if len(selected) >= min(2, top_k):
                    break

                if not self.source_matches_algorithm(item, algorithm_name):
                    continue

                if not self.is_semantically_plausible_direct_source(
                    item=item,
                    top_score=top_score,
                ):
                    continue

                add_item(
                    item=item,
                    reason="direct_algorithm_source",
                    matched_algorithm=algorithm_name,
                )

        for item in quality_candidates:
            if len(selected) >= top_k:
                break

            if item["source_file"] in source_counts:
                continue

            reason = (
                "semantic"
                if item["chunk_id"] in semantic_top_chunk_ids
                else "diversity_fill"
            )
            add_item(item, reason)

        for item in quality_candidates:
            if len(selected) >= top_k:
                break

            reason = (
                "semantic"
                if item["chunk_id"] in semantic_top_chunk_ids
                else "diversity_fill"
            )
            add_item(item, reason)

        return selected

    def retrieve(self, question: str, top_k: int = 3) -> list[dict]:
        """根据问题检索论文证据，并优先匹配用户明确提到的算法论文。"""
        query_text = self.build_query_for_embedding(question)

        query_embedding = self.encoder.encode(
            [f"query: {query_text}"],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        query_embedding = np.asarray(query_embedding, dtype=np.float32)
        candidate_k = self.index.ntotal

        scores, indices = self.index.search(query_embedding, candidate_k)
        candidates = []

        for semantic_rank, (score, vector_id) in enumerate(
            zip(scores[0], indices[0]),
            start=1,
        ):
            if vector_id == -1:
                continue

            item = self.metadata[vector_id].copy()
            item["score"] = float(score)
            item["semantic_rank"] = semantic_rank
            candidates.append(item)

        return self.select_diverse_results(
            candidates=candidates,
            top_k=top_k,
            matched_algorithms=detect_algorithms(question),
        )
