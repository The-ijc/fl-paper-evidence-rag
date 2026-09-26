import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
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
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
INDEX_VERSION = "v3_1_hybrid"

PROFILE_DENSE_METADATA = "dense_metadata"
PROFILE_DENSE_BM25_RRF = "dense_bm25_rrf"
PROFILE_FULL = "full"

TOKEN_PATTERN = re.compile(
    r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*|[\u4e00-\u9fff]"
)
FED_ALIAS_PATTERN = re.compile(r"\bFed[A-Za-z0-9]{2,24}\b")

ALIAS_EXCLUSIONS = {
    "federated",
    "federation",
    "federal",
    "federating",
}
TITLE_ALIAS_EXCLUSIONS = {
    "about",
    "adaptive",
    "analysis",
    "approach",
    "data",
    "deep",
    "efficient",
    "federated",
    "federation",
    "framework",
    "learning",
    "method",
    "model",
    "network",
    "optimization",
    "privacy",
    "robust",
    "secure",
    "system",
    "towards",
    "using",
}
TITLE_STOPWORDS = TITLE_ALIAS_EXCLUSIONS | {
    "a",
    "an",
    "and",
    "at",
    "by",
    "for",
    "from",
    "in",
    "of",
    "on",
    "the",
    "through",
    "to",
    "via",
    "with",
}
ACRONYM_EXCLUSIONS = {
    "AI",
    "CNN",
    "CPU",
    "DL",
    "DNN",
    "FL",
    "GPU",
    "IID",
    "IOT",
    "LLM",
    "ML",
    "NLP",
    "SGD",
}
GENERIC_BACKGROUND_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"\bfederated learning(?: \(fl\))? is\b",
        r"\bfederated learning has been\b",
        r"\bdistributed machine learning\b",
        r"\bkeeping data local(?:ized)?\b",
        r"\bwithout sharing (?:the )?raw data\b",
        r"\bhas emerged as\b",
    ]
]
STATISTICAL_HETEROGENEITY_TERMS = [
    "统计异质",
    "statistical heterogeneity",
    "non-iid",
    "non iid",
    "nonidentical",
]


@dataclass(frozen=True)
class RetrievalConfig:
    dense_top_n: int = 30
    bm25_top_n: int = 30
    rrf_k: int = 60
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    max_results_per_paper: int = 2
    metadata_chunks_per_paper: int = 3
    metadata_entity_boost: float = 0.006
    title_overlap_boost: float = 0.003
    category_overlap_boost: float = 0.001
    query_specificity_boost: float = 0.002
    generic_background_penalty: float = 0.003
    entity_coverage_min_score_ratio: float = 0.35
    entity_coverage_max_dense_rank: int = 300


PROFILES = {
    PROFILE_DENSE_METADATA: {
        "use_bm25": False,
        "use_metadata": True,
        "use_specificity": False,
        "use_entity_coverage": False,
    },
    PROFILE_DENSE_BM25_RRF: {
        "use_bm25": True,
        "use_metadata": False,
        "use_specificity": False,
        "use_entity_coverage": False,
    },
    PROFILE_FULL: {
        "use_bm25": True,
        "use_metadata": True,
        "use_specificity": True,
        "use_entity_coverage": True,
    },
}


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def tokenize(text: str) -> list[str]:
    tokens = []
    for match in TOKEN_PATTERN.findall(text.lower()):
        tokens.append(match)
        if "-" in match:
            tokens.extend(part for part in match.split("-") if part)
    return tokens


def normalized_text(text: str) -> str:
    return " ".join(tokenize(text))


def title_tokens(title: str) -> set[str]:
    return {
        token
        for token in tokenize(title)
        if len(token) > 1 and token not in TITLE_STOPWORDS
    }


class BM25Index:
    """Small in-memory BM25 Okapi index with an inverted posting list."""

    def __init__(
        self,
        documents: list[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.document_count = len(documents)
        self.document_lengths = np.zeros(self.document_count, dtype=np.float32)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for document_id, document in enumerate(documents):
            term_counts = Counter(tokenize(document))
            self.document_lengths[document_id] = sum(term_counts.values())
            for term, frequency in term_counts.items():
                postings[term].append((document_id, frequency))

        self.average_document_length = float(
            self.document_lengths.mean()
        ) if self.document_count else 0.0
        self.postings = postings
        self.idf = {
            term: math.log(
                1.0
                + (
                    self.document_count
                    - len(term_postings)
                    + 0.5
                )
                / (len(term_postings) + 0.5)
            )
            for term, term_postings in postings.items()
        }

    def search(
        self,
        query: str,
        top_n: int,
    ) -> tuple[list[int], dict[int, int], dict[int, float]]:
        scores = np.zeros(self.document_count, dtype=np.float32)
        query_terms = Counter(tokenize(query))
        average_length = max(self.average_document_length, 1.0)

        for term, query_frequency in query_terms.items():
            term_postings = self.postings.get(term)
            if not term_postings:
                continue
            term_idf = self.idf[term]
            for document_id, term_frequency in term_postings:
                length_ratio = self.document_lengths[document_id] / average_length
                denominator = term_frequency + self.k1 * (
                    1.0 - self.b + self.b * length_ratio
                )
                scores[document_id] += (
                    term_idf
                    * term_frequency
                    * (self.k1 + 1.0)
                    / denominator
                    * query_frequency
                )

        if not np.any(scores > 0):
            return [], {}, {}

        top_n = min(top_n, self.document_count)
        candidate_ids = np.argpartition(scores, -top_n)[-top_n:]
        ordered_ids = candidate_ids[np.argsort(scores[candidate_ids])[::-1]]
        ordered = [
            int(document_id)
            for document_id in ordered_ids
            if scores[document_id] > 0
        ]
        ranks = {
            document_id: rank
            for rank, document_id in enumerate(ordered, start=1)
        }
        result_scores = {
            document_id: float(scores[document_id])
            for document_id in ordered
        }
        return ordered, ranks, result_scores


class RetrieverV31:
    """Dense + BM25 + metadata-aware retriever for the frozen V3 corpus."""

    def __init__(
        self,
        profile: str = PROFILE_FULL,
        config: RetrievalConfig | None = None,
    ) -> None:
        if profile not in PROFILES:
            raise ValueError(f"Unknown retrieval profile: {profile}")
        self.profile = profile
        self.config = config or RetrievalConfig()
        self.index_path = INDEX_PATH
        self.metadata_path = METADATA_PATH
        self.index_version = INDEX_VERSION

        self.metadata = load_jsonl(self.metadata_path)
        self.manifest = load_jsonl(MANIFEST_PATH)
        self.manifest_by_id = {
            item["paper_id"]: item for item in self.manifest
        }
        self.index = faiss.read_index(str(self.index_path))
        if self.index.ntotal != len(self.metadata):
            raise RuntimeError(
                "V3.1 requires one metadata record per FAISS vector: "
                f"vectors={self.index.ntotal}, metadata={len(self.metadata)}"
            )

        print("正在加载 V3.1 检索模型...")
        self.encoder = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device="cpu",
            local_files_only=True,
        )
        self.paper_to_vector_ids: dict[str, list[int]] = defaultdict(list)
        for vector_id, item in enumerate(self.metadata):
            self.paper_to_vector_ids[item["paper_id"]].append(vector_id)

        self.alias_to_papers, self.paper_to_aliases = self._build_alias_catalog()
        bm25_documents = [
            self._build_bm25_document(item) for item in self.metadata
        ]
        self.bm25 = BM25Index(
            bm25_documents,
            k1=self.config.bm25_k1,
            b=self.config.bm25_b,
        )
        self._query_cache: dict[str, dict] = {}

    @staticmethod
    def build_query_for_embedding(question: str) -> str:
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
    def _extract_title_aliases(title: str) -> set[str]:
        aliases = set()
        for token in re.findall(r"\b[A-Za-z][A-Za-z0-9-]{2,30}\b", title):
            token_lower = token.lower()
            if token_lower in TITLE_ALIAS_EXCLUSIONS:
                continue
            if token_lower.startswith("fed") and token_lower not in ALIAS_EXCLUSIONS:
                aliases.add(token_lower)
            elif token.isupper() and token.upper() not in ACRONYM_EXCLUSIONS:
                aliases.add(token_lower)

        if ":" in title:
            prefix = title.split(":", 1)[0].strip()
            prefix_tokens = tokenize(prefix)
            if (
                len(prefix_tokens) == 1
                and len(prefix_tokens[0]) >= 4
                and prefix_tokens[0] not in TITLE_ALIAS_EXCLUSIONS
            ):
                aliases.add(prefix_tokens[0])
        return aliases

    def _build_alias_catalog(
        self,
    ) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
        title_alias_candidates: dict[str, set[str]] = defaultdict(set)
        text_alias_counts: dict[str, Counter] = defaultdict(Counter)

        for paper in self.manifest:
            for alias in self._extract_title_aliases(paper["title"]):
                title_alias_candidates[alias].add(paper["paper_id"])

        for item in self.metadata:
            paper_id = item["paper_id"]
            for alias in FED_ALIAS_PATTERN.findall(item.get("text", "")):
                alias_lower = alias.lower()
                if alias_lower in ALIAS_EXCLUSIONS:
                    continue
                text_alias_counts[alias_lower][paper_id] += 1

        alias_to_papers: dict[str, set[str]] = {}
        all_aliases = set(title_alias_candidates) | set(text_alias_counts)
        for alias in all_aliases:
            title_matches = title_alias_candidates.get(alias, set())
            if title_matches:
                alias_to_papers[alias] = set(title_matches)
                continue

            counts = text_alias_counts.get(alias, Counter())
            candidates = [
                paper_id
                for paper_id, count in counts.items()
                if count >= 2 and paper_id in self.manifest_by_id
            ]
            if not candidates:
                continue
            earliest_year = min(
                int(self.manifest_by_id[paper_id]["year"])
                for paper_id in candidates
            )
            earliest = [
                paper_id
                for paper_id in candidates
                if int(self.manifest_by_id[paper_id]["year"]) == earliest_year
            ]
            best_count = max(counts[paper_id] for paper_id in earliest)
            alias_to_papers[alias] = {
                paper_id
                for paper_id in earliest
                if counts[paper_id] == best_count
            }

        paper_to_aliases: dict[str, set[str]] = defaultdict(set)
        for alias, paper_ids in alias_to_papers.items():
            for paper_id in paper_ids:
                paper_to_aliases[paper_id].add(alias)
        return alias_to_papers, paper_to_aliases

    def _build_bm25_document(self, item: dict) -> str:
        paper_id = item["paper_id"]
        aliases = " ".join(sorted(self.paper_to_aliases.get(paper_id, set())))
        secondary = " ".join(item.get("secondary_categories", []))
        title = item.get("title", "")
        category = item.get("category", "").replace("_", " ")
        return (
            f"{title} {title} {title} "
            f"{aliases} {aliases} "
            f"{category} {category} {secondary} "
            f"{item.get('text', '')}"
        )

    def detect_entities(self, question: str) -> list[dict]:
        query_tokens = set(tokenize(question))
        query_normalized = normalized_text(question)
        entities = []

        for alias in sorted(self.alias_to_papers, key=len, reverse=True):
            if alias in query_tokens:
                entities.append(
                    {
                        "entity": alias,
                        "match_type": "alias",
                        "paper_ids": sorted(self.alias_to_papers[alias]),
                        "confidence": 1.0,
                    }
                )

        for paper in self.manifest:
            paper_title_tokens = title_tokens(paper["title"])
            if not paper_title_tokens:
                continue
            coverage = len(paper_title_tokens.intersection(query_tokens)) / len(
                paper_title_tokens
            )
            title_normalized = normalized_text(paper["title"])
            exact_phrase = title_normalized in query_normalized
            if exact_phrase or (
                len(paper_title_tokens) >= 3 and coverage >= 0.8
            ):
                entities.append(
                    {
                        "entity": paper["title"],
                        "match_type": "title",
                        "paper_ids": [paper["paper_id"]],
                        "confidence": 1.0 if exact_phrase else coverage,
                    }
                )

        deduplicated = []
        seen = set()
        for entity in entities:
            key = (entity["match_type"], tuple(entity["paper_ids"]))
            if key in seen:
                continue
            seen.add(key)
            deduplicated.append(entity)
        return deduplicated

    def _query_state(self, question: str) -> dict:
        cached = self._query_cache.get(question)
        if cached is not None:
            return cached

        query_text = self.build_query_for_embedding(question)
        query_embedding = self.encoder.encode(
            [f"query: {query_text}"],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        query_embedding = np.asarray(query_embedding, dtype=np.float32)
        dense_scores, dense_indices = self.index.search(
            query_embedding,
            self.index.ntotal,
        )
        dense_order = [
            int(vector_id)
            for vector_id in dense_indices[0]
            if vector_id != -1
        ]
        dense_rank = {
            vector_id: rank
            for rank, vector_id in enumerate(dense_order, start=1)
        }
        dense_score = {
            int(vector_id): float(score)
            for score, vector_id in zip(dense_scores[0], dense_indices[0])
            if vector_id != -1
        }
        bm25_order, bm25_rank, bm25_scores = self.bm25.search(
            question,
            top_n=self.config.bm25_top_n,
        )
        state = {
            "query_tokens": set(tokenize(question)),
            "dense_order": dense_order,
            "dense_rank": dense_rank,
            "dense_score": dense_score,
            "bm25_order": bm25_order,
            "bm25_rank": bm25_rank,
            "bm25_score": bm25_scores,
            "entities": self.detect_entities(question),
        }
        self._query_cache[question] = state
        return state

    def _metadata_candidate_ids(self, state: dict) -> set[int]:
        candidate_ids = set()
        matched_papers = {
            paper_id
            for entity in state["entities"]
            for paper_id in entity["paper_ids"]
        }
        for paper_id in matched_papers:
            vector_ids = self.paper_to_vector_ids.get(paper_id, [])
            dense_sorted = sorted(
                vector_ids,
                key=lambda vector_id: state["dense_rank"].get(
                    vector_id,
                    10**9,
                ),
            )
            candidate_ids.update(
                dense_sorted[: self.config.metadata_chunks_per_paper]
            )
            bm25_sorted = sorted(
                (
                    vector_id
                    for vector_id in vector_ids
                    if vector_id in state["bm25_rank"]
                ),
                key=state["bm25_rank"].get,
            )
            candidate_ids.update(
                bm25_sorted[: self.config.metadata_chunks_per_paper]
            )
        return candidate_ids

    def _title_overlap(self, item: dict, query_tokens: set[str]) -> float:
        paper_title_tokens = title_tokens(item.get("title", ""))
        if not paper_title_tokens:
            return 0.0
        return len(paper_title_tokens.intersection(query_tokens)) / len(
            paper_title_tokens
        )

    @staticmethod
    def _category_overlap(item: dict, query_tokens: set[str]) -> float:
        categories = [item.get("category", "")] + item.get(
            "secondary_categories",
            [],
        )
        category_tokens = set(
            tokenize(" ".join(category.replace("_", " ") for category in categories))
        )
        if not category_tokens:
            return 0.0
        return len(category_tokens.intersection(query_tokens)) / len(
            category_tokens
        )

    def _query_specificity(self, item: dict, query_tokens: set[str]) -> float:
        content_tokens = set(tokenize(item.get("text", "")))
        weighted_query_terms = [
            (term, self.bm25.idf.get(term, 0.0))
            for term in query_tokens
            if term not in TITLE_STOPWORDS
        ]
        denominator = sum(weight for _, weight in weighted_query_terms)
        if denominator <= 0:
            return 0.0
        return sum(
            weight
            for term, weight in weighted_query_terms
            if term in content_tokens
        ) / denominator

    @staticmethod
    def _generic_background_count(text: str) -> int:
        return sum(bool(pattern.search(text)) for pattern in GENERIC_BACKGROUND_PATTERNS)

    def _rank_candidates(self, question: str, profile: str) -> tuple[list[dict], list[dict]]:
        options = PROFILES[profile]
        state = self._query_state(question)
        candidate_ids = set(
            state["dense_order"][: self.config.dense_top_n]
        )
        if options["use_bm25"]:
            candidate_ids.update(state["bm25_order"])
        if options["use_metadata"]:
            candidate_ids.update(self._metadata_candidate_ids(state))

        matched_papers = {
            paper_id
            for entity in state["entities"]
            for paper_id in entity["paper_ids"]
        }
        candidates = []
        for vector_id in candidate_ids:
            item = self.metadata[vector_id].copy()
            dense_rank = state["dense_rank"].get(vector_id)
            bm25_rank = state["bm25_rank"].get(vector_id)
            dense_rrf = 1.0 / (self.config.rrf_k + dense_rank)
            bm25_rrf = (
                1.0 / (self.config.rrf_k + bm25_rank)
                if options["use_bm25"] and bm25_rank is not None
                else 0.0
            )
            metadata_boost = 0.0
            title_overlap = self._title_overlap(item, state["query_tokens"])
            category_overlap = self._category_overlap(
                item,
                state["query_tokens"],
            )
            if options["use_metadata"]:
                if item["paper_id"] in matched_papers:
                    metadata_boost += self.config.metadata_entity_boost
                metadata_boost += (
                    self.config.title_overlap_boost * title_overlap
                )
                metadata_boost += (
                    self.config.category_overlap_boost * category_overlap
                )

            specificity = 0.0
            generic_penalty = 0.0
            if options["use_specificity"]:
                specificity = self._query_specificity(
                    item,
                    state["query_tokens"],
                )
                if (
                    item["paper_id"] not in matched_papers
                    and title_overlap < 0.5
                    and self._generic_background_count(item.get("text", ""))
                ):
                    generic_penalty = self.config.generic_background_penalty

            final_score = (
                dense_rrf
                + bm25_rrf
                + metadata_boost
                + self.config.query_specificity_boost * specificity
                - generic_penalty
            )
            item.update(
                {
                    "vector_id": vector_id,
                    "score": final_score,
                    "dense_score": state["dense_score"][vector_id],
                    "dense_rank": dense_rank,
                    "bm25_score": state["bm25_score"].get(vector_id, 0.0),
                    "bm25_rank": bm25_rank,
                    "rrf_score": dense_rrf + bm25_rrf,
                    "metadata_boost": metadata_boost,
                    "specificity_score": specificity,
                    "generic_penalty": generic_penalty,
                    "matched_entities": [
                        entity["entity"]
                        for entity in state["entities"]
                        if item["paper_id"] in entity["paper_ids"]
                    ],
                }
            )
            candidates.append(item)

        candidates.sort(
            key=lambda item: (
                item["score"],
                item["dense_score"],
            ),
            reverse=True,
        )
        return candidates, state["entities"]

    def _select_results(
        self,
        candidates: list[dict],
        entities: list[dict],
        top_k: int,
        use_entity_coverage: bool,
    ) -> list[dict]:
        quality_candidates = [
            item
            for item in candidates
            if is_quality_evidence_text(item.get("text", ""))
        ]
        if not quality_candidates:
            return []

        selected = []
        selected_chunk_ids = set()
        paper_counts: dict[str, int] = defaultdict(int)

        def add(item: dict, reason: str) -> bool:
            if item["chunk_id"] in selected_chunk_ids:
                return False
            paper_id = item["paper_id"]
            if paper_counts[paper_id] >= self.config.max_results_per_paper:
                return False
            result = item.copy()
            result["selection_reason"] = reason
            result["text"] = clean_evidence_preview(result["text"])
            selected.append(result)
            selected_chunk_ids.add(item["chunk_id"])
            paper_counts[paper_id] += 1
            return True

        for item in quality_candidates:
            if len(selected) >= top_k:
                break
            if paper_counts[item["paper_id"]] > 0:
                continue
            add(item, "hybrid_rank")

        for item in quality_candidates:
            if len(selected) >= top_k:
                break
            add(item, "hybrid_fill")

        if use_entity_coverage and len(entities) > 1 and top_k >= len(entities):
            top_score = quality_candidates[0]["score"]
            for entity in entities:
                entity_papers = set(entity["paper_ids"])
                if any(item["paper_id"] in entity_papers for item in selected):
                    continue
                entity_candidate = next(
                    (
                        item
                        for item in quality_candidates
                        if item["paper_id"] in entity_papers
                        and (
                            item["dense_rank"]
                            <= self.config.entity_coverage_max_dense_rank
                            or item["bm25_rank"] is not None
                        )
                        and item["score"]
                        >= top_score * self.config.entity_coverage_min_score_ratio
                    ),
                    None,
                )
                if entity_candidate is None:
                    continue
                replaceable = [
                    item
                    for item in selected
                    if not item.get("matched_entities")
                ]
                if not replaceable:
                    continue
                victim = min(replaceable, key=lambda item: item["score"])
                selected.remove(victim)
                selected_chunk_ids.remove(victim["chunk_id"])
                paper_counts[victim["paper_id"]] -= 1
                add(entity_candidate, "entity_coverage")

        selected.sort(key=lambda item: item["score"], reverse=True)
        return selected[:top_k]

    def retrieve(
        self,
        question: str,
        top_k: int = 3,
        profile: str | None = None,
    ) -> list[dict]:
        active_profile = profile or self.profile
        if active_profile not in PROFILES:
            raise ValueError(f"Unknown retrieval profile: {active_profile}")
        candidates, entities = self._rank_candidates(question, active_profile)
        return self._select_results(
            candidates,
            entities,
            top_k,
            use_entity_coverage=PROFILES[active_profile]["use_entity_coverage"],
        )

    def diagnose_expected_papers(
        self,
        question: str,
        expected_papers: list[str],
        profile: str = PROFILE_FULL,
    ) -> list[dict]:
        """Report candidate-generation facts without affecting retrieval."""
        state = self._query_state(question)
        ranked_candidates, _ = self._rank_candidates(question, profile)
        quality_candidates = [
            item
            for item in ranked_candidates
            if is_quality_evidence_text(item.get("text", ""))
        ]
        final_rank = {
            item["vector_id"]: rank
            for rank, item in enumerate(quality_candidates, start=1)
        }
        rrf_order = sorted(
            quality_candidates,
            key=lambda item: (item["rrf_score"], item["dense_score"]),
            reverse=True,
        )
        rrf_rank = {
            item["vector_id"]: rank
            for rank, item in enumerate(rrf_order, start=1)
        }
        entity_papers = {
            paper_id
            for entity in state["entities"]
            for paper_id in entity["paper_ids"]
        }
        diagnostics = []
        for paper_id in expected_papers:
            vector_ids = self.paper_to_vector_ids.get(paper_id, [])
            quality_vector_ids = [
                vector_id
                for vector_id in vector_ids
                if is_quality_evidence_text(
                    self.metadata[vector_id].get("text", "")
                )
            ]
            best_dense_rank = min(
                (
                    state["dense_rank"][vector_id]
                    for vector_id in quality_vector_ids
                ),
                default=None,
            )
            best_bm25_rank = min(
                (
                    state["bm25_rank"][vector_id]
                    for vector_id in quality_vector_ids
                    if vector_id in state["bm25_rank"]
                ),
                default=None,
            )
            metadata_match = paper_id in entity_papers
            in_candidate_pool = (
                best_dense_rank is not None
                and best_dense_rank <= self.config.dense_top_n
            ) or best_bm25_rank is not None or metadata_match
            candidate_vector_ids = [
                vector_id
                for vector_id in quality_vector_ids
                if vector_id in final_rank
            ]
            best_rrf_rank = min(
                (rrf_rank[vector_id] for vector_id in candidate_vector_ids),
                default=None,
            )
            best_final_rank = min(
                (final_rank[vector_id] for vector_id in candidate_vector_ids),
                default=None,
            )
            diagnostics.append(
                {
                    "paper_id": paper_id,
                    "indexed_chunk_count": len(vector_ids),
                    "quality_chunk_count": len(quality_vector_ids),
                    "best_dense_rank": best_dense_rank,
                    "best_bm25_rank": best_bm25_rank,
                    "metadata_entity_match": metadata_match,
                    "in_v3_1_candidate_pool": in_candidate_pool,
                    "best_rrf_rank": best_rrf_rank,
                    "best_final_rank": best_final_rank,
                }
            )
        return diagnostics


# Keep the familiar import shape available for callers that swap retriever modules.
Retriever = RetrieverV31
