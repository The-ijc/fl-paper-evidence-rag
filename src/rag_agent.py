import json
from pathlib import Path

import faiss
import numpy as np
import torch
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
GENERATOR_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_RESULTS_PER_SOURCE = 2
DIRECT_SOURCE_MIN_SCORE = 0.68
DIRECT_SOURCE_MAX_SCORE_GAP = 0.16
INSUFFICIENT_EVIDENCE_ANSWER = "当前知识库没有检索到足以支持该细节的直接论文证据，因此无法可靠回答。"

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


def route_question(question: str) -> str:
    """
    明确算法原理问题优先归为 concept。
    只有明显询问实验指标、曲线、设置或消融时才归为 experiment。
    """
    question_lower = question.lower()

    experiment_keywords = [
        "实验", "实验设置", "实验结果", "准确率", "accuracy",
        "收敛曲线", "曲线", "alpha", "dirichlet",
        "消融", "ablation", "通信成本", "communication cost",
        "指标", "benchmark", "dataset", "数据集",
    ]

    paper_keywords = [
        "论文", "paper", "作者", "section", "公式", "原文",
    ]

    if any(keyword in question_lower for keyword in experiment_keywords):
        return "experiment"

    if question_mentions_algorithm(question_lower):
        return "concept"

    if any(keyword in question_lower for keyword in paper_keywords):
        return "paper"

    return "concept"


class FLResearchAgent:
    def __init__(self, load_generator: bool = True) -> None:
        self.index_path, self.metadata_path, self.index_version = resolve_index_paths()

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

        self.tokenizer = None
        self.model = None

        if load_generator:
            self.load_generator()

        print(f"Agent 初始化完成，当前设备：{DEVICE}")
        print(f"当前索引版本：{self.index_version}")
        print(f"知识库文本块数量：{self.index.ntotal}")

    def load_generator(self) -> None:
        """延迟加载生成模型，便于检索评测不启动 LLM。"""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print("正在加载回答模型...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            GENERATOR_MODEL_NAME
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            GENERATOR_MODEL_NAME,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        ).to(DEVICE)

        self.model.eval()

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

        if any(term in question_lower for term in STATISTICAL_HETEROGENEITY_TERMS):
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
            for term in ["细节", "detail", "实现", "implementation", "协议", "protocol"]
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

            selected_item["text"] = clean_evidence_preview(selected_item["text"])
            selected.append(selected_item)
            selected_chunk_ids.add(item["chunk_id"])
            source_counts[source_file] = source_counts.get(source_file, 0) + 1
            return True

        # 多算法时，先给每个明确算法留一条直接论文证据。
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

        # 单算法且仍有空间时，最多补充第二条同论文直接证据。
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

        # 优先补充不同来源的语义结果。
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

        # 来源数量不足时，再允许同一来源的第二条结果。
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

    def evaluate_evidence_status(
        self,
        question: str,
        results: list[dict],
    ) -> str:
        if self.is_security_aggregation_detail_question(question):
            return "insufficient"

        if not results:
            return "insufficient"

        matched_algorithms = detect_algorithms(question)

        for algorithm_name in matched_algorithms:
            has_direct_evidence = any(
                item.get("selection_reason") == "direct_algorithm_source"
                and item.get("matched_algorithm") == algorithm_name
                for item in results
            )

            if not has_direct_evidence:
                return "insufficient"

        if not any(
            is_quality_evidence_text(item.get("text", ""))
            for item in results
        ):
            return "insufficient"

        return "sufficient"

    @staticmethod
    def build_context(results: list[dict]) -> str:
        context_parts = []

        for rank, item in enumerate(results, start=1):
            source = item["source_file"]
            page = item["page"]
            score = item.get("score", 0.0)
            reason = item.get("selection_reason", "semantic")
            text = clean_evidence_preview(item["text"])[:850]

            context_parts.append(
                f"[证据 {rank}]\n"
                f"来源：{source}，第 {page} 页\n"
                f"相似度：{score:.4f}\n"
                f"选择原因：{reason}\n"
                f"内容：{text}"
            )

        return "\n\n".join(context_parts)

    def generate_answer(
        self,
        question: str,
        route: str,
        context: str,
        max_new_tokens: int = 320,
    ) -> str:
        """让 Qwen 仅基于检索证据生成回答。"""
        if self.tokenizer is None or self.model is None:
            return "Experimental local summary 未启用；请以检索证据为准。"

        system_prompt = f"""
你是一名严谨的联邦学习研究助手。

当前问题类型：{route}

请严格根据“检索证据”回答用户问题。
规则：
1. 只基于检索证据回答，不使用证据外知识补全机制、作者、页码或实验数字。
2. 证据不足时，明确说明“当前检索证据不足以确认该细节”。
3. 不要编造论文名称、作者、页码、公式编号、实验设置或算法机制。
4. 回答先给结论，再给 2 到 3 点机制解释。
5. 对 FedAvg、FedProx、SCAFFOLD 等方法，区分客户端本地训练机制与服务器聚合机制。
6. 使用清晰中文，必要时保留 FedAvg、FedProx、SCAFFOLD、Non-IID、client drift 等英文术语。
7. 不要在正文中虚构引用编号；来源由系统在回答后统一展示。
""".strip()

        user_prompt = f"""
用户问题：
{question}

检索证据：
{context}

请基于上述证据回答。
""".strip()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated_ids = output_ids[:, inputs.input_ids.shape[1]:]

        return self.tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True,
        ).strip()

    def ask(self, question: str, top_k: int = 3) -> dict:
        """完整流程：路由 -> 检索 -> 证据状态 -> 本地摘要。"""
        route = route_question(question)
        results = self.retrieve(question, top_k=top_k)
        evidence_status = self.evaluate_evidence_status(question, results)

        if evidence_status == "insufficient":
            answer = INSUFFICIENT_EVIDENCE_ANSWER
        else:
            context = self.build_context(results)
            answer = self.generate_answer(
                question=question,
                route=route,
                context=context,
                max_new_tokens=220,
            )

        return {
            "question": question,
            "route": route,
            "answer": answer,
            "sources": results,
            "evidence_status": evidence_status,
            "index_version": self.index_version,
            "index_path": str(self.index_path),
        }


if __name__ == "__main__":
    agent = FLResearchAgent()

    question = "FedProx 为什么能够缓解 Non-IID 数据下的 client drift？"
    result = agent.ask(question, top_k=3)

    print("\n" + "=" * 90)
    print("问题：")
    print(result["question"])
    print("\n路由类型：")
    print(result["route"])
    print("\n证据状态：")
    print(result["evidence_status"])
    print("\n回答：")
    print(result["answer"])
    print("\n来源证据：")

    for rank, source in enumerate(result["sources"], start=1):
        print("-" * 90)
        print(
            f"[{rank}] {source['source_file']} "
            f"| 第 {source['page']} 页 "
            f"| 相似度 {source['score']:.4f} "
            f"| selection_reason={source.get('selection_reason', 'semantic')}"
        )
        print(source["text"][:350])
