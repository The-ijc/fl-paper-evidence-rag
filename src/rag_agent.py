from pathlib import Path

from context_builder import ContextBuilder
from evidence_cleaning import is_quality_evidence_text
from generator_backend import (
    DEVICE,
    GENERATOR_MODEL_NAME,
    OLLAMA_BASE_URL,
    OLLAMA_GENERATOR_MODEL_NAME,
    GeneratorBackend,
    OllamaGeneratorBackend,
    QwenGeneratorBackend,
    audit_answer_scope,
    audit_claim_attribution,
    validate_evidence_citations,
)
from retriever import (
    ALGORITHM_SOURCE_HINTS,
    DIRECT_SOURCE_MAX_SCORE_GAP,
    DIRECT_SOURCE_MIN_SCORE,
    EMBEDDING_MODEL_NAME,
    MAX_RESULTS_PER_SOURCE,
    PROCESSED_DIR,
    PROJECT_ROOT,
    SECURITY_AGGREGATION_TERMS,
    STATISTICAL_HETEROGENEITY_TERMS,
    V1_INDEX_PATH,
    V1_METADATA_PATH,
    V2_1_INDEX_PATH,
    V2_1_INDEX_VERSION,
    V2_1_METADATA_PATH,
    V2_INDEX_PATH,
    V2_INDEX_VERSION,
    V2_METADATA_PATH,
    Retriever,
    detect_algorithms,
    load_metadata,
    question_mentions_algorithm,
    resolve_index_paths,
)


INSUFFICIENT_EVIDENCE_ANSWER = (
    "当前知识库没有检索到足以支持该细节的直接论文证据，因此无法可靠回答。"
)
INVALID_ATTRIBUTION_ANSWER = (
    "The generated summary was withheld because its evidence citations "
    "could not be validated. Please inspect the retrieved evidence directly."
)
RETRIEVER_LEGACY = "legacy"
RETRIEVER_V3_1 = "v3_1"
SUPPORTED_RETRIEVERS = (RETRIEVER_LEGACY, RETRIEVER_V3_1)
GENERATOR_TRANSFORMERS = "transformers"
GENERATOR_OLLAMA = "ollama"
SUPPORTED_GENERATOR_BACKENDS = (GENERATOR_TRANSFORMERS, GENERATOR_OLLAMA)


def create_retriever(version: str):
    """Instantiate a retriever without changing either implementation."""
    if version == RETRIEVER_LEGACY:
        return Retriever()
    if version == RETRIEVER_V3_1:
        from retriever_v3_1 import RetrieverV31

        return RetrieverV31()
    raise ValueError(
        f"Unsupported retriever_version={version!r}; "
        f"expected one of {SUPPORTED_RETRIEVERS}"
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
    """Orchestrate retrieval, evidence checks, context, and generation."""

    def __init__(
        self,
        load_generator: bool = True,
        adapter_path: str | Path | None = None,
        retriever_version: str = RETRIEVER_LEGACY,
        generator_backend: str = GENERATOR_TRANSFORMERS,
        generator_model_name: str | None = None,
        ollama_base_url: str = OLLAMA_BASE_URL,
    ) -> None:
        self.retriever_version = retriever_version
        self.retriever = create_retriever(retriever_version)
        self.context_builder = ContextBuilder()
        self.generator: GeneratorBackend | None = None
        self.adapter_path = adapter_path
        self.generator_backend = generator_backend
        self.generator_model_name = generator_model_name
        self.ollama_base_url = ollama_base_url

        # Keep the existing public attributes available to evaluation scripts.
        self.index_path = self.retriever.index_path
        self.metadata_path = self.retriever.metadata_path
        self.index_version = self.retriever.index_version
        self.encoder = self.retriever.encoder
        self.index = self.retriever.index
        self.metadata = self.retriever.metadata

        self.tokenizer = None
        self.model = None

        if load_generator:
            self.load_generator()

        print(f"Agent 初始化完成，当前设备：{DEVICE}")
        print(f"当前索引版本：{self.index_version}")
        print(f"知识库文本块数量：{self.index.ntotal}")

    def load_generator(self) -> None:
        """延迟加载生成模型，便于检索评测不启动 LLM。"""
        if self.generator_backend == GENERATOR_TRANSFORMERS:
            backend = QwenGeneratorBackend(
                model_name=self.generator_model_name or GENERATOR_MODEL_NAME,
                adapter_path=self.adapter_path,
                device=DEVICE,
            )
        elif self.generator_backend == GENERATOR_OLLAMA:
            if self.adapter_path is not None:
                raise ValueError(
                    "adapter_path is supported only by the transformers "
                    "generator backend."
                )
            backend = OllamaGeneratorBackend(
                model_name=(
                    self.generator_model_name
                    or OLLAMA_GENERATOR_MODEL_NAME
                ),
                base_url=self.ollama_base_url,
            )
        else:
            raise ValueError(
                f"Unsupported generator_backend={self.generator_backend!r}; "
                f"expected one of {SUPPORTED_GENERATOR_BACKENDS}"
            )
        self.generator = backend

        model_info = backend.get_model_info()
        print(f"Generator backend: {self.generator_backend}")
        print(f"Generator model: {model_info['base_model']}")

        # Preserve access to the attributes exposed by the original agent.
        self.tokenizer = getattr(backend, "tokenizer", None)
        self.model = getattr(backend, "model", None)

    @staticmethod
    def get_algorithm_source_keywords(question: str) -> list[str]:
        return Retriever.get_algorithm_source_keywords(question)

    @staticmethod
    def source_matches_algorithm(item: dict, algorithm_name: str) -> bool:
        return Retriever.source_matches_algorithm(item, algorithm_name)

    @staticmethod
    def matches_source_hint(
        item: dict,
        source_keywords: list[str],
    ) -> bool:
        return Retriever.matches_source_hint(item, source_keywords)

    @staticmethod
    def build_query_for_embedding(question: str) -> str:
        return Retriever.build_query_for_embedding(question)

    @staticmethod
    def is_semantically_plausible_direct_source(
        item: dict,
        top_score: float,
    ) -> bool:
        return Retriever.is_semantically_plausible_direct_source(
            item,
            top_score,
        )

    @staticmethod
    def is_security_aggregation_detail_question(question: str) -> bool:
        return Retriever.is_security_aggregation_detail_question(question)

    def select_diverse_results(
        self,
        candidates: list[dict],
        top_k: int,
        matched_algorithms: list[str],
    ) -> list[dict]:
        return self.retriever.select_diverse_results(
            candidates=candidates,
            top_k=top_k,
            matched_algorithms=matched_algorithms,
        )

    def retrieve(self, question: str, top_k: int = 3) -> list[dict]:
        return self.retriever.retrieve(question, top_k=top_k)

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
            if self.retriever_version == RETRIEVER_V3_1:
                has_direct_evidence = any(
                    algorithm_name
                    in " ".join([
                        str(item.get("paper_id", "")),
                        str(item.get("title", "")),
                        str(item.get("source_file", "")),
                        str(item.get("text", "")),
                        " ".join(item.get("matched_entities", [])),
                    ]).casefold()
                    for item in results
                )
            else:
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

    def build_context(self, results: list[dict]) -> str:
        return self.context_builder.build(results)

    def generate_answer(
        self,
        question: str,
        route: str,
        context: str,
        max_new_tokens: int = 320,
    ) -> str:
        """让当前生成后端仅基于检索证据生成回答。"""
        if self.generator is None:
            return "Experimental local summary 未启用；请以检索证据为准。"

        return self.generator.generate(
            question=question,
            route=route,
            context=context,
            max_new_tokens=max_new_tokens,
        )

    @staticmethod
    def validate_generated_answer(
        answer: str,
        results: list[dict],
        question: str,
    ) -> dict:
        validation = validate_evidence_citations(
            answer,
            {f"E{rank}" for rank in range(1, len(results) + 1)},
        )
        attribution = audit_claim_attribution(answer, results)
        scope = audit_answer_scope(
            answer,
            results,
            detect_algorithms(question),
        )
        validation["claim_attribution"] = attribution
        validation["answer_scope"] = scope
        validation["is_valid"] = (
            validation["is_valid"]
            and attribution["is_valid"]
            and scope["is_valid"]
        )
        return validation

    def prepare_answer(
        self,
        question: str,
        top_k: int = 3,
    ) -> dict:
        """Retrieve and freeze the evidence needed for answer generation."""
        route = route_question(question)
        results = self.retrieve(question, top_k=top_k)
        evidence_status = self.evaluate_evidence_status(question, results)
        context = self.build_context(results)

        return {
            "question": question,
            "route": route,
            "sources": results,
            "evidence_status": evidence_status,
            "index_version": self.index_version,
            "index_path": str(self.index_path),
            "context": context,
            "top_k_requested": top_k,
        }

    def answer_prepared(
        self,
        prepared: dict,
        include_trace: bool = False,
    ) -> dict:
        """Generate from already-retrieved evidence without retrieving again."""
        question = prepared["question"]
        route = prepared["route"]
        results = prepared["sources"]
        evidence_status = prepared["evidence_status"]
        context = prepared["context"]
        model_invoked = evidence_status == "sufficient"
        citation_validation = None
        if not model_invoked:
            answer = INSUFFICIENT_EVIDENCE_ANSWER
        else:
            answer = self.generate_answer(
                question=question,
                route=route,
                context=context,
                max_new_tokens=220,
            )
            citation_validation = self.validate_generated_answer(
                answer,
                results,
                question,
            )
            if not citation_validation["is_valid"]:
                initial_validation = citation_validation
                answer = self.generator.revise(
                    question=question,
                    route=route,
                    context=context,
                    previous_answer=answer,
                    max_new_tokens=220,
                )
                citation_validation = self.validate_generated_answer(
                    answer,
                    results,
                    question,
                )
                citation_validation["attempts"] = 2
                citation_validation["initial_failure"] = {
                    key: value
                    for key, value in initial_validation.items()
                    if key != "allowed_ids"
                }
                if not citation_validation["is_valid"]:
                    answer = INVALID_ATTRIBUTION_ANSWER
            else:
                citation_validation["attempts"] = 1

        response = {
            "question": question,
            "route": route,
            "answer": answer,
            "sources": results,
            "evidence_status": evidence_status,
            "index_version": self.index_version,
            "index_path": str(self.index_path),
            "citation_validation": citation_validation,
        }
        if include_trace:
            generator_trace = None
            if self.generator is not None:
                messages = self.generator.build_messages(
                    question, route, context
                )
                generator_trace = self.generator.input_trace(
                    messages,
                    max_new_tokens=220,
                )
            response["trace"] = {
                "query": question,
                "retriever_version": self.retriever_version,
                "retriever_class": type(self.retriever).__name__,
                "top_k_requested": prepared["top_k_requested"],
                "retrieved": [
                    {
                        "rank": rank,
                        "chunk_id": item.get("chunk_id"),
                        "paper_id": item.get("paper_id"),
                        "title": item.get("title"),
                        "page": item.get("page"),
                        "score": item.get("score"),
                        "selection_reason": item.get("selection_reason"),
                    }
                    for rank, item in enumerate(results, start=1)
                ],
                "evidence_status": evidence_status,
                "gate_action": (
                    "invoke_generator" if model_invoked else "program_refusal"
                ),
                "context": context,
                "generator_input": generator_trace,
            }
        return response

    def ask(
        self,
        question: str,
        top_k: int = 3,
        include_trace: bool = False,
    ) -> dict:
        """完整流程：路由 -> 检索 -> 证据状态 -> 本地摘要。"""
        prepared = self.prepare_answer(question, top_k=top_k)
        return self.answer_prepared(prepared, include_trace=include_trace)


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
