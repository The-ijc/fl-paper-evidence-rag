"""Build a balanced Evidence-First SFT dataset from the frozen V3 corpus."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Iterable

import torch

from context_builder import ContextBuilder
from evidence_cleaning import is_quality_evidence_text
from sft_pipeline import (
    INSUFFICIENT_PHRASE,
    MODEL_NAME,
    build_system_prompt,
    build_user_prompt,
    infer_runtime_route,
    apply_chat_template_ids,
    resolve_model_source,
    token_length_statistics,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "knowledge" / "papers_manifest.jsonl"
METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "knowledge"
    / "processed"
    / "v3_100papers"
    / "fl_papers_v3_100papers_metadata.jsonl"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "sft" / "evidence_first_1500"
)

SEED = 20260924
SPLIT_PAPER_COUNTS = {"train": 3, "val": 1, "test": 1}
SUFFICIENT_PER_PAPER = {"train": 15, "val": 5, "test": 6}
INSUFFICIENT_PER_PAPER = {"train": 5, "val": 2, "test": 2}
QUESTION_TYPES = (
    "definition",
    "method mechanism",
    "motivation",
    "problem addressed",
    "key design",
    "comparison",
    "advantage",
    "limitation",
    "optimization behavior",
    "privacy or security mechanism",
    "heterogeneity handling",
    "communication mechanism",
)
REFUSAL_ANSWER = f"{INSUFFICIENT_PHRASE}，因此无法可靠回答该问题。"
SEMANTIC_MODEL_NAME = "intfloat/multilingual-e5-small"
SEMANTIC_OVERLAP_THRESHOLD = 0.80

SKIP_PATTERNS = re.compile(
    r"\b(?:references|bibliography|acknowledg(?:e)?ments?|copyright|"
    r"all rights reserved|author information|corresponding author)\b",
    flags=re.IGNORECASE,
)
INFORMATION_TERMS = re.compile(
    r"\b(?:we propose|we present|our method|our approach|algorithm|objective|"
    r"optimization|aggregate|aggregation|client|server|heterogen|privacy|"
    r"security|communication|convergence|experiment|results?|outperform|"
    r"limitation|challenge|problem|mechanism|personaliz|robust|attack|"
    r"framework|protocol|theorem|gradient|parameter|model update)\b",
    flags=re.IGNORECASE,
)
METHOD_PATTERN = re.compile(
    r"\b(?:Fed(?!erat(?:ed|ion))[A-Za-z0-9+_-]{2,}|SCAFFOLD|MOON|Ditto|FedAvg|FedProx|"
    r"FedNova|FedBN|FedDF|FedAsync|FedProto|FedOpt|FedAdam|FedYogi)\b",
    flags=re.IGNORECASE,
)
WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9+_-]{2,}")
STOPWORDS = {
    "the", "and", "for", "that", "with", "from", "this", "are", "was",
    "were", "have", "has", "into", "using", "used", "model", "models",
    "method", "methods", "federated", "learning", "data", "based", "our",
    "their", "which", "than", "can", "not", "but", "these", "such",
    "different", "same", "each", "only", "does", "between", "within",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model_name", default=MODEL_NAME)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=220)
    parser.add_argument("--checkpoint_every", type=int, default=25)
    parser.add_argument(
        "--json_retries",
        type=int,
        choices=(0, 1),
        default=0,
        help="Retry malformed JSON at most once; zero favors throughput.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--local_files_only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Generate one candidate in memory and exit without writing files.",
    )
    parser.add_argument("--worker_index", type=int)
    parser.add_argument("--worker_count", type=int, default=1)
    parser.add_argument(
        "--fast_extractive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Construct the question deterministically and ask Qwen for a short grounded answer.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not an object")
            rows.append(row)
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def assign_paper_splits(
    manifest: list[dict[str, Any]], seed: int
) -> dict[str, str]:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for paper in manifest:
        by_category[paper["category"]].append(paper)
    if len(by_category) != 20:
        raise ValueError(f"Expected 20 categories, found {len(by_category)}")

    assignments: dict[str, str] = {}
    for category in sorted(by_category):
        papers = sorted(by_category[category], key=lambda row: row["paper_id"])
        if len(papers) != 5:
            raise ValueError(
                f"Category {category} must contain 5 papers, found {len(papers)}"
            )
        rng = random.Random(seed + stable_int(category))
        rng.shuffle(papers)
        for index, paper in enumerate(papers):
            split = "train" if index < 3 else "val" if index == 3 else "test"
            assignments[paper["paper_id"]] = split
    return assignments


def chunk_quality_score(row: dict[str, Any]) -> float | None:
    text = row.get("text", "").strip()
    if len(text) < 220 or not is_quality_evidence_text(text):
        return None
    if SKIP_PATTERNS.search(text[:500]):
        return None
    if re.search(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", text[:500]):
        return None
    if text.count("|") >= 8 or text.count("<latexit"):
        return None

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and sum(len(line) < 24 for line in lines) / len(lines) > 0.65:
        return None
    alpha = sum(character.isalpha() for character in text)
    if alpha / max(len(text), 1) < 0.55:
        return None

    information_hits = len(INFORMATION_TERMS.findall(text))
    sentence_count = len(re.findall(r"[.!?](?:\s|$)", text))
    method_hits = len(METHOD_PATTERN.findall(text))
    length_score = 1.0 - abs(min(len(text), 900) - 760) / 760
    score = information_hits * 3.0 + method_hits * 2.0 + length_score
    score += min(sentence_count, 6) * 0.35
    if re.search(r"\b(?:abstract|introduction)\b", text[:180], re.I):
        score -= 1.5
    if re.search(r"\b(?:we propose|we develop|we introduce|we show)\b", text, re.I):
        score += 2.0
    return score


def select_candidates(
    metadata: list[dict[str, Any]], assignments: dict[str, str]
) -> dict[str, list[dict[str, Any]]]:
    by_paper: dict[str, list[tuple[float, dict[str, Any]]]] = defaultdict(list)
    fallback_by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in metadata:
        if row.get("paper_id") not in assignments:
            continue
        score = chunk_quality_score(row)
        if score is not None:
            by_paper[row["paper_id"]].append((score, row))
        text = row.get("text", "").strip()
        if (
            len(text) >= 160
            and is_quality_evidence_text(text)
            and not SKIP_PATTERNS.search(text[:500])
            and not re.search(
                r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", text[:500]
            )
        ):
            fallback_by_paper[row["paper_id"]].append(row)

    selected: dict[str, list[dict[str, Any]]] = {}
    for paper_id in assignments:
        ranked = sorted(
            by_paper.get(paper_id, []),
            key=lambda item: (-item[0], item[1]["chunk_id"]),
        )
        if len(ranked) < 8:
            raise ValueError(
                f"Paper {paper_id} has only {len(ranked)} usable chunks"
            )
        ordered = [row for _, row in ranked]
        seen = {row["chunk_id"] for row in ordered}
        fallback = sorted(
            fallback_by_paper.get(paper_id, []),
            key=lambda row: row["chunk_id"],
        )
        ordered.extend(row for row in fallback if row["chunk_id"] not in seen)
        selected[paper_id] = ordered
    return selected


def make_evidence(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": row["chunk_id"],
        "paper_id": row["paper_id"],
        "title": row["title"],
        "page": row["page"],
        "text": row["text"],
        "source_file": row["source_file"],
    }


def context_from_evidence(evidence: list[dict[str, Any]]) -> str:
    runtime_rows = []
    for row in evidence:
        runtime_rows.append({
            **row,
            "score": 1.0,
            "selection_reason": "sft_real_evidence",
        })
    return ContextBuilder().build(runtime_rows)


def attach_messages(row: dict[str, Any]) -> dict[str, Any]:
    route = infer_runtime_route(row["question"])
    context = context_from_evidence(row["evidence"])
    row["route"] = route
    row["messages"] = [
        {"role": "system", "content": build_system_prompt(route)},
        {
            "role": "user",
            "content": build_user_prompt(row["question"], context),
        },
        {"role": "assistant", "content": row["answer"]},
    ]
    return row


def generation_prompt(row: dict[str, Any], question_types: list[str]) -> str:
    count = len(question_types)
    type_text = "、".join(question_types)
    method_anchors = list(dict.fromkeys(METHOD_PATTERN.findall(
        row["text"] + " " + row["title"]
    )))
    title_anchors = [
        term for term in content_terms(row["title"])
        if term not in {anchor.casefold() for anchor in method_anchors}
    ]
    anchors = method_anchors[:3] + title_anchors[:3]
    anchor_text = "、".join(anchors) if anchors else "Evidence 中的原文英文术语"
    output_format = (
        '{"question":"...","answer":"..."}'
        if count == 1
        else '{"samples":[{"question":"...","answer":"..."}]}'
    )
    return f"""
请从下面唯一给定的论文证据中构造 {count} 组 Evidence-First 联邦学习问答。

硬性规则：
1. 只能依据 Evidence，不得使用外部知识或补充证据中没有的机制、数字、结论。
2. 使用中文提问和回答，但保留 Evidence 中关键方法名与英文术语。
3. 问题必须具体且可由 Evidence 直接回答；不要询问作者、页码或引用编号。
4. 回答限一个短句且最多 50 个汉字，允许偏 extractive；不要添加 citation。
5. {count} 个问题必须明显不同，目标类型依次为：{type_text}。
6. 每个 question 和 answer 都必须原样包含 Evidence 中至少一个英文方法名或技术术语。
7. 问题必须自包含：禁止只写“该方法”“算法 2”“图中”“文中方法”等模糊指代。
8. 必须恰好输出 {count} 个 sample；仅输出合法 JSON，不要 Markdown，不要解释。
9. 优先原样使用这些 Evidence anchor：{anchor_text}。

输出格式：
{output_format}

论文标题：{row['title']}
论文类别：{row['category']}
Evidence：
{row['text']}
""".strip()


def select_support_sentence(row: dict[str, Any]) -> str:
    text = re.sub(r"\s+", " ", row["text"]).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    candidates = [
        sentence.strip() for sentence in sentences
        if 70 <= len(sentence.strip()) <= 360
        and not re.search(r"\[[0-9]+\]", sentence)
        and "@" not in sentence
    ]
    if not candidates:
        return text[:360].strip()
    return max(
        candidates,
        key=lambda sentence: (
            len(INFORMATION_TERMS.findall(sentence)) * 4
            + len(METHOD_PATTERN.findall(sentence)) * 3
            + min(len(sentence), 240) / 240
        ),
    )


def evidence_anchor(row: dict[str, Any], sentence: str) -> str:
    methods = METHOD_PATTERN.findall(sentence + " " + row["title"])
    if methods:
        return " / ".join(dict.fromkeys(methods[:2]))
    title_terms = [
        term for term in WORD_PATTERN.findall(row["title"])
        if term.casefold() not in STOPWORDS
    ]
    return " ".join(title_terms[:3]) or row["title"]


def build_extractive_question(row: dict[str, Any]) -> tuple[str, str, str]:
    sentence = select_support_sentence(row)
    anchor = evidence_anchor(row, sentence)
    lowered = sentence.casefold()
    if re.search(r"privacy|security|attack|secure|differential", lowered):
        question_type = "privacy or security mechanism"
    elif re.search(r"communication|bandwidth|transmit|upload|download", lowered):
        question_type = "communication mechanism"
    elif re.search(r"heterogen|non-iid|non iid|client drift", lowered):
        question_type = "heterogeneity handling"
    elif re.search(r"converg|optimi|gradient|objective", lowered):
        question_type = "optimization behavior"
    elif re.search(r"limit|challenge|however|drawback", lowered):
        question_type = "limitation"
    elif re.search(r"outperform|compared|comparison|baseline", lowered):
        question_type = "comparison"
    elif re.search(r"propose|introduce|framework|design", lowered):
        question_type = "key design"
    else:
        question_type = "method mechanism"
    topic_terms = [
        term for term in WORD_PATTERN.findall(sentence)
        if term.casefold() not in STOPWORDS
        and term.casefold() not in anchor.casefold()
    ]
    topic = " / ".join(dict.fromkeys(topic_terms[:2]))
    subject = f"{anchor} 的 {topic}" if topic else anchor
    templates = {
        "definition": f"根据证据，{subject} 是如何定义或描述的？",
        "method mechanism": f"{subject} 的核心机制是什么？",
        "motivation": f"证据为什么要关注 {subject}？",
        "problem addressed": f"{subject} 主要解决什么问题？",
        "key design": f"{subject} 的关键设计是什么？",
        "comparison": f"证据如何比较或区分 {subject}？",
        "advantage": f"证据指出 {subject} 有什么优势？",
        "limitation": f"证据指出 {subject} 有什么限制或挑战？",
        "optimization behavior": f"{subject} 表现出怎样的优化或收敛行为？",
        "privacy or security mechanism": f"{subject} 涉及怎样的隐私或安全机制？",
        "heterogeneity handling": f"{subject} 如何处理异构性？",
        "communication mechanism": f"{subject} 的通信机制或通信影响是什么？",
    }
    return templates[question_type], sentence, question_type


def extractive_answer_prompt(
    row: dict[str, Any], question: str, support_sentence: str
) -> str:
    return f"""
请仅依据给定 Support Sentence 回答问题。
将原句含义压缩为一个不超过 50 个汉字的中文短句，保留关键英文方法名。
不得添加原句没有的机制、数字或结论，不得添加引用。
只输出合法 JSON：{{"answer":"..."}}

问题：{question}
论文标题：{row['title']}
Support Sentence：{support_sentence}
""".strip()


class LocalQwenJsonGenerator:
    def __init__(
        self, model_name: str, local_files_only: bool, max_new_tokens: int
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        source = resolve_model_source(model_name, local_files_only)
        self.tokenizer = AutoTokenizer.from_pretrained(
            source, local_files_only=local_files_only
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            source,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=local_files_only,
        )
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def generate(self, prompts: list[str]) -> list[str]:
        chats = [
            self.tokenizer.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": (
                            "你是严谨的联邦学习 Evidence-First 数据集构造助手。"
                            "你只输出合法 JSON。"
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
        inputs = self.tokenizer(
            chats,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        prefix_length = inputs.input_ids.shape[1]
        return [
            self.tokenizer.decode(
                output[prefix_length:], skip_special_tokens=True
            ).strip()
            for output in outputs
        ]


class SemanticOverlapValidator:
    """Lightweight cross-lingual overlap check using the existing E5 model."""

    def __init__(self, local_files_only: bool) -> None:
        from sentence_transformers import SentenceTransformer

        source = resolve_model_source(
            SEMANTIC_MODEL_NAME, local_files_only
        )
        self.model = SentenceTransformer(source, device="cpu")

    def score(
        self, question: str, answer: str, evidence: str
    ) -> tuple[float, float]:
        return self.score_many([(question, answer, evidence)])[0]

    def score_many(
        self, rows: list[tuple[str, str, str]]
    ) -> list[tuple[float, float]]:
        texts = []
        for question, answer, evidence in rows:
            texts.extend([
                f"query: {question}",
                f"query: {answer}",
                f"passage: {evidence}",
            ])
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        return [
            (
                float((embeddings[index] * embeddings[index + 2]).sum()),
                float((embeddings[index + 1] * embeddings[index + 2]).sum()),
            )
            for index in range(0, len(embeddings), 3)
        ]


def parse_generated_samples(text: str) -> list[dict[str, str]]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object found")
    try:
        value = json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError:
        recovered = recover_labeled_qa(cleaned[start:end + 1])
        if recovered is None:
            raise
        return [recovered]
    samples = value.get("samples") if isinstance(value, dict) else None
    if samples is None and isinstance(value, dict):
        samples = [value]
    if not isinstance(samples, list):
        raise ValueError("JSON does not contain a samples list")
    parsed = []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        question = sample.get("question")
        answer = sample.get("answer")
        if isinstance(question, str) and isinstance(answer, str):
            parsed.append({
                "question": question.strip(),
                "answer": answer.strip(),
            })
    if not parsed:
        raise ValueError("JSON contains no valid question/answer pair")
    return parsed


def parse_generated_answer(text: str, question: str) -> list[dict[str, str]]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            value = json.loads(cleaned[start:end + 1])
            answer = value.get("answer") if isinstance(value, dict) else None
            if isinstance(answer, str) and answer.strip():
                return [{"question": question, "answer": answer.strip()}]
        except json.JSONDecodeError:
            pass
    match = re.search(
        r'["“]?answer["”]?\s*[:：]\s*["“](.*?)["”]?\s*[}\]]?\s*$',
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        answer = match.group(1).strip().rstrip('"”')
        if answer and answer[-1] in "。！？.!?":
            return [{"question": question, "answer": answer}]
    raise ValueError("no valid answer JSON found")


def recover_labeled_qa(text: str) -> dict[str, str] | None:
    """Recover only explicit question/answer labels from malformed JSON."""
    marker = re.search(
        r'["“]?question["”]?\s*[:：]\s*["“]?(.*?)'
        r'(?:\\n|\n)\s*answer\s*["”]?\s*[:：]\s*["“]?',
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if marker is None:
        return None
    question = marker.group(1).strip().rstrip('",， ')
    answer = text[marker.end():].strip()
    answer = re.sub(r'["”]?\s*[}\]]+\s*$', '', answer).strip()
    answer = answer.rstrip('"”')
    if not question or not answer:
        return None
    if answer[-1] not in "。！？.!?":
        return None
    return {"question": question, "answer": answer}


def normalized(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


def content_terms(text: str) -> set[str]:
    return {
        token.casefold()
        for token in WORD_PATTERN.findall(text)
        if token.casefold() not in STOPWORDS and len(token) >= 4
    }


def validate_generated_sample(
    sample: dict[str, str],
    evidence_row: dict[str, Any],
    used_questions: set[str],
    used_answers: set[str],
    semantic_scores: tuple[float, float],
) -> list[str]:
    question = sample["question"].strip()
    answer = sample["answer"].strip()
    reasons = []
    if not 8 <= len(question) <= 140:
        reasons.append("question_length")
    if not 18 <= len(answer) <= 520:
        reasons.append("answer_length")
    if answer and answer[-1] not in "。！？.!?":
        reasons.append("answer_incomplete")
    if normalized(question) in used_questions:
        reasons.append("duplicate_question")
    if normalized(answer) in used_answers:
        reasons.append("duplicate_answer")
    if "无法可靠回答" in answer or INSUFFICIENT_PHRASE in answer:
        reasons.append("sufficient_answer_refuses")
    if re.search(
        r"(?:该方法|这种方法|上述方法|算法\s*\d+|图\s*\d+|表\s*\d+|文中(?:方法|算法))",
        question,
        flags=re.IGNORECASE,
    ):
        reasons.append("vague_question_reference")

    evidence_text = evidence_row["text"] + " " + evidence_row["title"]
    evidence_terms = content_terms(evidence_text)
    question_terms = content_terms(question)
    answer_terms = content_terms(answer)
    question_lexical = bool(question_terms.intersection(evidence_terms))
    answer_lexical = bool(answer_terms.intersection(evidence_terms))
    question_similarity, answer_similarity = semantic_scores
    if (
        not question_lexical
        and question_similarity < SEMANTIC_OVERLAP_THRESHOLD
    ):
        reasons.append("question_entity_overlap")
    if not answer_lexical and answer_similarity < SEMANTIC_OVERLAP_THRESHOLD:
        reasons.append("answer_entity_overlap")

    evidence_lower = evidence_text.casefold()
    generated_methods = set(
        method.casefold()
        for method in METHOD_PATTERN.findall(question + " " + answer)
    )
    unsupported_methods = [
        method for method in generated_methods if method not in evidence_lower
    ]
    if unsupported_methods:
        reasons.append("unsupported_method_name")
    if re.search(r"\[[0-9]+\]|第\s*\d+\s*页", answer):
        reasons.append("citation_like_answer")
    return reasons


def question_types_for_chunk(chunk_id: str, count: int) -> list[str]:
    start = stable_int(chunk_id) % len(QUESTION_TYPES)
    return [QUESTION_TYPES[(start + index) % len(QUESTION_TYPES)] for index in range(count)]


def checkpoint_state(
    path: Path,
    assignments: dict[str, str],
    samples: list[dict[str, Any]],
    seed: int,
) -> None:
    counts = Counter(sample["source_paper_id"] for sample in samples)
    atomic_write_json(path, {
        "seed": seed,
        "accepted_sufficient": len(samples),
        "per_paper_counts": dict(sorted(counts.items())),
        "paper_splits": dict(sorted(assignments.items())),
    })


def generate_sufficient(
    args: argparse.Namespace,
    generator: LocalQwenJsonGenerator,
    manifest_by_id: dict[str, dict[str, Any]],
    assignments: dict[str, str],
    candidates: dict[str, list[dict[str, Any]]],
    semantic_validator: SemanticOverlapValidator,
) -> tuple[list[dict[str, Any]], int]:
    worker_suffix = (
        f"_worker{args.worker_index}"
        if args.worker_index is not None
        else ""
    )
    checkpoint_path = (
        args.output_dir / f"checkpoint_sufficient{worker_suffix}.jsonl"
    )
    failures_path = (
        args.output_dir / f"generation_failures{worker_suffix}.jsonl"
    )
    state_path = args.output_dir / f"checkpoint_state{worker_suffix}.json"
    checkpoint_paths = [
        args.output_dir / "checkpoint_sufficient.jsonl",
        *sorted(args.output_dir.glob("checkpoint_sufficient_worker*.jsonl")),
    ]
    accepted_by_id: dict[str, dict[str, Any]] = {}
    for path in checkpoint_paths:
        if path.exists():
            for sample in read_jsonl(path):
                accepted_by_id[sample["id"]] = sample
    accepted = list(accepted_by_id.values())
    failure_paths = [
        args.output_dir / "generation_failures.jsonl",
        *sorted(args.output_dir.glob("generation_failures_worker*.jsonl")),
    ]
    failures_by_content: dict[str, dict[str, Any]] = {}
    for path in failure_paths:
        if path.exists():
            for failure in read_jsonl(path):
                key = json.dumps(failure, ensure_ascii=False, sort_keys=True)
                failures_by_content[key] = failure
    failures = list(failures_by_content.values())
    attempted_chunks = {
        sample["evidence"][0]["chunk_id"] for sample in accepted
    }
    attempted_chunks.update(
        row.get("chunk_id") for row in failures if row.get("chunk_id")
    )
    counts = Counter(sample["source_paper_id"] for sample in accepted)
    used_questions = {normalized(sample["question"]) for sample in accepted}
    used_answers = {normalized(sample["answer"]) for sample in accepted}
    generation_failures = len(failures)

    available = {
        paper_id: [
            chunk for chunk in candidates[paper_id]
            if chunk["chunk_id"] not in attempted_chunks
        ]
        for paper_id in assignments
    }
    candidate_indexes = {paper_id: 0 for paper_id in assignments}
    paper_order = sorted(assignments)
    if args.worker_index is not None:
        paper_order = [
            paper_id for index, paper_id in enumerate(paper_order)
            if index % args.worker_count == args.worker_index
        ]
    paper_cursor = 0

    while True:
        incomplete = [
            paper_id for paper_id in paper_order
            if counts[paper_id] < SUFFICIENT_PER_PAPER[assignments[paper_id]]
        ]
        if not incomplete:
            break
        batch: list[tuple[str, dict[str, Any], int]] = []
        scanned = 0
        while len(batch) < args.batch_size and scanned < len(paper_order) * 2:
            paper_id = paper_order[paper_cursor % len(paper_order)]
            paper_cursor += 1
            scanned += 1
            quota = SUFFICIENT_PER_PAPER[assignments[paper_id]]
            if counts[paper_id] >= quota:
                continue
            index = candidate_indexes[paper_id]
            if index >= len(available[paper_id]):
                raise RuntimeError(
                    f"Paper {paper_id} exhausted usable chunks with "
                    f"{counts[paper_id]}/{quota} accepted samples"
                )
            chunk = available[paper_id][index]
            candidate_indexes[paper_id] += 1
            requested = 1
            batch.append((paper_id, chunk, requested))
        if not batch:
            raise RuntimeError("Unable to schedule an incomplete paper")

        fast_prepared = {
            chunk["chunk_id"]: build_extractive_question(chunk)
            for _, chunk, _ in batch
        } if args.fast_extractive else {}
        prompts = []
        for _, chunk, requested in batch:
            if args.fast_extractive:
                question, support_sentence, _ = fast_prepared[
                    chunk["chunk_id"]
                ]
                prompts.append(extractive_answer_prompt(
                    chunk, question, support_sentence
                ))
            else:
                prompts.append(generation_prompt(
                    chunk,
                    question_types_for_chunk(chunk["chunk_id"], requested),
                ))
        outputs = generator.generate(prompts)

        parsed_batch: list[
            tuple[str, dict[str, Any], int, list[dict[str, str]]]
        ] = []
        retry_batch: list[
            tuple[
                str,
                str,
                dict[str, Any],
                int,
                Exception,
            ]
        ] = []
        for prompt, (paper_id, chunk, requested), output in zip(
            prompts, batch, outputs
        ):
            try:
                if args.fast_extractive:
                    parsed = parse_generated_answer(
                        output,
                        fast_prepared[chunk["chunk_id"]][0],
                    )
                else:
                    parsed = parse_generated_samples(output)
            except (ValueError, json.JSONDecodeError) as first_error:
                if args.json_retries == 0:
                    append_jsonl(failures_path, {
                        "stage": "json_parse",
                        "paper_id": paper_id,
                        "chunk_id": chunk["chunk_id"],
                        "first_error": str(first_error),
                        "retry_skipped_for_throughput": True,
                        "raw_output": output[:1000],
                    })
                    generation_failures += 1
                    continue
                retry_prompt = prompt + (
                    "\n\n上次输出无法解析。请重新输出严格单行 JSON，"
                    "不要添加任何 JSON 之外的文字。"
                )
                retry_batch.append((
                    retry_prompt,
                    paper_id,
                    chunk,
                    requested,
                    first_error,
                ))
                continue
            parsed_batch.append((paper_id, chunk, requested, parsed))

        if retry_batch:
            retry_outputs = generator.generate([
                item[0] for item in retry_batch
            ])
            for (
                _, paper_id, chunk, requested, first_error
            ), retry_output in zip(retry_batch, retry_outputs):
                try:
                    if args.fast_extractive:
                        parsed = parse_generated_answer(
                            retry_output,
                            fast_prepared[chunk["chunk_id"]][0],
                        )
                    else:
                        parsed = parse_generated_samples(retry_output)
                except (ValueError, json.JSONDecodeError) as retry_error:
                    failure = {
                        "stage": "json_parse",
                        "paper_id": paper_id,
                        "chunk_id": chunk["chunk_id"],
                        "first_error": str(first_error),
                        "retry_error": str(retry_error),
                        "raw_output": retry_output[:1000],
                    }
                    append_jsonl(failures_path, failure)
                    generation_failures += 1
                    continue
                parsed_batch.append((paper_id, chunk, requested, parsed))

        semantic_rows = [
            (
                sample["question"],
                sample["answer"],
                chunk["text"] + " " + chunk["title"],
            )
            for _, chunk, _, parsed in parsed_batch
            for sample in parsed
        ]
        semantic_scores = semantic_validator.score_many(semantic_rows)
        score_cursor = 0

        for paper_id, chunk, requested, parsed in parsed_batch:
            split = assignments[paper_id]
            quota = SUFFICIENT_PER_PAPER[split]
            chunk_scores = semantic_scores[
                score_cursor: score_cursor + len(parsed)
            ]
            score_cursor += len(parsed)
            if counts[paper_id] >= quota:
                continue

            accepted_from_chunk = 0
            for local_index, (sample, scores) in enumerate(
                zip(parsed, chunk_scores), start=1
            ):
                if counts[paper_id] >= quota:
                    break
                if accepted_from_chunk >= requested:
                    break
                reasons = validate_generated_sample(
                    sample,
                    chunk,
                    used_questions,
                    used_answers,
                    scores,
                )
                if reasons:
                    append_jsonl(failures_path, {
                        "stage": "lightweight_validation",
                        "paper_id": paper_id,
                        "chunk_id": chunk["chunk_id"],
                        "reasons": reasons,
                        "candidate": sample,
                    })
                    generation_failures += 1
                    continue
                sample_id = (
                    f"EF-{split.upper()}-"
                    f"{hashlib.sha256(paper_id.encode('utf-8')).hexdigest()[:10]}-"
                    f"{counts[paper_id] + 1:02d}"
                )
                evidence = [make_evidence(chunk)]
                result = attach_messages({
                    "id": sample_id,
                    "category": manifest_by_id[paper_id]["category"],
                    "question": sample["question"],
                    "evidence_status": "sufficient",
                    "evidence": evidence,
                    "answer": sample["answer"],
                    "source_type": "synthetic_from_real_evidence",
                    "source_paper_id": paper_id,
                    "split": split,
                    "question_type": question_types_for_chunk(
                        chunk["chunk_id"], requested
                    )[(local_index - 1) % requested],
                    "generator_model": args.model_name,
                    "generation_mode": (
                        "deterministic_question_qwen_grounded_answer"
                        if args.fast_extractive
                        else "qwen_question_and_answer"
                    ),
                })
                append_jsonl(checkpoint_path, result)
                accepted.append(result)
                counts[paper_id] += 1
                accepted_from_chunk += 1
                used_questions.add(normalized(result["question"]))
                used_answers.add(normalized(result["answer"]))
                if len(accepted) % args.checkpoint_every == 0:
                    checkpoint_state(
                        state_path, assignments, accepted, args.seed
                    )
                    print(
                        f"checkpoint: {len(accepted)} sufficient samples",
                        flush=True,
                    )
            if accepted_from_chunk < requested:
                append_jsonl(failures_path, {
                    "stage": "too_few_generated_samples",
                    "paper_id": paper_id,
                    "chunk_id": chunk["chunk_id"],
                    "requested": requested,
                    "accepted": accepted_from_chunk,
                    "parsed": len(parsed),
                })
                generation_failures += 1

    deficits = {
        paper_id: SUFFICIENT_PER_PAPER[split] - counts[paper_id]
        for paper_id, split in assignments.items()
        if paper_id in paper_order
        if counts[paper_id] < SUFFICIENT_PER_PAPER[split]
    }
    if deficits:
        raise RuntimeError(
            "Sufficient generation ended with deficits; rerun resumes safely: "
            f"{deficits}"
        )
    checkpoint_state(state_path, assignments, accepted, args.seed)
    return accepted, generation_failures


def explicit_method_terms(question: str) -> set[str]:
    return {value.casefold() for value in METHOD_PATTERN.findall(question)}


def choose_negative_chunk(
    source_sample: dict[str, Any],
    split_candidates: list[dict[str, Any]],
    assignments: dict[str, str],
    used_pairs: set[tuple[str, str]],
) -> dict[str, Any]:
    source_paper = source_sample["source_paper_id"]
    category = source_sample["category"]
    methods = explicit_method_terms(source_sample["question"])
    question_terms = content_terms(source_sample["question"])
    ranked = []
    for candidate in split_candidates:
        if candidate["paper_id"] == source_paper:
            continue
        pair = (source_sample["id"], candidate["chunk_id"])
        if pair in used_pairs:
            continue
        lowered = (candidate["text"] + " " + candidate["title"]).casefold()
        if any(method in lowered for method in methods):
            continue
        candidate_terms = content_terms(candidate["text"])
        overlap = len(question_terms.intersection(candidate_terms))
        category_bonus = 8 if candidate["category"] == category else 0
        score = category_bonus + overlap
        tie_break = stable_int(source_sample["id"] + candidate["chunk_id"])
        ranked.append((score, tie_break, candidate))
    if not ranked:
        raise RuntimeError(f"No safe negative evidence for {source_sample['id']}")
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return ranked[0][2]


def build_insufficient(
    sufficient: list[dict[str, Any]],
    candidates: dict[str, list[dict[str, Any]]],
    assignments: dict[str, str],
    seed: int,
) -> list[dict[str, Any]]:
    by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in sufficient:
        by_paper[sample["source_paper_id"]].append(sample)

    split_candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for paper_id, rows in candidates.items():
        split_candidates[assignments[paper_id]].extend(rows[:12])

    negatives = []
    used_pairs: set[tuple[str, str]] = set()
    for paper_id in sorted(assignments):
        split = assignments[paper_id]
        quota = INSUFFICIENT_PER_PAPER[split]
        sources = sorted(by_paper[paper_id], key=lambda row: row["id"])
        rng = random.Random(seed + stable_int(paper_id + "negative"))
        rng.shuffle(sources)
        for index, source in enumerate(sources[:quota], start=1):
            negative_chunk = choose_negative_chunk(
                source, split_candidates[split], assignments, used_pairs
            )
            used_pairs.add((source["id"], negative_chunk["chunk_id"]))
            result = attach_messages({
                "id": f"{source['id']}-NEG",
                "category": source["category"],
                "question": source["question"],
                "evidence_status": "insufficient",
                "evidence": [make_evidence(negative_chunk)],
                "answer": REFUSAL_ANSWER,
                "source_type": "synthetic_from_real_evidence",
                "source_paper_id": paper_id,
                "negative_evidence_paper_id": negative_chunk["paper_id"],
                "split": split,
                "derived_from": source["id"],
                "negative_selection": (
                    "same_category_hard_negative"
                    if negative_chunk["category"] == source["category"]
                    else "same_split_related_negative"
                ),
            })
            negatives.append(result)
    return negatives


def duplicate_statistics(samples: list[dict[str, Any]]) -> dict[str, int]:
    sufficient = [
        sample for sample in samples
        if sample["evidence_status"] == "sufficient"
    ]
    questions = Counter(normalized(row["question"]) for row in sufficient)
    answers = Counter(normalized(row["answer"]) for row in sufficient)
    question_evidence = Counter(
        (
            normalized(row["question"]),
            row["evidence"][0]["chunk_id"],
        )
        for row in samples
    )
    return {
        "sufficient_exact_question_duplicates": sum(
            count - 1 for count in questions.values() if count > 1
        ),
        "sufficient_exact_answer_duplicates": sum(
            count - 1 for count in answers.values() if count > 1
        ),
        "question_evidence_duplicates": sum(
            count - 1 for count in question_evidence.values() if count > 1
        ),
        "intentional_cross_status_question_pairs": sum(
            row["evidence_status"] == "insufficient" for row in samples
        ),
        "intentional_uniform_refusal_answers": sum(
            row["evidence_status"] == "insufficient" for row in samples
        ),
    }


def choose_max_length(lengths: list[int]) -> tuple[int, dict[str, Any]]:
    thresholds = [512, 1024, 1536, 2048]
    coverage = {
        str(limit): sum(length <= limit for length in lengths) / len(lengths)
        for limit in thresholds
    }
    selected = next(
        (limit for limit in thresholds if coverage[str(limit)] >= 0.98),
        2048,
    )
    exceedance = {
        f"over_{limit}": {
            "count": sum(length > limit for length in lengths),
            "ratio": sum(length > limit for length in lengths) / len(lengths),
        }
        for limit in thresholds
    }
    return selected, {"coverage": coverage, "exceedance": exceedance}


def validate_final_dataset(
    samples: list[dict[str, Any]],
    metadata_ids: set[str],
    assignments: dict[str, str],
) -> dict[str, Any]:
    ids = [row["id"] for row in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("Final dataset contains duplicate IDs")
    for row in samples:
        if not row["question"] or not row["answer"] or not row["evidence"]:
            raise ValueError(f"Empty required field in {row['id']}")
        for evidence in row["evidence"]:
            if evidence["chunk_id"] not in metadata_ids:
                raise ValueError(f"Unknown chunk in {row['id']}")
            if assignments[evidence["paper_id"]] != row["split"]:
                raise ValueError(
                    f"Cross-split evidence paper in {row['id']}: "
                    f"{evidence['paper_id']}"
                )

    split_papers = {
        split: {
            paper_id for paper_id, assigned in assignments.items()
            if assigned == split
        }
        for split in ("train", "val", "test")
    }
    overlap = {
        "train_val": sorted(split_papers["train"] & split_papers["val"]),
        "train_test": sorted(split_papers["train"] & split_papers["test"]),
        "val_test": sorted(split_papers["val"] & split_papers["test"]),
    }
    if any(overlap.values()):
        raise ValueError(f"Paper-level split leakage: {overlap}")
    return {"paper_level_split": True, "paper_overlap": overlap}


def finalize(
    args: argparse.Namespace,
    sufficient: list[dict[str, Any]],
    insufficient: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
    metadata: list[dict[str, Any]],
    assignments: dict[str, str],
    generator: LocalQwenJsonGenerator,
    generation_failures: int,
) -> dict[str, Any]:
    samples = sufficient + insufficient
    samples.sort(key=lambda row: (row["split"], row["id"]))
    validation = validate_final_dataset(
        samples,
        {row["chunk_id"] for row in metadata},
        assignments,
    )
    duplicates = duplicate_statistics(samples)
    if any(
        duplicates[key]
        for key in (
            "sufficient_exact_question_duplicates",
            "sufficient_exact_answer_duplicates",
            "question_evidence_duplicates",
        )
    ):
        raise ValueError(f"Unexpected duplicates remain: {duplicates}")

    by_split = {
        split: [row for row in samples if row["split"] == split]
        for split in ("train", "val", "test")
    }
    for split, rows in by_split.items():
        atomic_write_jsonl(args.output_dir / f"{split}.jsonl", rows)

    rng = random.Random(args.seed)
    sufficient_review = sufficient.copy()
    insufficient_review = insufficient.copy()
    rng.shuffle(sufficient_review)
    rng.shuffle(insufficient_review)
    review = sufficient_review[:20] + insufficient_review[:10]
    atomic_write_jsonl(
        args.output_dir / "manual_review_samples.jsonl", review
    )

    tokenizer = generator.tokenizer
    all_lengths = [
        len(apply_chat_template_ids(
            tokenizer,
            row["messages"],
            add_generation_prompt=False,
        ))
        for row in samples
    ]
    selected_max_length, threshold_stats = choose_max_length(all_lengths)
    token_stats = token_length_statistics(tokenizer, samples)
    token_stats.update(threshold_stats)

    status_counts = Counter(row["evidence_status"] for row in samples)
    category_counts = Counter(row["category"] for row in samples)
    paper_counts = Counter(row["source_paper_id"] for row in samples)
    stats = {
        "total_samples": len(samples),
        "split_counts": {
            split: len(rows) for split, rows in by_split.items()
        },
        "evidence_status_counts": dict(sorted(status_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "paper_coverage": len(paper_counts),
        "corpus_paper_count": len(manifest),
        "average_samples_per_paper": len(samples) / len(paper_counts),
        "paper_sample_min": min(paper_counts.values()),
        "paper_sample_max": max(paper_counts.values()),
        "average_evidence_chunks_per_sample": sum(
            len(row["evidence"]) for row in samples
        ) / len(samples),
        "average_question_characters": sum(
            len(row["question"]) for row in samples
        ) / len(samples),
        "average_answer_characters": sum(
            len(row["answer"]) for row in samples
        ) / len(samples),
        "duplicates": duplicates,
        "generation_failure_count": generation_failures,
        "paper_assignments": dict(sorted(assignments.items())),
        "validation": validation,
        "evidence_traceability": {
            "all_chunk_ids_found": True,
            "all_evidence_papers_in_same_split": True,
            "metadata_path": str(args.metadata),
            "manifest_path": str(args.manifest),
        },
        "token_lengths": token_stats,
        "selected_max_length": selected_max_length,
        "manual_review_count": len(review),
        "manual_review_sufficient": 20,
        "manual_review_insufficient": 10,
    }
    atomic_write_json(args.output_dir / "dataset_stats.json", stats)
    return stats


def smoke_test(
    args: argparse.Namespace,
    generator: LocalQwenJsonGenerator,
    candidates: dict[str, list[dict[str, Any]]],
    semantic_validator: SemanticOverlapValidator,
) -> int:
    paper_id = sorted(candidates)[0]
    chunk = candidates[paper_id][0]
    if args.fast_extractive:
        question, support_sentence, _ = build_extractive_question(chunk)
        prompt = extractive_answer_prompt(chunk, question, support_sentence)
    else:
        question = ""
        prompt = generation_prompt(
            chunk, question_types_for_chunk(chunk["chunk_id"], 1)
        )
    output = generator.generate([prompt])[0]
    parsed = (
        parse_generated_answer(output, question)
        if args.fast_extractive
        else parse_generated_samples(output)
    )
    scores = semantic_validator.score_many([
        (
            sample["question"],
            sample["answer"],
            chunk["text"] + " " + chunk["title"],
        )
        for sample in parsed
    ])
    validations = [
        {
            "sample": sample,
            "semantic_scores": score,
            "reasons": validate_generated_sample(
                sample, chunk, set(), set(), score
            ),
        }
        for sample, score in zip(parsed, scores)
    ]
    accepted = next(
        (item for item in validations if not item["reasons"]), None
    )
    print(json.dumps({
        "paper_id": paper_id,
        "chunk_id": chunk["chunk_id"],
        "validations": validations,
        "accepted": accepted,
        "raw_output": output,
    }, ensure_ascii=False, indent=2))
    return 0 if accepted is not None else 2


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0 or args.max_new_tokens <= 0:
        raise ValueError("batch_size and max_new_tokens must be positive")
    if args.worker_count <= 0:
        raise ValueError("worker_count must be positive")
    if args.worker_index is not None and not (
        0 <= args.worker_index < args.worker_count
    ):
        raise ValueError("worker_index must be in [0, worker_count)")
    manifest = read_jsonl(args.manifest)
    metadata = read_jsonl(args.metadata)
    if len(manifest) != 100 or len(metadata) != 7000:
        raise ValueError(
            f"Expected 100 papers/7000 chunks, got "
            f"{len(manifest)}/{len(metadata)}"
        )
    manifest_by_id = {row["paper_id"]: row for row in manifest}
    assignments = assign_paper_splits(manifest, args.seed)
    candidates = select_candidates(metadata, assignments)

    print("Loading local Qwen generator...", flush=True)
    generator = LocalQwenJsonGenerator(
        args.model_name, args.local_files_only, args.max_new_tokens
    )
    print("Loading multilingual E5 validator...", flush=True)
    semantic_validator = SemanticOverlapValidator(args.local_files_only)
    if args.smoke_test:
        return smoke_test(args, generator, candidates, semantic_validator)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "generation_failures.jsonl").touch(exist_ok=True)
    sufficient, failure_count = generate_sufficient(
        args,
        generator,
        manifest_by_id,
        assignments,
        candidates,
        semantic_validator,
    )
    if args.worker_index is not None:
        print(json.dumps({
            "worker_index": args.worker_index,
            "worker_count": args.worker_count,
            "combined_sufficient_checkpoint_count": len(sufficient),
        }, ensure_ascii=False, indent=2))
        return 0
    insufficient = build_insufficient(
        sufficient, candidates, assignments, args.seed
    )
    stats = finalize(
        args,
        sufficient,
        insufficient,
        manifest,
        metadata,
        assignments,
        generator,
        failure_count,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted safely; accepted samples are checkpointed.", file=sys.stderr)
        raise SystemExit(130)
