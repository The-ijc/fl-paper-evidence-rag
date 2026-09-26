"""Build the first Evidence-First SFT set without model generation calls.

Questions and answers are constructed deterministically from informative text in
the frozen V3 chunks. The raw evidence is always copied verbatim from metadata.
Historical local-Qwen checkpoints are read-only inputs and are never replaced.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
from statistics import mean, median
from typing import Any, Iterable

from context_builder import ContextBuilder
from evidence_cleaning import clean_evidence_preview, is_quality_evidence_text
from sft_pipeline import (
    MODEL_NAME,
    apply_chat_template_ids,
    build_system_prompt,
    build_user_prompt,
    infer_runtime_route,
    percentile,
    resolve_model_source,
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
OUTPUT_DIR = PROJECT_ROOT / "data" / "sft" / "evidence_first_1500"
SEED = 20260924

PAPER_COUNTS = {"train": 3, "val": 1, "test": 1}
TOTAL_PER_PAPER = {"train": 20, "val": 7, "test": 8}
SUFFICIENT_PER_PAPER = {"train": 15, "val": 5, "test": 6}
INSUFFICIENT_PER_PAPER = {"train": 5, "val": 2, "test": 2}
EXPECTED_SPLITS = {"train": 1200, "val": 140, "test": 160}
REFUSAL_ANSWER = "根据提供的证据，无法可靠回答该问题。"

SKIP_PATTERN = re.compile(
    r"\b(?:references|bibliography|acknowledg(?:e)?ments?|copyright|"
    r"all rights reserved|corresponding author|author information)\b",
    re.IGNORECASE,
)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
METHOD_PATTERN = re.compile(
    r"\b(?:Fed(?!erat(?:ed|ion))[A-Za-z0-9+_-]{2,}|SCAFFOLD|MOON|Ditto|"
    r"Mime|Oort|LEAF|Flower|SecureBoost|Deep Leakage from Gradients|DLG)\b",
    re.IGNORECASE,
)
WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9+_-]{2,}")
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?%?")
BAD_OLD_QUESTION = re.compile(
    r"(?:\n\s*(?:answer|答案)\s*[:：]|(?:answer|答案)\s*[:：])",
    re.IGNORECASE,
)
INFORMATION_PATTERN = re.compile(
    r"\b(?:we propose|we present|we introduce|we develop|we show|we prove|"
    r"algorithm|objective|optimization|aggregate|aggregation|client|server|"
    r"heterogen|personaliz|privacy|security|communication|convergence|"
    r"experiment|result|outperform|limitation|challenge|mechanism|robust|"
    r"attack|framework|protocol|gradient|parameter|model update)\w*\b",
    re.IGNORECASE,
)
GENERIC_PATTERN = re.compile(
    r"^(?:federated learning (?:is|has|can)|in this (?:paper|work),? we)\b",
    re.IGNORECASE,
)
BAD_SENTENCE_PATTERN = re.compile(
    r"(?:\b(?:figure|fig\.|table|notation table|experimental results|"
    r"supplementary material|from left to right|by columns|by rows|"
    r"cumulative mean|green line|blue line|red line|sensitivity analysis)\b|"
    r"\bet\s+al\.,?\s*20\d{2}\b|"
    r"^\s*(?:\d+(?:\.\d+)*|[A-Z]\.\d+)\s+[A-Z][A-Z\s]{4,})",
    re.IGNORECASE,
)
CLAIM_VERB_PATTERN = re.compile(
    r"\b(?:is|are|was|were|has|have|can|could|will|uses?|adopts?|"
    r"proposes?|presents?|introduces?|develops?|shows?|proves?|enables?|"
    r"reduces?|improves?|achieves?|outperforms?|aggregates?|trains?|"
    r"learns?|updates?|protects?|requires?|allows?|addresses?|mitigates?|"
    r"provides?|demonstrates?|observes?|finds?)\b",
    re.IGNORECASE,
)

STOPWORDS = {
    "the", "and", "for", "that", "with", "from", "this", "these",
    "those", "are", "was", "were", "have", "has", "had", "into",
    "using", "used", "use", "model", "models", "method", "methods",
    "federated", "learning", "data", "based", "our", "their", "which",
    "than", "can", "not", "but", "such", "different", "same", "each",
    "only", "does", "between", "within", "paper", "approach", "proposed",
    "also", "more", "when", "where", "been", "being", "both", "over",
    "under", "through", "across", "towards", "results", "show", "shows",
}

QUESTION_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "privacy",
        re.compile(r"\b(?:privacy|private|differential privacy|secure aggregation)\b", re.I),
        "隐私保护",
    ),
    (
        "security",
        re.compile(r"\b(?:attack|backdoor|byzantine|malicious|poison|robust|security)\w*\b", re.I),
        "安全性与鲁棒性",
    ),
    (
        "communication",
        re.compile(r"\b(?:communication|bandwidth|compression|quantiz|sparsif)\w*\b", re.I),
        "通信效率",
    ),
    (
        "heterogeneity",
        re.compile(r"\b(?:heterogen|non[- ]?iid|client drift|statistical diversity)\w*\b", re.I),
        "数据或系统异质性",
    ),
    (
        "personalization",
        re.compile(r"\b(?:personali[sz]|client-specific|user-specific|local model)\w*\b", re.I),
        "个性化建模",
    ),
    (
        "comparison",
        re.compile(r"\b(?:compared|comparison|outperform|better than|baseline|versus)\w*\b", re.I),
        "方法比较",
    ),
    (
        "experimental finding",
        re.compile(r"\b(?:experiment|empirical|accuracy|dataset|achieve|improve|reduce)\w*\b", re.I),
        "实验结果",
    ),
    (
        "optimization",
        re.compile(r"\b(?:optimi[sz]|convergen|objective|gradient|regulari[sz]|loss function)\w*\b", re.I),
        "优化与收敛",
    ),
    (
        "limitation",
        re.compile(r"\b(?:limitation|drawback|cannot|fails?|challenge|however|restrict)\w*\b", re.I),
        "局限与约束",
    ),
    (
        "method design",
        re.compile(r"\b(?:we propose|we present|we introduce|framework|algorithm|protocol|architecture)\b", re.I),
        "方法设计",
    ),
    (
        "motivation",
        re.compile(r"\b(?:motivat|need|problem|challenge|aim|in order to)\w*\b", re.I),
        "研究动机",
    ),
)

ANSWER_PREFIXES = {
    "privacy": "证据对隐私机制的直接说明是：",
    "security": "证据对安全性或鲁棒性的直接说明是：",
    "communication": "证据对通信机制或成本的直接说明是：",
    "heterogeneity": "证据对异质性处理的直接说明是：",
    "personalization": "证据对个性化设计的直接说明是：",
    "comparison": "证据给出的比较结论是：",
    "experimental finding": "证据报告的实验发现是：",
    "optimization": "证据对优化或收敛的直接说明是：",
    "limitation": "证据指出的局限或约束是：",
    "method design": "证据描述的核心设计是：",
    "motivation": "证据给出的动机或问题是：",
    "mechanism": "证据描述的机制是：",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--model_name", default=MODEL_NAME)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--checkpoint_every", type=int, default=50)
    parser.add_argument(
        "--local_files_only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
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
            row["_checkpoint_file"] = path.name
            row["_checkpoint_line"] = line_number
            rows.append(row)
    return rows


def read_corpus_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    for row in rows:
        row.pop("_checkpoint_file", None)
        row.pop("_checkpoint_line", None)
    return rows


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


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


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
                f"Category {category} must have 5 papers, found {len(papers)}"
            )
        random.Random(seed + stable_int(category)).shuffle(papers)
        for index, paper in enumerate(papers):
            split = "train" if index < 3 else "val" if index == 3 else "test"
            assignments[paper["paper_id"]] = split
    return assignments


def make_evidence(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": row["chunk_id"],
        "paper_id": row["paper_id"],
        "title": row["title"],
        "page": row["page"],
        "text": row["text"],
        "source_file": row["source_file"],
    }


def attach_messages(row: dict[str, Any]) -> dict[str, Any]:
    retrieval_rows = []
    for evidence in row["evidence"]:
        retrieval_rows.append({
            **evidence,
            "score": 1.0,
            "selection_reason": "sft_real_evidence",
        })
    context = ContextBuilder().build(retrieval_rows)
    route = infer_runtime_route(row["question"])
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


def normalize_space(text: str) -> str:
    text = re.sub(r"(?<=[A-Za-z])-\s+(?=[a-z])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def normalized(text: str) -> str:
    return normalize_space(text).casefold()


def content_terms(text: str) -> set[str]:
    return {
        word.casefold()
        for word in WORD_PATTERN.findall(text)
        if word.casefold() not in STOPWORDS
    }


def explicit_methods(text: str) -> set[str]:
    return {match.casefold() for match in METHOD_PATTERN.findall(text)}


def chunk_quality_score(row: dict[str, Any]) -> float | None:
    text = str(row.get("text", "")).strip()
    if len(text) < 200 or not is_quality_evidence_text(text):
        return None
    if SKIP_PATTERN.search(text[:500]) or EMAIL_PATTERN.search(text[:500]):
        return None
    if text.count("|") >= 8 or "<latexit" in text:
        return None
    alpha_ratio = sum(character.isalpha() for character in text) / len(text)
    if alpha_ratio < 0.54:
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and sum(len(line) < 24 for line in lines) / len(lines) > 0.66:
        return None
    preview = normalize_space(clean_evidence_preview(text)[:850])
    score = 3.0 * len(INFORMATION_PATTERN.findall(preview))
    score += 2.0 * len(METHOD_PATTERN.findall(preview))
    score += min(len(re.findall(r"[.!?](?:\s|$)", preview)), 6) * 0.4
    score += 1.0 - abs(min(len(preview), 780) - 720) / 720
    if re.search(r"\b(?:we propose|we introduce|we show|we prove)\b", preview, re.I):
        score += 2.0
    if re.search(r"\b(?:abstract|introduction)\b", preview[:140], re.I):
        score -= 1.2
    return score


def sentence_candidates(row: dict[str, Any]) -> list[tuple[float, str]]:
    preview = normalize_space(clean_evidence_preview(row["text"])[:850])
    raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", preview)
    candidates: list[tuple[float, str]] = []
    for position, sentence in enumerate(raw_sentences):
        sentence = sentence.strip(" -")
        if not 65 <= len(sentence) <= 520:
            continue
        if SKIP_PATTERN.search(sentence) or EMAIL_PATTERN.search(sentence):
            continue
        if BAD_SENTENCE_PATTERN.search(sentence):
            continue
        alpha_ratio = sum(character.isalpha() for character in sentence) / len(sentence)
        if alpha_ratio < 0.58 or len(content_terms(sentence)) < 5:
            continue
        if not CLAIM_VERB_PATTERN.search(sentence):
            continue
        if sum(sentence.count(symbol) for symbol in "=<>∑λτβα") > 4:
            continue
        tokens = WORD_PATTERN.findall(sentence)
        if tokens and len({token.casefold() for token in tokens}) / len(tokens) < 0.48:
            continue
        score = 3.0 * len(INFORMATION_PATTERN.findall(sentence))
        score += 2.5 * len(METHOD_PATTERN.findall(sentence))
        score += 1.5 * bool(NUMBER_PATTERN.search(sentence))
        score += 1.0 * bool(re.search(r"\b(?:because|therefore|while|whereas|by|through)\b", sentence, re.I))
        score += min(len(sentence), 300) / 150
        score -= position * 0.05
        if GENERIC_PATTERN.search(sentence):
            score -= 2.0
        candidates.append((score, sentence))
    return sorted(candidates, key=lambda item: (-item[0], item[1]))


def classify_question(sentence: str) -> tuple[str, str, re.Pattern[str] | None]:
    for question_type, pattern, label in QUESTION_RULES:
        if pattern.search(sentence):
            return question_type, label, pattern
    return "mechanism", "核心机制", None


def display_anchor(row: dict[str, Any], sentence: str) -> str:
    methods = METHOD_PATTERN.findall(sentence)
    if methods:
        unique = list(dict.fromkeys(methods))
        return " / ".join(unique[:2])
    title = normalize_space(row["title"])
    if len(title) > 72:
        title = title[:69].rsplit(" ", 1)[0].rstrip() + "..."
    return f"《{title}》"


def focus_cue(
    sentence: str, pattern: re.Pattern[str] | None, label: str
) -> str:
    match = pattern.search(sentence) if pattern is not None else None
    words_with_spans = list(re.finditer(r"[A-Za-z0-9][A-Za-z0-9+_-]*", sentence))
    if not words_with_spans:
        return label
    if match is None:
        informative = [
            index for index, token in enumerate(words_with_spans)
            if token.group(0).casefold() not in STOPWORDS
        ]
        center = informative[0] if informative else 0
    else:
        center = min(
            range(len(words_with_spans)),
            key=lambda index: abs(words_with_spans[index].start() - match.start()),
        )
    start = max(0, center - 2)
    end = min(len(words_with_spans), center + 4)
    cue = " ".join(token.group(0) for token in words_with_spans[start:end])
    cue = cue.strip()
    if len(cue) > 68:
        cue = cue[:68].rsplit(" ", 1)[0].rstrip()
    return cue if cue else label


def build_question(
    row: dict[str, Any], sentence: str
) -> tuple[str, str]:
    question_type, label, pattern = classify_question(sentence)
    anchor = display_anchor(row, sentence)
    cue = focus_cue(sentence, pattern, label)
    focus = f"{label}（{cue}）"
    templates = {
        "privacy": f"根据证据，{anchor}如何处理{focus}？",
        "security": f"证据如何描述{anchor}在{focus}方面的攻击、防御或鲁棒性？",
        "communication": f"{anchor}如何处理{focus}相关的通信过程或开销？",
        "heterogeneity": f"{anchor}如何应对{focus}？",
        "personalization": f"{anchor}在{focus}方面采用了什么设计？",
        "comparison": f"在{focus}方面，证据对{anchor}给出了什么比较结论？",
        "experimental finding": f"关于{anchor}的{focus}，证据报告了什么结果？",
        "optimization": f"证据如何说明{anchor}的{focus}？",
        "limitation": f"证据指出{anchor}在{focus}方面有哪些局限或约束？",
        "method design": f"围绕{focus}，{anchor}采用了什么核心设计？",
        "motivation": f"证据如何解释{anchor}关注{focus}的动机或问题？",
        "mechanism": f"证据如何描述{anchor}的{focus}？",
    }
    return templates[question_type], question_type


def build_answer(sentence: str, question_type: str) -> str:
    prefix = ANSWER_PREFIXES[question_type]
    return f"{prefix}{sentence}"


def validate_old_checkpoint_row(
    row: dict[str, Any],
    metadata_by_id: dict[str, dict[str, Any]],
    manifest_by_id: dict[str, dict[str, Any]],
    assignments: dict[str, str],
) -> list[str]:
    reasons: list[str] = []
    if row.get("evidence_status") != "sufficient":
        reasons.append("not_sufficient")
    question = str(row.get("question", "")).strip()
    answer = str(row.get("answer", "")).strip()
    if len(question) < 8 or len(answer) < 8:
        reasons.append("question_or_answer_too_short")
    if BAD_OLD_QUESTION.search(question):
        reasons.append("question_contains_answer_or_prompt_artifact")
    evidence = row.get("evidence")
    if not isinstance(evidence, list) or len(evidence) != 1:
        reasons.append("evidence_must_have_one_chunk")
        return reasons
    item = evidence[0]
    chunk = metadata_by_id.get(str(item.get("chunk_id", "")))
    if chunk is None:
        reasons.append("unknown_chunk_id")
        return reasons
    for key in ("paper_id", "title", "page", "text"):
        if item.get(key) != chunk.get(key):
            reasons.append(f"evidence_{key}_mismatch")
    paper_id = chunk["paper_id"]
    split = assignments.get(paper_id)
    if row.get("source_paper_id") != paper_id:
        reasons.append("source_paper_mismatch")
    if row.get("split") != split:
        reasons.append("split_mismatch")
    if row.get("category") != manifest_by_id[paper_id]["category"]:
        reasons.append("category_mismatch")
    evidence_numbers = set(NUMBER_PATTERN.findall(chunk["text"]))
    unsupported_numbers = set(NUMBER_PATTERN.findall(answer)) - evidence_numbers
    if unsupported_numbers:
        reasons.append("answer_contains_unsupported_number")
    return reasons


def load_retained_old_samples(
    output_dir: Path,
    metadata_by_id: dict[str, dict[str, Any]],
    manifest_by_id: dict[str, dict[str, Any]],
    assignments: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    paths = [
        output_dir / "checkpoint_sufficient.jsonl",
        *sorted(output_dir.glob("checkpoint_sufficient_worker*.jsonl")),
    ]
    candidates: list[dict[str, Any]] = []
    for path in paths:
        if path.exists():
            candidates.extend(read_jsonl(path))

    retained: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()
    seen_question_evidence: set[tuple[str, str]] = set()
    per_paper: Counter[str] = Counter()
    for row in candidates:
        reasons = validate_old_checkpoint_row(
            row, metadata_by_id, manifest_by_id, assignments
        )
        evidence = row.get("evidence") or [{}]
        paper_id = str(row.get("source_paper_id", ""))
        split = assignments.get(paper_id)
        question_key = normalized(str(row.get("question", "")))
        pair_key = (question_key, str(evidence[0].get("chunk_id", "")))
        if row.get("id") in seen_ids:
            reasons.append("duplicate_id")
        if question_key in seen_questions:
            reasons.append("duplicate_sufficient_question")
        if pair_key in seen_question_evidence:
            reasons.append("duplicate_question_evidence")
        if split and per_paper[paper_id] >= SUFFICIENT_PER_PAPER[split]:
            reasons.append("paper_sufficient_quota_exceeded")
        if reasons:
            rejected.append({
                "checkpoint_file": row.get("_checkpoint_file"),
                "checkpoint_line": row.get("_checkpoint_line"),
                "id": row.get("id"),
                "reasons": sorted(set(reasons)),
            })
            continue

        clean = {
            key: value for key, value in row.items()
            if not key.startswith("_checkpoint_") and key != "messages"
        }
        clean["retained_from_checkpoint"] = row.get("_checkpoint_file")
        attach_messages(clean)
        retained.append(clean)
        seen_ids.add(clean["id"])
        seen_questions.add(question_key)
        seen_question_evidence.add(pair_key)
        per_paper[paper_id] += 1

    audit = {
        "checkpoint_files": [str(path) for path in paths if path.exists()],
        "scanned_count": len(candidates),
        "retained_count": len(retained),
        "rejected_count": len(rejected),
        "rejected": rejected,
        "retained_by_checkpoint": dict(sorted(Counter(
            row["retained_from_checkpoint"] for row in retained
        ).items())),
        "retained_by_paper": dict(sorted(per_paper.items())),
    }
    return retained, audit


def rank_chunks(
    metadata: list[dict[str, Any]], assignments: dict[str, str]
) -> dict[str, list[dict[str, Any]]]:
    ranked: dict[str, list[tuple[float, dict[str, Any]]]] = defaultdict(list)
    fallback: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in metadata:
        if row["paper_id"] not in assignments:
            continue
        score = chunk_quality_score(row)
        if score is not None and sentence_candidates(row):
            ranked[row["paper_id"]].append((score, row))
        if (
            len(row["text"]) >= 160
            and is_quality_evidence_text(row["text"])
            and not SKIP_PATTERN.search(row["text"][:500])
            and not EMAIL_PATTERN.search(row["text"][:500])
            and sentence_candidates(row)
        ):
            fallback[row["paper_id"]].append(row)

    result: dict[str, list[dict[str, Any]]] = {}
    for paper_id in assignments:
        primary = [
            row for _, row in sorted(
                ranked.get(paper_id, []),
                key=lambda item: (-item[0], item[1]["chunk_id"]),
            )
        ]
        seen = {row["chunk_id"] for row in primary}
        primary.extend(
            row for row in sorted(
                fallback.get(paper_id, []), key=lambda item: item["chunk_id"]
            )
            if row["chunk_id"] not in seen
        )
        if len(primary) < SUFFICIENT_PER_PAPER[assignments[paper_id]]:
            raise ValueError(
                f"Only {len(primary)} usable chunks for {paper_id}"
            )
        result[paper_id] = primary
    return result


def checkpoint_state(
    path: Path,
    samples: list[dict[str, Any]],
    assignments: dict[str, str],
    old_audit: dict[str, Any],
) -> None:
    atomic_write_json(path, {
        "builder": "codex_offline_real_evidence",
        "accepted_sufficient": len(samples),
        "retained_old_samples": old_audit["retained_count"],
        "new_codex_samples": sum(
            row.get("source_type") == "codex_generated_from_real_evidence"
            for row in samples
        ),
        "per_paper_counts": dict(sorted(Counter(
            row["source_paper_id"] for row in samples
        ).items())),
        "paper_splits": dict(sorted(assignments.items())),
    })


def build_sufficient(
    args: argparse.Namespace,
    retained: list[dict[str, Any]],
    old_audit: dict[str, Any],
    manifest_by_id: dict[str, dict[str, Any]],
    metadata_by_id: dict[str, dict[str, Any]],
    assignments: dict[str, str],
    ranked_chunks: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    checkpoint_path = args.output_dir / "checkpoint_codex_v3_sufficient.jsonl"
    state_path = args.output_dir / "checkpoint_codex_v3_state.json"

    expected_retained_ids = {row["id"] for row in retained}
    if checkpoint_path.exists():
        resumed = read_jsonl(checkpoint_path)
        for row in resumed:
            row.pop("_checkpoint_file", None)
            row.pop("_checkpoint_line", None)
        if not expected_retained_ids.issubset({row["id"] for row in resumed}):
            raise ValueError(
                "Existing Codex checkpoint does not contain the retained old set"
            )
        samples = resumed
    else:
        samples = list(retained)
        atomic_write_jsonl(checkpoint_path, samples)
        checkpoint_state(state_path, samples, assignments, old_audit)

    seen_ids = {row["id"] for row in samples}
    seen_questions = {normalized(row["question"]) for row in samples}
    seen_answers = {normalized(row["answer"]) for row in samples}
    seen_pairs = {
        (normalized(row["question"]), row["evidence"][0]["chunk_id"])
        for row in samples
    }
    used_support = {
        normalized(str(row.get("support_sentence", row["answer"])))
        for row in samples
    }
    per_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in samples:
        paper_id = row["source_paper_id"]
        if paper_id not in assignments:
            raise ValueError(f"Unknown source paper in Codex checkpoint: {paper_id}")
        if row["split"] != assignments[paper_id]:
            raise ValueError(f"Split mismatch in Codex checkpoint: {row['id']}")
        per_paper[paper_id].append(row)

    added_since_checkpoint = 0
    for paper_id in sorted(assignments):
        split = assignments[paper_id]
        target = SUFFICIENT_PER_PAPER[split]
        needed = target - len(per_paper[paper_id])
        if needed < 0:
            raise ValueError(f"Sufficient quota exceeded for {paper_id}")
        if needed == 0:
            continue

        for chunk in ranked_chunks[paper_id]:
            if needed == 0:
                break
            for _, sentence in sentence_candidates(chunk):
                if normalized(sentence) in used_support:
                    continue
                question, question_type = build_question(chunk, sentence)
                answer = build_answer(sentence, question_type)
                question_key = normalized(question)
                answer_key = normalized(answer)
                pair_key = (question_key, chunk["chunk_id"])
                if (
                    question_key in seen_questions
                    or answer_key in seen_answers
                    or pair_key in seen_pairs
                ):
                    continue
                digest = hashlib.sha256(
                    f"{paper_id}|{chunk['chunk_id']}|{question}".encode("utf-8")
                ).hexdigest()[:12]
                sample_id = f"EF-{split.upper()}-CX-{digest}"
                if sample_id in seen_ids:
                    continue
                sample = attach_messages({
                    "id": sample_id,
                    "category": manifest_by_id[paper_id]["category"],
                    "question": question,
                    "evidence_status": "sufficient",
                    "evidence": [make_evidence(chunk)],
                    "answer": answer,
                    "source_type": "codex_generated_from_real_evidence",
                    "source_paper_id": paper_id,
                    "split": split,
                    "question_type": question_type,
                    "support_sentence": sentence,
                    "construction_mode": "deterministic_extractive_from_v3_chunk",
                })
                append_jsonl(checkpoint_path, sample)
                samples.append(sample)
                per_paper[paper_id].append(sample)
                seen_ids.add(sample_id)
                seen_questions.add(question_key)
                seen_answers.add(answer_key)
                seen_pairs.add(pair_key)
                used_support.add(normalized(sentence))
                needed -= 1
                added_since_checkpoint += 1
                if added_since_checkpoint >= args.checkpoint_every:
                    checkpoint_state(
                        state_path, samples, assignments, old_audit
                    )
                    added_since_checkpoint = 0
                break
        if needed:
            raise ValueError(f"Could not fill {needed} sufficient rows for {paper_id}")

    checkpoint_state(state_path, samples, assignments, old_audit)
    expected = sum(
        SUFFICIENT_PER_PAPER[split] for split in assignments.values()
    )
    if len(samples) != expected:
        raise ValueError(f"Expected {expected} sufficient rows, got {len(samples)}")
    return samples


def negative_overlap_score(
    source: dict[str, Any], candidate: dict[str, Any]
) -> float:
    source_terms = content_terms(
        source["question"] + " " + str(source.get("support_sentence", ""))
    )
    candidate_terms = content_terms(clean_evidence_preview(candidate["text"])[:850])
    overlap = len(source_terms & candidate_terms) / max(len(source_terms), 1)
    same_type_bonus = 0.05 * any(
        term in candidate_terms
        for term in content_terms(source.get("question_type", ""))
    )
    return overlap + same_type_bonus


def choose_negative_chunk(
    source: dict[str, Any],
    ranked_chunks: dict[str, list[dict[str, Any]]],
    assignments: dict[str, str],
    manifest_by_id: dict[str, dict[str, Any]],
    use_counts: Counter[str],
) -> tuple[dict[str, Any], str]:
    source_paper = source["source_paper_id"]
    source_split = source["split"]
    source_category = source["category"]
    blocked_methods = explicit_methods(source["question"])

    pools = (
        (
            "same_category_same_split_other_paper",
            [
                paper_id for paper_id, split in assignments.items()
                if split == source_split
                and paper_id != source_paper
                and manifest_by_id[paper_id]["category"] == source_category
            ],
        ),
        (
            "same_split_related_other_category",
            [
                paper_id for paper_id, split in assignments.items()
                if split == source_split and paper_id != source_paper
            ],
        ),
    )
    for scope, paper_ids in pools:
        candidates: list[tuple[float, int, str, dict[str, Any]]] = []
        for paper_id in paper_ids:
            for chunk in ranked_chunks[paper_id][:24]:
                text_lower = chunk["text"].casefold()
                if blocked_methods and any(
                    method in text_lower for method in blocked_methods
                ):
                    continue
                score = negative_overlap_score(source, chunk)
                candidates.append((
                    score,
                    -use_counts[chunk["chunk_id"]],
                    chunk["chunk_id"],
                    chunk,
                ))
        if candidates:
            _, _, _, selected = max(candidates, key=lambda item: item[:3])
            return selected, scope
    raise ValueError(f"No safe negative evidence for {source['id']}")


def build_insufficient(
    sufficient: list[dict[str, Any]],
    ranked_chunks: dict[str, list[dict[str, Any]]],
    assignments: dict[str, str],
    manifest_by_id: dict[str, dict[str, Any]],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sufficient:
        by_paper[row["source_paper_id"]].append(row)

    rows: list[dict[str, Any]] = []
    scope_counts: Counter[str] = Counter()
    negative_use_counts: Counter[str] = Counter()
    for paper_id in sorted(assignments):
        split = assignments[paper_id]
        count = INSUFFICIENT_PER_PAPER[split]
        choices = sorted(
            by_paper[paper_id],
            key=lambda row: stable_int(f"{seed}|negative|{row['id']}"),
        )[:count]
        if len(choices) != count:
            raise ValueError(f"Not enough sufficient sources for {paper_id}")
        for source in choices:
            negative, scope = choose_negative_chunk(
                source,
                ranked_chunks,
                assignments,
                manifest_by_id,
                negative_use_counts,
            )
            negative_use_counts[negative["chunk_id"]] += 1
            scope_counts[scope] += 1
            digest = hashlib.sha256(
                f"{source['id']}|{negative['chunk_id']}".encode("utf-8")
            ).hexdigest()[:12]
            rows.append(attach_messages({
                "id": f"EF-{split.upper()}-NEG-{digest}",
                "category": source["category"],
                "question": source["question"],
                "evidence_status": "insufficient",
                "evidence": [make_evidence(negative)],
                "answer": REFUSAL_ANSWER,
                "source_type": "codex_generated_from_real_evidence",
                "source_paper_id": paper_id,
                "split": split,
                "question_type": source.get("question_type", "mechanism"),
                "derived_from_id": source["id"],
                "negative_selection_scope": scope,
                "construction_mode": "same_split_related_negative_evidence",
            }))
    return rows, dict(sorted(scope_counts.items()))


def duplicate_statistics(samples: list[dict[str, Any]]) -> dict[str, int]:
    question_counts = Counter(normalized(row["question"]) for row in samples)
    answer_counts = Counter(normalized(row["answer"]) for row in samples)
    pair_counts = Counter(
        (normalized(row["question"]), row["evidence"][0]["chunk_id"])
        for row in samples
    )
    sufficient = [row for row in samples if row["evidence_status"] == "sufficient"]
    sufficient_questions = Counter(normalized(row["question"]) for row in sufficient)
    sufficient_answers = Counter(normalized(row["answer"]) for row in sufficient)
    return {
        "all_exact_question_duplicate_excess": sum(
            count - 1 for count in question_counts.values() if count > 1
        ),
        "all_exact_answer_duplicate_excess": sum(
            count - 1 for count in answer_counts.values() if count > 1
        ),
        "question_evidence_duplicate_excess": sum(
            count - 1 for count in pair_counts.values() if count > 1
        ),
        "sufficient_exact_question_duplicate_excess": sum(
            count - 1 for count in sufficient_questions.values() if count > 1
        ),
        "sufficient_exact_answer_duplicate_excess": sum(
            count - 1 for count in sufficient_answers.values() if count > 1
        ),
        "intentional_sufficient_insufficient_question_pairs": sum(
            row["evidence_status"] == "insufficient" for row in samples
        ),
        "intentional_fixed_refusal_duplicate_excess": max(
            sum(row["answer"] == REFUSAL_ANSWER for row in samples) - 1, 0
        ),
    }


def validate_dataset(
    samples: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
    metadata_by_id: dict[str, dict[str, Any]],
    assignments: dict[str, str],
) -> dict[str, Any]:
    errors: list[str] = []
    ids = [row["id"] for row in samples]
    if len(ids) != len(set(ids)):
        errors.append("duplicate_ids")

    split_counts = Counter(row["split"] for row in samples)
    if dict(split_counts) != EXPECTED_SPLITS:
        errors.append(f"split_counts={dict(split_counts)}")
    status_counts = Counter(row["evidence_status"] for row in samples)
    if status_counts != Counter({"sufficient": 1120, "insufficient": 380}):
        errors.append(f"status_counts={dict(status_counts)}")
    category_counts = Counter(row["category"] for row in samples)
    if set(category_counts.values()) != {75} or len(category_counts) != 20:
        errors.append("category_distribution_is_not_20x75")
    source_counts = Counter(row["source_paper_id"] for row in samples)
    if len(source_counts) != 100:
        errors.append(f"paper_coverage={len(source_counts)}")
    for paper_id, split in assignments.items():
        if source_counts[paper_id] != TOTAL_PER_PAPER[split]:
            errors.append(
                f"paper_quota:{paper_id}={source_counts[paper_id]}"
            )

    traceability_errors: list[str] = []
    for row in samples:
        if row["split"] != assignments[row["source_paper_id"]]:
            traceability_errors.append(f"source_split:{row['id']}")
        if len(row.get("evidence", [])) != 1:
            traceability_errors.append(f"evidence_count:{row['id']}")
            continue
        evidence = row["evidence"][0]
        metadata = metadata_by_id.get(evidence.get("chunk_id"))
        if metadata is None:
            traceability_errors.append(f"unknown_chunk:{row['id']}")
            continue
        for key in ("paper_id", "title", "page", "text", "source_file"):
            if evidence.get(key) != metadata.get(key):
                traceability_errors.append(f"{key}_mismatch:{row['id']}")
        if assignments[evidence["paper_id"]] != row["split"]:
            traceability_errors.append(f"evidence_split:{row['id']}")
        if row["evidence_status"] == "insufficient":
            overlap = explicit_methods(row["question"]) & explicit_methods(
                evidence["text"]
            )
            if overlap:
                traceability_errors.append(
                    f"negative_method_overlap:{row['id']}:{sorted(overlap)}"
                )

    duplicates = duplicate_statistics(samples)
    if duplicates["sufficient_exact_question_duplicate_excess"]:
        errors.append("duplicate_sufficient_questions")
    if duplicates["sufficient_exact_answer_duplicate_excess"]:
        errors.append("duplicate_sufficient_answers")
    if duplicates["question_evidence_duplicate_excess"]:
        errors.append("duplicate_question_evidence")
    if traceability_errors:
        errors.append(f"traceability_errors={len(traceability_errors)}")
    if errors:
        raise ValueError("Dataset validation failed: " + "; ".join(errors[:20]))

    paper_sets = {
        split: {
            paper_id for paper_id, assigned in assignments.items()
            if assigned == split
        }
        for split in EXPECTED_SPLITS
    }
    return {
        "passed": True,
        "paper_level_leakage": False,
        "paper_overlap": {
            "train_val": sorted(paper_sets["train"] & paper_sets["val"]),
            "train_test": sorted(paper_sets["train"] & paper_sets["test"]),
            "val_test": sorted(paper_sets["val"] & paper_sets["test"]),
        },
        "traceability_error_count": len(traceability_errors),
        "all_evidence_exactly_matches_v3_metadata": True,
        "manifest_paper_count": len(manifest),
        "duplicates": duplicates,
    }


def token_statistics(tokenizer: Any, samples: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = [
        len(apply_chat_template_ids(
            tokenizer, row["messages"], add_generation_prompt=False
        ))
        for row in samples
    ]
    stats: dict[str, Any] = {
        "min": min(lengths),
        "mean": mean(lengths),
        "median": median(lengths),
        "p90": percentile(lengths, 0.90),
        "p95": percentile(lengths, 0.95),
        "p99": percentile(lengths, 0.99),
        "max": max(lengths),
    }
    thresholds = (512, 1024, 1536, 2048)
    for threshold in thresholds:
        count = sum(length > threshold for length in lengths)
        stats[f"over_{threshold}_count"] = count
        stats[f"over_{threshold}_ratio"] = count / len(lengths)
    selected = next(
        (threshold for threshold in thresholds if max(lengths) <= threshold),
        2048,
    )
    if max(lengths) > 2048:
        selected = int((max(lengths) + 127) // 128 * 128)
    stats["selected_max_length"] = selected
    return stats


def finalize(
    args: argparse.Namespace,
    sufficient: list[dict[str, Any]],
    insufficient: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
    metadata_by_id: dict[str, dict[str, Any]],
    assignments: dict[str, str],
    old_audit: dict[str, Any],
    negative_scopes: dict[str, int],
) -> dict[str, Any]:
    samples = sufficient + insufficient
    samples.sort(key=lambda row: (row["split"], row["id"]))
    validation = validate_dataset(
        samples, manifest, metadata_by_id, assignments
    )

    by_split = {
        split: [row for row in samples if row["split"] == split]
        for split in EXPECTED_SPLITS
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

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        resolve_model_source(args.model_name, args.local_files_only),
        local_files_only=args.local_files_only,
    )
    token_stats = token_statistics(tokenizer, samples)
    category_counts = Counter(row["category"] for row in samples)
    paper_counts = Counter(row["source_paper_id"] for row in samples)
    source_counts = Counter(row["source_type"] for row in samples)
    question_type_counts = Counter(
        row.get("question_type", "unknown") for row in samples
    )
    stats = {
        "builder": "codex_offline_real_evidence",
        "local_qwen_generation_used": False,
        "total_samples": len(samples),
        "split_counts": {
            split: len(rows) for split, rows in by_split.items()
        },
        "evidence_status_counts": dict(sorted(Counter(
            row["evidence_status"] for row in samples
        ).items())),
        "category_counts": dict(sorted(category_counts.items())),
        "question_type_counts": dict(sorted(question_type_counts.items())),
        "paper_coverage": len(paper_counts),
        "corpus_paper_count": len(manifest),
        "paper_sample_min": min(paper_counts.values()),
        "paper_sample_max": max(paper_counts.values()),
        "source_type_counts": dict(sorted(source_counts.items())),
        "old_checkpoint_audit": old_audit,
        "negative_selection_scopes": negative_scopes,
        "validation": validation,
        "token_lengths": token_stats,
        "selected_max_length": token_stats["selected_max_length"],
        "manual_review_count": len(review),
        "manual_review_sufficient": 20,
        "manual_review_insufficient": 10,
        "paper_assignments": dict(sorted(assignments.items())),
        "paths": {
            "manifest": str(args.manifest),
            "metadata": str(args.metadata),
            "output_dir": str(args.output_dir),
        },
    }
    atomic_write_json(args.output_dir / "dataset_stats.json", stats)
    atomic_write_json(
        args.output_dir / "retained_checkpoint_audit.json", old_audit
    )
    return stats


def main() -> int:
    args = parse_args()
    if args.checkpoint_every < 1:
        raise ValueError("--checkpoint_every must be positive")
    manifest = read_corpus_jsonl(args.manifest)
    metadata = read_corpus_jsonl(args.metadata)
    if len(manifest) != 100 or len(metadata) != 7000:
        raise ValueError(
            f"Expected 100 papers/7000 chunks, got {len(manifest)}/{len(metadata)}"
        )
    manifest_by_id = {row["paper_id"]: row for row in manifest}
    metadata_by_id = {row["chunk_id"]: row for row in metadata}
    if len(manifest_by_id) != 100 or len(metadata_by_id) != 7000:
        raise ValueError("Manifest or metadata contains duplicate IDs")

    assignments = assign_paper_splits(manifest, args.seed)
    split_paper_counts = Counter(assignments.values())
    if split_paper_counts != Counter({"train": 60, "val": 20, "test": 20}):
        raise ValueError(f"Unexpected paper split: {dict(split_paper_counts)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    retained, old_audit = load_retained_old_samples(
        args.output_dir,
        metadata_by_id,
        manifest_by_id,
        assignments,
    )
    print(json.dumps({
        "old_checkpoint_scanned": old_audit["scanned_count"],
        "old_checkpoint_retained": old_audit["retained_count"],
        "old_checkpoint_rejected": old_audit["rejected_count"],
    }, ensure_ascii=False), flush=True)

    ranked = rank_chunks(metadata, assignments)
    sufficient = build_sufficient(
        args,
        retained,
        old_audit,
        manifest_by_id,
        metadata_by_id,
        assignments,
        ranked,
    )
    insufficient, negative_scopes = build_insufficient(
        sufficient, ranked, assignments, manifest_by_id, args.seed
    )
    stats = finalize(
        args,
        sufficient,
        insufficient,
        manifest,
        metadata_by_id,
        assignments,
        old_audit,
        negative_scopes,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
