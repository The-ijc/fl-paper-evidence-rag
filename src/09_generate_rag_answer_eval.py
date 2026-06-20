import json
import random
import sys
from collections import Counter
from pathlib import Path

from rag_agent import FLResearchAgent


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CASES_PATH = PROJECT_ROOT / "data" / "evaluation" / "rag_answer_eval_cases.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results"
PREDICTIONS_PATH = RESULTS_DIR / "rag_answer_eval_predictions.jsonl"
SCORE_TEMPLATE_PATH = RESULTS_DIR / "rag_answer_eval_manual_score_template.md"

TOP_K = 3
RANDOM_SEED = 42


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


def load_cases(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"找不到评测用例文件：{path}")

    cases = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path} 第 {line_number} 行不是合法 JSON：{error}"
                ) from error

            required_fields = {
                "id",
                "question",
                "expected_key_points",
                "expected_source_keywords",
                "scoring_notes",
            }
            missing_fields = sorted(required_fields - set(item))

            if missing_fields:
                raise ValueError(
                    f"{path} 第 {line_number} 行缺少字段：{missing_fields}"
                )

            key_point_count = len(item["expected_key_points"])
            if key_point_count < 3 or key_point_count > 5:
                raise ValueError(
                    f"{item['id']} 的 expected_key_points 数量应为 3 到 5 条，"
                    f"当前为 {key_point_count} 条。"
                )

            cases.append(item)

    if len(cases) != 15:
        raise RuntimeError(f"期望 15 条评测样本，实际读取 {len(cases)} 条。")

    return cases


def source_matches_expected(source: dict, keywords: list[str]) -> bool:
    source_text = (
        f"{source.get('source_file', '')} "
        f"{source.get('source_stem', '')}"
    ).lower()

    return any(keyword.lower() in source_text for keyword in keywords)


def has_expected_source(sources: list[dict], keywords: list[str]) -> bool:
    return any(
        source_matches_expected(source, keywords)
        for source in sources
    )


def is_evidence_insufficient_answer(answer: str) -> bool:
    markers = [
        "证据不足",
        "无法可靠回答",
        "没有检索到",
        "不足以确认",
        "不能确认",
    ]

    return any(marker in answer for marker in markers)


def serialize_sources(sources: list[dict]) -> list[dict]:
    serialized = []

    for source in sources:
        serialized.append(
            {
                "source_file": source.get("source_file"),
                "source_stem": source.get("source_stem"),
                "page": source.get("page"),
                "score": round(float(source.get("score", 0.0)), 4),
                "chunk_id": source.get("chunk_id"),
                "semantic_rank": source.get("semantic_rank"),
                "selection_reason": source.get(
                    "selection_reason",
                    "semantic",
                ),
                "text": source.get("text", ""),
            }
        )

    return serialized


def run_predictions(cases: list[dict]) -> list[dict]:
    agent = FLResearchAgent()
    predictions = []

    for index, case in enumerate(cases, start=1):
        print("=" * 90)
        print(f"[{index}/{len(cases)}] {case['id']}")
        print(case["question"])

        result = agent.ask(case["question"], top_k=TOP_K)
        sources = serialize_sources(result["sources"])
        source_hit = has_expected_source(
            sources=sources,
            keywords=case["expected_source_keywords"],
        )
        evidence_insufficient = is_evidence_insufficient_answer(
            result["answer"]
        )

        prediction = {
            "id": case["id"],
            "question": case["question"],
            "route": result["route"],
            "answer": result["answer"],
            "sources": sources,
            "selection_reason": [
                source.get("selection_reason", "semantic")
                for source in sources
            ],
            "expected_key_points": case["expected_key_points"],
            "expected_source_keywords": case["expected_source_keywords"],
            "scoring_notes": case["scoring_notes"],
            "source_hit": source_hit,
            "evidence_insufficient": evidence_insufficient,
        }
        predictions.append(prediction)

        print(f"route={prediction['route']}")
        print(f"source_hit={source_hit}")
        print(f"evidence_insufficient={evidence_insufficient}")

    return predictions


def write_predictions(predictions: list[dict], path: Path) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        for prediction in predictions:
            file.write(json.dumps(prediction, ensure_ascii=False) + "\n")


def build_score_template(predictions: list[dict]) -> str:
    lines = [
        "# RAG Answer Evaluation Manual Score Template",
        "",
        "评分规则：",
        "- 2 分：核心事实正确，覆盖大部分关键点，且未明显编造。",
        "- 1 分：方向正确但遗漏关键机制，或表达较泛。",
        "- 0 分：事实错误、明显幻觉、没有回答问题。",
        "",
        "请人工填写每题得分和备注。",
        "",
    ]

    for prediction in predictions:
        lines.extend(
            [
                f"## {prediction['id']}",
                "",
                f"Question: {prediction['question']}",
                "",
                f"Route: `{prediction['route']}`",
                "",
                "Expected key points:",
            ]
        )

        for point in prediction["expected_key_points"]:
            lines.append(f"- {point}")

        lines.extend(
            [
                "",
                "Expected source keywords: "
                + ", ".join(prediction["expected_source_keywords"]),
                "",
                "Retrieved sources:",
            ]
        )

        for rank, source in enumerate(prediction["sources"], start=1):
            lines.append(
                f"- [{rank}] {source['source_file']} p.{source['page']} "
                f"score={source['score']:.4f} "
                f"reason={source['selection_reason']}"
            )

        lines.extend(
            [
                "",
                f"Source hit: `{prediction['source_hit']}`",
                f"Evidence insufficient refusal: `{prediction['evidence_insufficient']}`",
                "",
                "Answer:",
                "",
                prediction["answer"],
                "",
                "Manual score (0/1/2): ____",
                "",
                "Manual notes: ____",
                "",
            ]
        )

    lines.extend(
        [
            "## Summary",
            "",
            "Total score: ____ / 30",
            "",
            "Average score: ____ / 2",
            "",
            "Evidence hit rate: ____ / 15 = ____%",
            "",
            "Evidence-insufficient refusal count: ____",
            "",
            "Overall notes: ____",
            "",
        ]
    )

    return "\n".join(lines)


def write_score_template(predictions: list[dict], path: Path) -> None:
    path.write_text(
        build_score_template(predictions),
        encoding="utf-8",
    )


def summarize(predictions: list[dict]) -> dict:
    route_distribution = dict(
        sorted(Counter(item["route"] for item in predictions).items())
    )
    source_hit_count = sum(1 for item in predictions if item["source_hit"])
    refusal_count = sum(
        1
        for item in predictions
        if item["evidence_insufficient"]
    )

    return {
        "prediction_path": str(PREDICTIONS_PATH),
        "score_template_path": str(SCORE_TEMPLATE_PATH),
        "route_distribution": route_distribution,
        "source_hit_count": source_hit_count,
        "total_cases": len(predictions),
        "evidence_insufficient_refusal_count": refusal_count,
    }


def print_sample_results(predictions: list[dict]) -> None:
    rng = random.Random(RANDOM_SEED)
    samples = rng.sample(predictions, 3)

    print("\n" + "=" * 90)
    print("随机展示 3 条完整结果：")

    for prediction in samples:
        print("=" * 90)
        print(json.dumps(prediction, ensure_ascii=False, indent=2))


def main() -> None:
    cases = load_cases(CASES_PATH)
    predictions = run_predictions(cases)

    write_predictions(predictions, PREDICTIONS_PATH)
    write_score_template(predictions, SCORE_TEMPLATE_PATH)

    summary = summarize(predictions)

    print("\n" + "=" * 90)
    print("端到端 RAG 回答评测生成完成。")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    print_sample_results(predictions)


if __name__ == "__main__":
    main()
