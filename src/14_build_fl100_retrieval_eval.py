import json
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "knowledge" / "papers_manifest.jsonl"
CANDIDATES_PATH = PROJECT_ROOT / "data" / "knowledge" / "paper_candidates.jsonl"
OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "retrieval_eval_100papers.jsonl"
)


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def abstract_excerpt(abstract: str) -> str:
    cleaned = " ".join(abstract.split())
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    for sentence in sentences:
        sentence = sentence.strip()
        if 80 <= len(sentence) <= 280:
            return sentence
    return cleaned[:260].rstrip(" ,;:") + ("..." if len(cleaned) > 260 else "")


def main() -> None:
    manifest = load_jsonl(MANIFEST_PATH)
    if len(manifest) < 100:
        raise RuntimeError("The selected 100-paper manifest is incomplete.")

    candidates = load_jsonl(CANDIDATES_PATH)
    abstracts = {
        item["normalized_title"]: item.get("abstract", "")
        for item in candidates
    }
    by_category = defaultdict(list)
    for paper in manifest:
        by_category[paper["category"]].append(paper)

    missing_categories = [
        category
        for category, papers in by_category.items()
        if len(papers) < 3
    ]
    if missing_categories:
        raise RuntimeError(
            "Need at least three validated papers per category: "
            + ", ".join(sorted(missing_categories))
        )

    cases = []
    case_number = 1

    for category in sorted(by_category):
        papers = sorted(
            by_category[category],
            key=lambda item: (item["year"], item["paper_id"]),
        )
        direct = papers[0]
        mechanism = next(
            (
                paper
                for paper in papers[1:]
                if abstracts.get(normalize_title(paper["title"]), "")
            ),
            papers[1],
        )
        comparison = papers[2]
        mechanism_abstract = abstracts.get(
            normalize_title(mechanism["title"]),
            "",
        )

        cases.append(
            {
                "id": f"FL100-R{case_number:03d}",
                "question": (
                    "Which paper in the corpus introduced or directly studies "
                    f"\"{direct['title']}\"?"
                ),
                "expected_papers": [direct["paper_id"]],
                "category": category,
                "difficulty": "easy",
                "question_type": "direct_paper_identification",
                "grounding": {"titles": [direct["title"]]},
            }
        )
        case_number += 1

        excerpt = abstract_excerpt(mechanism_abstract)
        if excerpt:
            mechanism_question = (
                "Which paper addresses the following research problem or "
                f"mechanism? {excerpt}"
            )
        else:
            mechanism_question = (
                "Which paper investigates the method or problem named "
                f"\"{mechanism['title']}\"?"
            )
        cases.append(
            {
                "id": f"FL100-R{case_number:03d}",
                "question": mechanism_question,
                "expected_papers": [mechanism["paper_id"]],
                "category": category,
                "difficulty": "medium",
                "question_type": "method_mechanism",
                "grounding": {
                    "titles": [mechanism["title"]],
                    "abstract_excerpt": excerpt,
                },
            }
        )
        case_number += 1

        cases.append(
            {
                "id": f"FL100-R{case_number:03d}",
                "question": (
                    "Which papers should be retrieved to compare "
                    f"\"{direct['title']}\" with \"{comparison['title']}\"?"
                ),
                "expected_papers": [
                    direct["paper_id"],
                    comparison["paper_id"],
                ],
                "category": category,
                "difficulty": "hard",
                "question_type": "comparison",
                "grounding": {
                    "titles": [direct["title"], comparison["title"]]
                },
            }
        )
        case_number += 1

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for case in cases:
            file.write(json.dumps(case, ensure_ascii=False) + "\n")

    print(f"Wrote {len(cases)} grounded retrieval cases to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
