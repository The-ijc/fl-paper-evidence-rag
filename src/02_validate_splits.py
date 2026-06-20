import json
import re
from pathlib import Path
from collections import Counter


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "formal"

TRAIN_FILE = DATA_DIR / "train.jsonl"
VAL_FILE = DATA_DIR / "val.jsonl"
TEST_FILE = DATA_DIR / "test.jsonl"


def normalize_question(text: str) -> str:
    """
    用于检查“完全重复或几乎完全重复”的问题。
    会忽略空格、换行和大小写差异。
    """
    text = text.lower().strip()
    text = re.sub(r"\s+", "", text)
    return text


def load_jsonl(path: Path) -> list[dict]:
    """逐行读取 JSONL 文件。"""
    samples = []

    if not path.exists():
        raise FileNotFoundError(f"未找到文件：{path}")

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                sample = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path.name} 第 {line_number} 行 JSON 格式错误：{error}"
                )

            samples.append(sample)

    return samples


def validate_sample(sample: dict, file_name: str, index: int) -> tuple[str, str]:
    """
    检查单条样本，并返回 question 和 answer。
    """

    if "messages" not in sample:
        raise ValueError(f"{file_name} 第 {index} 条缺少 messages 字段。")

    messages = sample["messages"]

    if not isinstance(messages, list):
        raise ValueError(f"{file_name} 第 {index} 条的 messages 不是列表。")

    if len(messages) < 2:
        raise ValueError(f"{file_name} 第 {index} 条消息少于 2 条。")

    if messages[0].get("role") != "user":
        raise ValueError(f"{file_name} 第 {index} 条第一条消息不是 user。")

    if messages[1].get("role") != "assistant":
        raise ValueError(f"{file_name} 第 {index} 条第二条消息不是 assistant。")

    question = messages[0].get("content", "").strip()
    answer = messages[1].get("content", "").strip()

    if not question:
        raise ValueError(f"{file_name} 第 {index} 条问题为空。")

    if not answer:
        raise ValueError(f"{file_name} 第 {index} 条答案为空。")

    return question, answer


def inspect_split(name: str, samples: list[dict]) -> set[str]:
    """
    检查一个数据划分内部的格式与重复问题。
    返回标准化后的问题集合，用于检查跨集合重叠。
    """

    normalized_questions = []
    answer_lengths = []

    for index, sample in enumerate(samples, start=1):
        question, answer = validate_sample(sample, name, index)

        normalized_questions.append(normalize_question(question))
        answer_lengths.append(len(answer))

    counter = Counter(normalized_questions)
    duplicate_questions = [
        question for question, count in counter.items() if count > 1
    ]

    print("=" * 70)
    print(f"{name} 检查结果")
    print(f"样本数量：{len(samples)}")
    print(f"平均答案长度：{sum(answer_lengths) / len(answer_lengths):.1f} 字")

    if duplicate_questions:
        print(f"⚠ 内部重复问题数：{len(duplicate_questions)}")
        print("前 5 个重复问题：")
        for question in duplicate_questions[:5]:
            print("-", question)
    else:
        print("✓ 未发现内部完全重复问题。")

    return set(normalized_questions)


def check_overlap(
    name_a: str,
    questions_a: set[str],
    name_b: str,
    questions_b: set[str],
) -> None:
    """检查两个数据划分之间是否存在完全重复问题。"""

    overlap = questions_a & questions_b

    print("\n" + "-" * 70)
    print(f"{name_a} 与 {name_b} 的重复问题检查")

    if overlap:
        print(f"⚠ 发现 {len(overlap)} 个完全重复问题：")
        for question in list(overlap)[:10]:
            print("-", question)
    else:
        print("✓ 未发现完全重复问题。")


def main():
    train_samples = load_jsonl(TRAIN_FILE)
    val_samples = load_jsonl(VAL_FILE)
    test_samples = load_jsonl(TEST_FILE)

    train_questions = inspect_split("train.jsonl", train_samples)
    val_questions = inspect_split("val.jsonl", val_samples)
    test_questions = inspect_split("test.jsonl", test_samples)

    check_overlap("train", train_questions, "val", val_questions)
    check_overlap("train", train_questions, "test", test_questions)
    check_overlap("val", val_questions, "test", test_questions)

    print("\n" + "=" * 70)
    print("正式数据集检查完成。")
    print("=" * 70)


if __name__ == "__main__":
    main()