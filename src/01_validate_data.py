import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "fl_sft_seed.jsonl"


def validate_sample(sample: dict, line_number: int) -> None:
    """
    检查一条训练样本是否满足我们规定的格式。
    如果格式有问题，就直接报错并指出第几行。
    """

    # 1. 最外层必须有 messages
    if "messages" not in sample:
        raise ValueError(f"第 {line_number} 行缺少 'messages' 字段。")

    messages = sample["messages"]

    # 2. messages 必须是列表
    if not isinstance(messages, list):
        raise ValueError(f"第 {line_number} 行的 'messages' 不是列表。")

    # 3. 至少应该有 user 和 assistant 两条消息
    if len(messages) < 2:
        raise ValueError(f"第 {line_number} 行的 messages 少于 2 条。")

    # 4. 我们当前要求第一条是 user，第二条是 assistant
    if messages[0].get("role") != "user":
        raise ValueError(f"第 {line_number} 行第一条消息不是 user。")

    if messages[1].get("role") != "assistant":
        raise ValueError(f"第 {line_number} 行第二条消息不是 assistant。")

    # 5. 问题和答案不能为空
    user_content = messages[0].get("content", "").strip()
    assistant_content = messages[1].get("content", "").strip()

    if not user_content:
        raise ValueError(f"第 {line_number} 行的用户问题为空。")

    if not assistant_content:
        raise ValueError(f"第 {line_number} 行的助手答案为空。")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"没有找到数据文件：{DATA_PATH}")

    valid_count = 0

    # 一行一行读取 JSONL 文件
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            # 空行直接跳过
            if not line:
                continue

            try:
                # 把当前这一行文本转成 Python 字典
                sample = json.loads(line)

                # 检查这一条样本的结构
                validate_sample(sample, line_number)

                valid_count += 1

            except json.JSONDecodeError as error:
                print(f"\n第 {line_number} 行 JSON 格式错误：")
                print(error)
                return

            except ValueError as error:
                print(f"\n第 {line_number} 行数据结构错误：")
                print(error)
                return

    print("=" * 50)
    print("数据检查通过！")
    print(f"共读取到 {valid_count} 条有效训练样本。")
    print("=" * 50)


if __name__ == "__main__":
    main()