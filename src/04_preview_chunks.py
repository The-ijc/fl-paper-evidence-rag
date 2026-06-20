import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = (
    PROJECT_ROOT
    / "data"
    / "knowledge"
    / "processed"
    / "chunks.jsonl"
)

with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
    chunks = [json.loads(line) for line in file if line.strip()]

print(f"总 chunks：{len(chunks)}\n")

for chunk in chunks[:3]:
    print("=" * 80)
    print("来源：", chunk["source_file"])
    print("页码：", chunk["page"])
    print("Chunk ID：", chunk["chunk_id"])
    print("文本：")
    print(chunk["text"][:1000])