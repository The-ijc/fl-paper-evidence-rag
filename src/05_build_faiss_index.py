import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "knowledge" / "processed"

CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
V2_1_CHUNKS_PATH = PROCESSED_DIR / "chunks_v2_evidence_clean.jsonl"

V1_INDEX_PATH = PROCESSED_DIR / "fl_papers.faiss"
V1_METADATA_PATH = PROCESSED_DIR / "fl_papers_metadata.jsonl"
V1_CONFIG_PATH = PROCESSED_DIR / "index_config.json"

V2_INDEX_VERSION = "v2_title_aware"
V2_INDEX_PATH = PROCESSED_DIR / "fl_papers_v2_title_aware.faiss"
V2_METADATA_PATH = PROCESSED_DIR / "fl_papers_v2_title_aware_metadata.jsonl"
V2_CONFIG_PATH = PROCESSED_DIR / "index_config_v2_title_aware.json"

V2_1_INDEX_VERSION = "v2_1_evidence_clean"
V2_1_INDEX_PATH = PROCESSED_DIR / "fl_papers_v2_evidence_clean.faiss"
V2_1_METADATA_PATH = PROCESSED_DIR / "fl_papers_v2_evidence_clean_metadata.jsonl"
V2_1_CONFIG_PATH = PROCESSED_DIR / "index_config_v2_evidence_clean.json"

# 支持中文问题检索英文论文段落，体积和速度都适合本地 CPU 项目
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"

# 本地 CPU 构建索引时不要设置太大，避免占满内存
BATCH_SIZE = 16


INDEX_PROFILES = {
    "v1": {
        "index_version": "v1_text_only",
        "index_path": V1_INDEX_PATH,
        "metadata_path": V1_METADATA_PATH,
        "config_path": V1_CONFIG_PATH,
        "embedding_input": "text",
        "chunks_path": CHUNKS_PATH,
    },
    V2_INDEX_VERSION: {
        "index_version": V2_INDEX_VERSION,
        "index_path": V2_INDEX_PATH,
        "metadata_path": V2_METADATA_PATH,
        "config_path": V2_CONFIG_PATH,
        "embedding_input": "source_stem + source_file + page + text",
        "chunks_path": CHUNKS_PATH,
    },
    V2_1_INDEX_VERSION: {
        "index_version": V2_1_INDEX_VERSION,
        "index_path": V2_1_INDEX_PATH,
        "metadata_path": V2_1_METADATA_PATH,
        "config_path": V2_1_CONFIG_PATH,
        "embedding_input": "source_stem + source_file + page + text",
        "chunks_path": V2_1_CHUNKS_PATH,
    },
}


def load_chunks(path: Path) -> list[dict]:
    """读取上一阶段生成的论文文本块。"""
    if not path.exists():
        raise FileNotFoundError(
            f"没有找到 {path}\n"
            "请先运行 03_build_rag_index.py 或 03_build_rag_chunks.py。"
        )

    chunks = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"chunks.jsonl 第 {line_number} 行格式错误：{error}"
                ) from error

            if not chunk.get("text", "").strip():
                continue

            chunks.append(chunk)

    if not chunks:
        raise RuntimeError("chunks.jsonl 中没有可用文本块。")

    return chunks


def build_passage_for_embedding(
    chunk: dict,
    index_version: str = V2_INDEX_VERSION,
) -> str:
    """构造送入 E5 embedding 模型的 passage 文本。"""
    text = chunk["text"].strip()

    if index_version == "v1":
        return f"passage: {text}"

    return (
        "passage: "
        f"source_stem: {chunk.get('source_stem', '')}\n"
        f"source_file: {chunk.get('source_file', '')}\n"
        f"page: {chunk.get('page', '')}\n"
        f"text: {text}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build FAISS index for FL paper RAG chunks."
    )
    parser.add_argument(
        "--index-version",
        choices=sorted(INDEX_PROFILES),
        default=V2_INDEX_VERSION,
        help="默认构建 V2 标题感知索引；V2.1 需显式传 v2_1_evidence_clean。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile = INDEX_PROFILES[args.index_version]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    chunks_path = profile["chunks_path"]
    chunks = load_chunks(chunks_path)

    print(f"已加载 {len(chunks)} 个文本块。")
    print(f"索引版本：{profile['index_version']}")
    print(f"Embedding 输入：{profile['embedding_input']}")
    print(f"正在加载 Embedding 模型：{EMBEDDING_MODEL_NAME}")

    encoder = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device="cpu",
    )

    passages = [
        build_passage_for_embedding(chunk, args.index_version)
        for chunk in chunks
    ]

    print("开始生成文本向量，请耐心等待...")

    embeddings = encoder.encode(
        passages,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # FAISS 需要 float32
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise RuntimeError(
            f"Embedding 维度异常，当前 shape 为：{embeddings.shape}"
        )

    dimension = embeddings.shape[1]

    # 对已归一化的向量使用 Inner Product，分数等价于 cosine similarity
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    index_path = profile["index_path"]
    metadata_path = profile["metadata_path"]
    config_path = profile["config_path"]

    faiss.write_index(index, str(index_path))

    # metadata 的行号必须与 FAISS 中向量编号完全一致
    with open(metadata_path, "w", encoding="utf-8") as file:
        for vector_id, chunk in enumerate(chunks):
            metadata = {
                "vector_id": vector_id,
                "chunk_id": chunk["chunk_id"],
                "source_file": chunk["source_file"],
                "source_stem": chunk["source_stem"],
                "page": chunk["page"],
                "char_count": chunk["char_count"],
                "text": chunk["text"],
            }
            file.write(json.dumps(metadata, ensure_ascii=False) + "\n")

    config = {
        "index_version": profile["index_version"],
        "build_time": datetime.now(timezone.utc).isoformat(),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_input": profile["embedding_input"],
        "embedding_dimension": int(dimension),
        "vector_count": int(index.ntotal),
        "similarity": "cosine_similarity",
        "faiss_index_type": "IndexFlatIP",
        "chunk_source": str(chunks_path.name),
        "source_chunks_file": str(chunks_path),
    }

    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("FAISS 索引构建完成。")
    print(f"索引版本：{profile['index_version']}")
    print(f"文本块数量：{len(chunks)}")
    print(f"向量维度：{dimension}")
    print(f"索引文件：{index_path}")
    print(f"元数据文件：{metadata_path}")
    print(f"配置文件：{config_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
