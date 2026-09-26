import importlib.util
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "knowledge" / "papers_manifest.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "data" / "knowledge" / "processed" / "v3_100papers"
CHUNKS_PATH = OUTPUT_DIR / "chunks_v3_100papers.jsonl"
INDEX_PATH = OUTPUT_DIR / "fl_papers_v3_100papers.faiss"
METADATA_PATH = OUTPUT_DIR / "fl_papers_v3_100papers_metadata.jsonl"
CONFIG_PATH = OUTPUT_DIR / "index_config_v3_100papers.json"
REPORT_PATH = OUTPUT_DIR / "knowledge_base_statistics.json"


def load_source_module(file_name: str, module_name: str):
    path = PROJECT_ROOT / "src" / file_name
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load source module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_manifest() -> list[dict]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Missing paper manifest: {MANIFEST_PATH}. Run 12_build_fl100_corpus.py first."
        )
    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def sanitize_utf8(value):
    if isinstance(value, str):
        return value.encode("utf-8", errors="replace").decode("utf-8")
    if isinstance(value, list):
        return [sanitize_utf8(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize_utf8(item) for key, item in value.items()}
    return value


def main() -> None:
    chunking = load_source_module(
        "10_build_v2_1_evidence_clean_chunks.py",
        "v2_1_chunking",
    )
    indexing = load_source_module(
        "05_build_faiss_index.py",
        "v2_1_indexing",
    )
    manifest = load_manifest()
    papers = [
        record
        for record in manifest
        if record.get("download_status") == "downloaded"
    ]
    if not papers:
        raise RuntimeError("Manifest contains no validated downloaded papers.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks = []
    document_reports = []
    seen_texts = set()
    duplicate_chunks = 0

    for number, paper in enumerate(papers, start=1):
        pdf_path = PROJECT_ROOT / paper["local_path"]
        print(f"[{number}/{len(papers)}] Chunking {paper['paper_id']}")
        pdf_chunks, report = chunking.extract_pdf_chunks(pdf_path)
        unique_chunks = []

        for chunk in pdf_chunks:
            normalized_text = re.sub(r"\s+", " ", chunk["text"]).strip()
            if normalized_text in seen_texts:
                duplicate_chunks += 1
                continue
            seen_texts.add(normalized_text)
            chunk.update(
                {
                    "paper_id": paper["paper_id"],
                    "title": paper["title"],
                    "category": paper["category"],
                    "secondary_categories": paper["secondary_categories"],
                    "year": paper["year"],
                    "venue": paper["venue"],
                }
            )
            chunk = sanitize_utf8(chunk)
            unique_chunks.append(chunk)

        all_chunks.extend(unique_chunks)
        report["paper_id"] = paper["paper_id"]
        report["category"] = paper["category"]
        report["unique_chunk_count"] = len(unique_chunks)
        document_reports.append(report)

    if not all_chunks:
        raise RuntimeError("No V2.1 evidence-clean chunks were produced.")

    with open(CHUNKS_PATH, "w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    model_name = indexing.EMBEDDING_MODEL_NAME
    print(f"Loading embedding model: {model_name}")
    encoder = SentenceTransformer(
        model_name,
        device="cpu",
        local_files_only=True,
    )
    passages = [
        indexing.build_passage_for_embedding(
            chunk,
            indexing.V2_1_INDEX_VERSION,
        )
        for chunk in all_chunks
    ]
    embeddings = encoder.encode(
        passages,
        batch_size=indexing.BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_PATH))

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        for vector_id, chunk in enumerate(all_chunks):
            metadata = {"vector_id": vector_id, **chunk}
            file.write(json.dumps(metadata, ensure_ascii=False) + "\n")

    chunks_per_paper = Counter(chunk["paper_id"] for chunk in all_chunks)
    downloaded = len(papers)
    failed = sum(
        record.get("download_status") == "failed" for record in manifest
    )
    duplicates = sum(
        record.get("download_status") == "duplicate" for record in manifest
    )
    report = {
        "build_time": datetime.now(timezone.utc).isoformat(),
        "index_version": "v3_100papers",
        "paper_count": downloaded,
        "retained_seed_count": sum(
            str(record.get("notes", "")).startswith("Retained")
            for record in papers
        ),
        "new_paper_count": downloaded
        - sum(
            str(record.get("notes", "")).startswith("Retained")
            for record in papers
        ),
        "failed_download_count": failed,
        "duplicate_pdf_count": duplicates,
        "parse_failure_count": sum("error" in item for item in document_reports),
        "category_distribution": dict(
            sorted(Counter(record["category"] for record in papers).items())
        ),
        "year_distribution": dict(
            sorted(Counter(str(record["year"]) for record in papers).items())
        ),
        "venue_distribution": dict(
            Counter(record["venue"] for record in papers).most_common()
        ),
        "total_pages": sum(record["page_count"] for record in papers),
        "total_chunks": len(all_chunks),
        "average_chunks_per_paper": round(len(all_chunks) / downloaded, 2),
        "minimum_chunks_per_paper": min(chunks_per_paper.values()),
        "maximum_chunks_per_paper": max(chunks_per_paper.values()),
        "duplicate_chunks_removed": duplicate_chunks,
        "embedding_model": model_name,
        "embedding_dimension": int(embeddings.shape[1]),
        "faiss_index_type": "IndexFlatIP",
        "similarity": "cosine_similarity",
        "chunking_baseline": {
            "version": "v2_1_evidence_clean",
            "chunk_size": chunking.CHUNK_SIZE,
            "chunk_overlap": chunking.CHUNK_OVERLAP,
            "minimum_line_length": chunking.MIN_LINE_LENGTH,
            "minimum_chunk_length": chunking.MIN_CHUNK_LENGTH,
        },
        "paths": {
            "manifest": str(MANIFEST_PATH),
            "chunks": str(CHUNKS_PATH),
            "index": str(INDEX_PATH),
            "metadata": str(METADATA_PATH),
        },
        "documents": document_reports,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    CONFIG_PATH.write_text(
        json.dumps(
            {
                "index_version": "v3_100papers",
                "build_time": report["build_time"],
                "embedding_model": model_name,
                "embedding_input": (
                    "source_stem + source_file + page + text"
                ),
                "embedding_dimension": int(embeddings.shape[1]),
                "vector_count": int(index.ntotal),
                "similarity": "cosine_similarity",
                "faiss_index_type": "IndexFlatIP",
                "chunk_source": str(CHUNKS_PATH),
                "manifest": str(MANIFEST_PATH),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in report.items() if key != "documents"}, indent=2))


if __name__ == "__main__":
    main()
