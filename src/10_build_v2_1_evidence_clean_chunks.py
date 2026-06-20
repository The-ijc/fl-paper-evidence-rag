import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pypdf import PdfReader

from evidence_cleaning import (
    evidence_quality_reasons,
    normalize_pdf_text,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "knowledge" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "knowledge" / "processed"

CHUNKS_PATH = PROCESSED_DIR / "chunks_v2_evidence_clean.jsonl"
REPORT_PATH = PROCESSED_DIR / "chunk_build_report_v2_evidence_clean.json"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MIN_LINE_LENGTH = 5
MIN_CHUNK_LENGTH = 80


def split_into_chunks(text: str) -> list[str]:
    """Preserve short PDF-extracted lines, then merge them into evidence chunks."""
    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n")
        if len(paragraph.strip()) >= MIN_LINE_LENGTH
    ]

    chunks = []
    current_parts = []
    current_length = 0

    for paragraph in paragraphs:
        paragraph_length = len(paragraph)

        if current_length + paragraph_length + 1 <= CHUNK_SIZE:
            current_parts.append(paragraph)
            current_length += paragraph_length + 1
            continue

        if current_parts:
            chunks.append("\n".join(current_parts).strip())

        if paragraph_length > CHUNK_SIZE:
            start = 0

            while start < paragraph_length:
                end = min(start + CHUNK_SIZE, paragraph_length)
                piece = paragraph[start:end].strip()

                if len(piece) >= MIN_CHUNK_LENGTH:
                    chunks.append(piece)

                if end == paragraph_length:
                    break

                start = end - CHUNK_OVERLAP

            current_parts = []
            current_length = 0
        else:
            current_parts = [paragraph]
            current_length = paragraph_length + 1

    if current_parts:
        chunks.append("\n".join(current_parts).strip())

    return chunks


def extract_pdf_chunks(pdf_path: Path) -> tuple[list[dict], dict]:
    reader = PdfReader(str(pdf_path))

    document_chunks = []
    pages_with_text = 0
    pages_without_text = 0
    drop_reasons = Counter()

    for page_index, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as error:
            print(f"⚠ {pdf_path.name} 第 {page_index} 页读取失败：{error}")
            pages_without_text += 1
            drop_reasons["page_extract_error"] += 1
            continue

        page_text = normalize_pdf_text(raw_text)

        if len(page_text) < MIN_CHUNK_LENGTH:
            pages_without_text += 1
            drop_reasons["page_too_short"] += 1
            continue

        pages_with_text += 1
        page_chunks = split_into_chunks(page_text)

        for chunk_index, chunk_text in enumerate(page_chunks, start=1):
            reasons = evidence_quality_reasons(chunk_text)

            if reasons:
                for reason in reasons:
                    drop_reasons[reason] += 1
                continue

            chunk_id = (
                f"{pdf_path.stem}"
                f"_p{page_index:03d}"
                f"_c{chunk_index:02d}"
            )

            document_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "source_file": pdf_path.name,
                    "source_stem": pdf_path.stem,
                    "page": page_index,
                    "text": chunk_text,
                    "char_count": len(chunk_text),
                }
            )

    report = {
        "source_file": pdf_path.name,
        "total_pages": len(reader.pages),
        "pages_with_text": pages_with_text,
        "pages_without_text": pages_without_text,
        "chunk_count": len(document_chunks),
        "drop_reasons": dict(drop_reasons),
    }

    return document_chunks, report


def main() -> None:
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"没有找到论文目录：{RAW_DIR}\n"
            "请确认 PDF 已放入 data/knowledge/raw/"
        )

    pdf_files = sorted(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"{RAW_DIR} 中没有找到 PDF 文件。")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_chunks = []
    reports = []
    seen_texts = set()
    global_drop_reasons = Counter()

    print(f"发现 {len(pdf_files)} 篇 PDF，开始构建 V2.1 evidence-clean chunks...\n")

    for pdf_path in pdf_files:
        print(f"处理：{pdf_path.name}")

        try:
            pdf_chunks, report = extract_pdf_chunks(pdf_path)
        except Exception as error:
            print(f"❌ 跳过 {pdf_path.name}：{error}\n")
            reports.append(
                {
                    "source_file": pdf_path.name,
                    "error": str(error),
                }
            )
            global_drop_reasons["document_error"] += 1
            continue

        unique_chunks = []

        for chunk in pdf_chunks:
            normalized_text = re.sub(r"\s+", " ", chunk["text"]).strip()

            if normalized_text in seen_texts:
                global_drop_reasons["duplicate_text"] += 1
                continue

            seen_texts.add(normalized_text)
            unique_chunks.append(chunk)

        all_chunks.extend(unique_chunks)
        report["unique_chunk_count"] = len(unique_chunks)
        reports.append(report)
        global_drop_reasons.update(report.get("drop_reasons", {}))

        print(
            f"  页数：{report['total_pages']} | "
            f"有效页：{report['pages_with_text']} | "
            f"文本块：{report['unique_chunk_count']} | "
            f"过滤：{sum(report.get('drop_reasons', {}).values())}\n"
        )

    if not all_chunks:
        raise RuntimeError("没有成功提取任何 V2.1 evidence-clean 文本块。")

    with open(CHUNKS_PATH, "w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    total_characters = sum(chunk["char_count"] for chunk in all_chunks)
    source_counter = Counter(chunk["source_file"] for chunk in all_chunks)

    final_report = {
        "build_time": datetime.now(timezone.utc).isoformat(),
        "chunk_version": "v2_1_evidence_clean",
        "pdf_count_found": len(pdf_files),
        "chunk_count_total": len(all_chunks),
        "total_characters": total_characters,
        "average_chunk_characters": round(
            total_characters / len(all_chunks),
            2,
        ),
        "chunks_per_source": dict(source_counter),
        "drop_reasons_total": dict(global_drop_reasons),
        "documents": reports,
        "output_chunks_file": str(CHUNKS_PATH),
    }

    REPORT_PATH.write_text(
        json.dumps(final_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=" * 70)
    print("V2.1 evidence-clean 文本切块完成。")
    print(f"总文本块数：{len(all_chunks)}")
    print(f"输出文件：{CHUNKS_PATH}")
    print(f"处理报告：{REPORT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
