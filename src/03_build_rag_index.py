import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "knowledge" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "knowledge" / "processed"

CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
REPORT_PATH = PROCESSED_DIR / "chunk_build_report.json"

# 每个 chunk 约 900 个字符；末尾保留 150 个字符作为重叠上下文
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150

# 太短往往是页码、页眉、图号等无意义内容
MIN_TEXT_LENGTH = 80


def clean_text(text: str) -> str:
    """清理 PDF 提取后的多余空格、换行与重复空白。"""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", " ")
    text = text.replace("\ufeff", " ")
    text = text.replace("\u200b", "")
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()


def is_reference_like_chunk(text: str) -> bool:
    """识别明显参考文献页或参考文献列表碎片。"""
    compact = re.sub(r"\s+", " ", text.strip()).lower()

    if re.search(r"\b(references|bibliography)\b", compact[:320]):
        return True

    year_count = len(re.findall(r"\b(?:19|20)\d{2}\b", text))
    bracket_citations = len(re.findall(r"\[\d+\]", text))
    line_start_citations = len(re.findall(r"(?:^|\n)\s*\[\d+\]", text))
    doi_or_arxiv_count = len(
        re.findall(
            r"\b(?:doi|arxiv|url|proceedings|conference|journal|"
            r"transactions|press|pages|jmlr|neurips|icml|aaai|aistats)\b",
            compact,
        )
    )
    author_initials = len(
        re.findall(r"\b[A-Z][A-Za-z-]+,\s+[A-Z]\.", text)
    )

    if re.match(r"\s*\[\d+\]", text) and year_count >= 1:
        return True

    if line_start_citations >= 2 and year_count >= 2:
        return True

    if bracket_citations >= 3 and year_count >= 3:
        return True

    if year_count >= 3 and doi_or_arxiv_count >= 3:
        return True

    if author_initials >= 4 and year_count >= 2:
        return True

    return (
        year_count >= 6
        and bracket_citations + doi_or_arxiv_count >= 4
    )


def is_usable_chunk(text: str) -> bool:
    """
    过滤 PDF 提取产生的乱码、字体编码和参考文献碎片。
    当前知识库以英文论文为主。
    """
    if len(text) < MIN_TEXT_LENGTH:
        return False

    # 典型 PDF 字体编码乱码，例如 /uni000001c7 或 uni000001c7。
    glyph_codes = re.findall(r"/?uni[0-9a-fA-F]{4,}", text)
    if len(glyph_codes) >= 3:
        return False

    # 参考文献页通常不适合作为知识问答证据
    if is_reference_like_chunk(text):
        return False

    # 用 Unicode 可打印字符比例判断乱码，避免误删正常公式、希腊字母和连字。
    printable_chars = [
        char
        for char in text
        if char.isprintable() or char in "\n\t"
    ]
    printable_ratio = len(printable_chars) / max(len(text), 1)

    if printable_ratio < 0.9:
        return False

    suspicious_chars = [
        char
        for char in text
        if char == "\ufffd"
        or unicodedata.category(char) in {"Co", "Cs"}
    ]
    suspicious_ratio = len(suspicious_chars) / max(len(text), 1)

    if suspicious_ratio > 0.02:
        return False

    # 至少应包含一定数量的英文单词
    english_words = re.findall(r"[A-Za-z]{2,}", text)

    return len(english_words) >= 10

def split_into_chunks(text: str) -> list[str]:
    """
    优先按段落切分；
    如果段落仍然太长，再按字符窗口切分。
    """
    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n")
        if len(paragraph.strip()) >= 5
    ]

    chunks = []
    current_parts = []
    current_length = 0

    for paragraph in paragraphs:
        paragraph_length = len(paragraph)

        # 当前 chunk 加上新段落后仍不超长，继续累积
        if current_length + paragraph_length + 1 <= CHUNK_SIZE:
            current_parts.append(paragraph)
            current_length += paragraph_length + 1
            continue

        # 先保存已有 chunk
        if current_parts:
            chunks.append("\n".join(current_parts).strip())

        # 当前段落本身太长，进一步按窗口拆分
        if paragraph_length > CHUNK_SIZE:
            start = 0

            while start < paragraph_length:
                end = min(start + CHUNK_SIZE, paragraph_length)
                piece = paragraph[start:end].strip()

                if len(piece) >= MIN_TEXT_LENGTH:
                    chunks.append(piece)

                if end == paragraph_length:
                    break

                start = end - CHUNK_OVERLAP

            current_parts = []
            current_length = 0

        else:
            current_parts = [paragraph]
            current_length = paragraph_length + 1

    # 保存最后尚未写入的内容
    if current_parts:
        chunks.append("\n".join(current_parts).strip())

    return chunks


def extract_pdf_chunks(pdf_path: Path) -> tuple[list[dict], dict]:
    """读取单篇 PDF，返回其文本块与处理统计。"""
    reader = PdfReader(str(pdf_path))

    document_chunks = []
    pages_with_text = 0
    pages_without_text = 0

    for page_index, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as error:
            print(f"⚠ {pdf_path.name} 第 {page_index} 页读取失败：{error}")
            pages_without_text += 1
            continue

        page_text = clean_text(raw_text)

        if len(page_text) < MIN_TEXT_LENGTH:
            pages_without_text += 1
            continue

        pages_with_text += 1
        page_chunks = split_into_chunks(page_text)

        for chunk_index, chunk_text in enumerate(page_chunks, start=1):
            if not is_usable_chunk(chunk_text):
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
        raise FileNotFoundError(
            f"{RAW_DIR} 中没有找到 PDF 文件。"
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_chunks = []
    reports = []
    seen_texts = set()

    print(f"发现 {len(pdf_files)} 篇 PDF，开始切块...\n")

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
            continue

        unique_chunks = []

        for chunk in pdf_chunks:
            normalized_text = re.sub(r"\s+", " ", chunk["text"]).strip()

            # 跳过完全重复的文本块
            if normalized_text in seen_texts:
                continue

            seen_texts.add(normalized_text)
            unique_chunks.append(chunk)

        all_chunks.extend(unique_chunks)
        report["unique_chunk_count"] = len(unique_chunks)
        reports.append(report)

        print(
            f"  页数：{report['total_pages']} | "
            f"有效页：{report['pages_with_text']} | "
            f"文本块：{report['unique_chunk_count']}\n"
        )

    if not all_chunks:
        raise RuntimeError(
            "没有成功提取任何文本块。请检查 PDF 是否为扫描版或文件是否损坏。"
        )

    with open(CHUNKS_PATH, "w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    total_characters = sum(chunk["char_count"] for chunk in all_chunks)
    source_counter = Counter(chunk["source_file"] for chunk in all_chunks)

    final_report = {
        "pdf_count_found": len(pdf_files),
        "chunk_count_total": len(all_chunks),
        "total_characters": total_characters,
        "average_chunk_characters": round(
            total_characters / len(all_chunks), 2
        ),
        "chunks_per_source": dict(source_counter),
        "documents": reports,
    }

    REPORT_PATH.write_text(
        json.dumps(final_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=" * 70)
    print("RAG 文本切块完成。")
    print(f"总文本块数：{len(all_chunks)}")
    print(f"输出文件：{CHUNKS_PATH}")
    print(f"处理报告：{REPORT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
