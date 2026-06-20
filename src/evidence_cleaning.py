import re
import unicodedata


GARBAGE_PATTERNS = [
    r"<latexit\b",
    r"</latexit>",
    r"sha1_base64",
    r"/?uni[0-9a-fA-F]{4,}",
]


def normalize_pdf_text(text: str) -> str:
    """Normalize PDF-extracted text while preserving readable math symbols."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", " ")
    text = text.replace("\ufeff", " ")
    text = text.replace("\u200b", "")
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()


def clean_evidence_preview(text: str) -> str:
    """Remove display garbage from evidence snippets shown to users."""
    text = re.sub(
        r"<latexit\b[^>]*>.*?</latexit>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(
        r"<latexit\b[^>]*>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(
        r"</latexit>",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"/?uni[0-9a-fA-F]{4,}", " ", text)
    text = re.sub(r"sha1_base64=\"[^\"]*\"", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def contains_garbage_marker(text: str) -> bool:
    text_lower = text.lower()
    return any(
        re.search(pattern, text_lower, flags=re.IGNORECASE)
        for pattern in GARBAGE_PATTERNS
    )


def is_reference_like_text(text: str) -> bool:
    compact = re.sub(r"\s+", " ", text.strip()).lower()

    if re.search(r"\b(references|bibliography)\b", compact[:360]):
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

    return author_initials >= 4 and year_count >= 2


def evidence_quality_reasons(text: str) -> list[str]:
    reasons = []

    if len(text.strip()) < 80:
        reasons.append("too_short")

    if contains_garbage_marker(text):
        reasons.append("garbage_marker")

    if is_reference_like_text(text):
        reasons.append("reference_like")

    printable_chars = [
        char
        for char in text
        if char.isprintable() or char in "\n\t"
    ]
    printable_ratio = len(printable_chars) / max(len(text), 1)

    if printable_ratio < 0.9:
        reasons.append("low_printable_ratio")

    suspicious_chars = [
        char
        for char in text
        if char == "\ufffd" or unicodedata.category(char) in {"Co", "Cs"}
    ]
    suspicious_ratio = len(suspicious_chars) / max(len(text), 1)

    if suspicious_ratio > 0.02:
        reasons.append("suspicious_unicode")

    english_words = re.findall(r"[A-Za-z]{2,}", text)
    english_chars = sum(
        1
        for char in text
        if "A" <= char <= "Z" or "a" <= char <= "z"
    )
    english_char_ratio = english_chars / max(len(text), 1)

    if len(english_words) < 10:
        reasons.append("too_few_english_words")

    if english_char_ratio < 0.25:
        reasons.append("low_english_ratio")

    return reasons


def is_quality_evidence_text(text: str) -> bool:
    return not evidence_quality_reasons(text)
