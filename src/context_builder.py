from evidence_cleaning import clean_evidence_preview


class ContextBuilder:
    """Format retrieved evidence for the generation model."""

    def build(self, results: list[dict]) -> str:
        context_parts = []

        for rank, item in enumerate(results, start=1):
            source = item["source_file"]
            paper = item.get("title") or source
            page = item["page"]
            text = clean_evidence_preview(item["text"])[:850]

            context_parts.append(
                f"[E{rank}]\n"
                f"Paper: {paper}\n"
                f"Source file: {source}\n"
                f"Page: {page}\n"
                f"Evidence:\n{text}"
            )

        return "\n\n".join(context_parts)
