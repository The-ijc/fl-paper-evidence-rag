# Knowledge Base Files

This directory stores the local paper corpus and rebuildable RAG artifacts.

## `raw/`

Put legally obtained federated learning paper PDFs here:

```text
data/knowledge/raw/
```

Raw PDFs are user-provided and should not be redistributed through this repository. The `.gitignore` file excludes PDF files under this directory.

The current local build used 13 PDFs in `data/knowledge/raw/`.

## `processed/`

This directory stores local chunks, metadata, FAISS indexes, and build reports. Large/rebuildable files are excluded from Git.

Main artifact groups currently used by the project:

### V1

```text
chunks.jsonl
fl_papers.faiss
fl_papers_metadata.jsonl
index_config.json
```

### V2 title-aware

```text
fl_papers_v2_title_aware.faiss
fl_papers_v2_title_aware_metadata.jsonl
index_config_v2_title_aware.json
```

### V2.1 evidence-clean

```text
chunks_v2_evidence_clean.jsonl
chunk_build_report_v2_evidence_clean.json
fl_papers_v2_evidence_clean.faiss
fl_papers_v2_evidence_clean_metadata.jsonl
index_config_v2_evidence_clean.json
```

## Recommended Build Order

From the project root on Windows:

```powershell
.\.venv\Scripts\python.exe src\10_build_v2_1_evidence_clean_chunks.py
.\.venv\Scripts\python.exe src\05_build_faiss_index.py --index-version v2_1_evidence_clean
```

Then launch the app:

```powershell
.\.venv\Scripts\python.exe src\app.py
```

Do not commit paper PDFs or large FAISS indexes. Rebuild them locally from legally obtained PDFs.
