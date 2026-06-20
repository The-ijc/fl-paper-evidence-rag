# FL-LLM

**中文简介**：FL-LLM 是一个“面向联邦学习论文的 RAG 检索与证据溯源助手”。项目定位是 **Evidence-first RAG Research Assistant for Federated Learning Papers**：先展示论文证据、页码、相似度和检索原因，再提供可选的本地小模型摘要。

## Project Overview

FL-LLM is an evidence-first RAG research assistant for federated learning papers. It is designed to help inspect paper-grounded evidence for questions about methods such as FedAvg, FedProx, SCAFFOLD, FedNova, FedBN, Ditto, FedProto, FedDF, FedAsync, and federated LoRA.

Given a user question, the system retrieves and displays evidence cards with:

- paper filename
- page number
- cosine similarity score
- `selection_reason`
- cleaned original text snippet

The local Qwen-generated text is explicitly marked as **Experimental local summary**. It is not the primary source of truth. The main output is the retrieved paper evidence, so users can verify claims against the original papers.

This project should not be described as a reliable general-purpose LLM QA system. It is a small, local, evidence-first RAG prototype for federated learning paper retrieval and evidence tracing.

## Key Features

- PDF text cleaning and chunking
- Evidence-clean filtering for malformed PDF text, reference lists, and embedded LaTeX/Base64 noise
- `intfloat/multilingual-e5-small` embeddings with FAISS
- Title-aware retrieval using source metadata in embedding input
- Direct algorithm-paper prioritization
- Multi-algorithm evidence coverage for comparison/conflict questions
- Structured `evidence_status` based refusal
- Gradio interface with evidence-first output ordering
- Reproducible retrieval evaluation with preserved V1/V2/V2.1 results

## Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Route & Algorithm Detection]
    B --> C[E5 Embedding / FAISS Retrieval]
    C --> D[Evidence Cleaning & Hybrid Reranking]
    D --> E[Evidence Cards]
    E --> F[Optional Experimental Local Summary]
```

## Knowledge Base

The current local knowledge base build uses **13 federated learning paper PDFs** placed under `data/knowledge/raw/`.

Raw PDFs are not intended to be redistributed through this repository. Users should legally obtain the papers themselves and place them in:

```text
data/knowledge/raw/
```

Processed chunks and FAISS indexes are local, rebuildable artifacts and are ignored by Git. See [data/knowledge/README.md](data/knowledge/README.md) for details.

## Retrieval Evaluation

The current checked-in evaluation reports preserve the following retrieval results:

| Retrieval setting | Top-3 hit rate |
| --- | ---: |
| V1 pure vector | 6/10 = 60.0% |
| V2 title-aware pure vector | 7/10 = 70.0% |
| V2.1 evidence-clean hybrid | 10/10 = 100.0% |

Important interpretation notes:

- V2.1 is **hybrid retrieval**. It includes title-aware embedding input, direct algorithm-paper prioritization, evidence cleaning, and rule-based reranking.
- V2.1 should not be treated as directly comparable to pure vector retrieval.
- The evaluation set contains only 10 targeted federated learning retrieval questions.
- The hit metric checks whether the expected paper source appears in Top-3. It is not an answer factuality score and does not imply general QA accuracy.
- V2.1 additional checks reported: garbage marker count is `0`, multi-algorithm FedProx + FedBN evidence coverage succeeds, and the production security aggregation detail question returns `evidence_status=insufficient`.

See [docs/evaluation.md](docs/evaluation.md) and the result files in `results/`.

## Project Structure

```text
FL-LLM/
├── src/
│   ├── rag_agent.py
│   ├── app.py
│   ├── evidence_cleaning.py
│   ├── 05_build_faiss_index.py
│   ├── 10_build_v2_1_evidence_clean_chunks.py
│   └── 11_evaluate_v2_1_evidence_clean.py
├── data/
│   └── knowledge/
│       ├── raw/          # user-provided PDFs, ignored by Git
│       ├── processed/    # local chunks and FAISS indexes, ignored by Git where large/rebuildable
│       └── README.md
├── results/
│   ├── retrieval_eval_top3.json
│   ├── retrieval_eval_v2_comparison.json
│   ├── retrieval_eval_v2_comparison.md
│   ├── retrieval_eval_v2_1_evidence_clean.json
│   └── retrieval_eval_v2_1_evidence_clean.md
├── docs/
│   └── evaluation.md
├── assets/
│   └── README.md
├── README.md
├── requirements.txt
└── .gitignore
```

## Quick Start

These commands use the Windows virtual environment path used by this project.

1. Create/activate a local virtual environment and install dependencies.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

2. Place legally obtained federated learning paper PDFs in:

```text
data/knowledge/raw/
```

3. Build V2.1 evidence-clean chunks.

```powershell
.\.venv\Scripts\python.exe src\10_build_v2_1_evidence_clean_chunks.py
```

4. Build the V2.1 evidence-clean FAISS index.

```powershell
.\.venv\Scripts\python.exe src\05_build_faiss_index.py --index-version v2_1_evidence_clean
```

5. Launch the Gradio app.

```powershell
.\.venv\Scripts\python.exe src\app.py
```

6. Optional: run the V2.1 retrieval evaluation.

```powershell
.\.venv\Scripts\python.exe src\11_evaluate_v2_1_evidence_clean.py
```

The generated PDFs-derived chunks and FAISS indexes are local rebuildable artifacts. They should not be committed to GitHub.

## Evidence-first Output

`evidence_status`:

- `sufficient`: retrieved evidence is considered adequate for a local summary.
- `insufficient`: the system did not retrieve enough direct paper evidence for the requested detail. In this case, the agent returns a refusal message and does not produce a long generated answer.

`selection_reason`:

- `direct_algorithm_source`: selected because the question explicitly mentions an algorithm and the chunk comes from that algorithm's paper with acceptable semantic similarity and evidence quality.
- `semantic`: selected by semantic similarity.
- `diversity_fill`: selected to improve source diversity after direct/semantic candidates.

The Gradio page displays evidence status and Top-3 evidence cards before the **Experimental local summary**. The summary is generated by a local small model and should be treated as secondary to the paper evidence.

## Limitations

- The current knowledge base is limited to a small set of federated learning papers.
- PDF text extraction quality depends on the original paper text layer.
- The V2.1 `10/10 = 100.0%` result is a hybrid-retrieval hit rate on a small targeted retrieval benchmark, not a general QA accuracy score.
- The local 0.5B generation model may omit mechanisms or produce unreliable summaries.
- Users should rely on the original paper evidence and page references.
- This project should not be used for high-risk or production-grade decision making.

## Roadmap

- Optional stronger API/local generation backend
- More papers and broader benchmark questions
- Answer-level factual evaluation
- User-uploaded paper support

## Screenshots

No screenshots are included yet. Future screenshots should be placed under:

```text
assets/screenshots/
```

Suggested files:

- `assets/screenshots/evidence_first_demo.png`
- `assets/screenshots/multi_algorithm_demo.png`
- `assets/screenshots/insufficient_evidence_demo.png`
