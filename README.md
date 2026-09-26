# FL-LLM

**中文简介**：FL-LLM 是一个“面向联邦学习论文的 RAG 检索与证据溯源助手”。项目定位是 **Evidence-First Research Assistant for Federated Learning Papers**：先展示论文证据、页码、相似度和检索原因，再通过本地 Qwen2.5 7B 生成有证据支撑的研究摘要。

## Project Overview

FL-LLM is an evidence-first RAG research assistant for federated learning papers. It is designed to help inspect paper-grounded evidence for questions about methods such as FedAvg, FedProx, SCAFFOLD, FedNova, FedBN, Ditto, FedProto, FedDF, FedAsync, and federated LoRA.

Given a user question, the system retrieves and displays evidence cards with:

- paper filename
- page number
- cosine similarity score
- `selection_reason`
- cleaned original text snippet

The local Qwen-generated text is explicitly marked as **Experimental Research Summary**. It is not the primary source of truth. The main output is the retrieved paper evidence, so users can verify claims against the original papers.

This project should not be described as a reliable general-purpose LLM QA system. It is a local, evidence-first RAG research system for federated learning paper retrieval and evidence tracing.

## Motivation

Conventional RAG and LLM interfaces can make a generated answer feel authoritative before the supporting material has been inspected. FL-LLM instead follows a simple research workflow: retrieve evidence first, expose it for inspection, and only then generate an evidence-grounded summary when the retrieved evidence is sufficient.

## Key Features

- PDF text cleaning and chunking
- Evidence-clean filtering for malformed PDF text, reference lists, and embedded LaTeX/Base64 noise
- 100-paper knowledge base spanning 20 federated learning research categories
- Dense retrieval with `intfloat/multilingual-e5-small` embeddings and FAISS
- BM25 sparse retrieval and Reciprocal Rank Fusion (RRF)
- Metadata-, title-, and alias-aware hybrid reranking
- Generic-background down-weighting and direct algorithm-paper prioritization
- Multi-method evidence coverage for comparison/conflict questions
- Structured `evidence_status` based refusal
- Gradio interface with evidence-first output ordering
- Reproducible 60-case retrieval evaluation with preserved earlier retrieval results
- Experimental Qwen2.5 + PEFT/LoRA runtime and Evidence-First SFT tooling

The current hybrid retriever combines Dense E5, BM25, RRF, metadata-aware reranking, and comparison coverage. The implementation is available in `src/retriever_v3_1.py`.

## Architecture

```mermaid
flowchart TD
    A[Question] --> B[Dense Retrieval + BM25]
    B --> C[Reciprocal Rank Fusion]
    C --> D[Evidence Ranking]
    D --> E[Evidence Sufficiency Gate]
    E --> F[Retrieved Evidence]
    F --> G[Qwen2.5 7B Local Generator]
    G --> H[Citation Validation]
    H --> I[Evidence-grounded Answer]
```

## Current Stack

- Python and Gradio
- Ollama with `qwen2.5:7b-instruct-q4_K_M`
- `intfloat/multilingual-e5-small` dense embeddings and FAISS
- BM25 and Reciprocal Rank Fusion (RRF)
- Metadata-aware evidence ranking and evidence sufficiency gating
- Evidence-linked citation validation

## Key Behaviors

- Retrieved evidence is visible before generation finishes.
- Retrieval and generation run as separate stages.
- The generator is invoked only when the evidence sufficiency gate passes.
- Sufficient cases use local Qwen2.5 7B generation through Ollama.
- Generated claims use evidence-linked citations that are validated before display.
- Insufficient-evidence cases return a refusal without unsupported generation.

## Knowledge Base

The current local knowledge base contains **100 validated federated learning paper PDFs** across **20 research categories**, with 5 papers per category. It contains **1,873 PDF pages** and **7,000 evidence-clean chunks**. The completed build reports 0 failed papers, 0 duplicate PDFs, and 0 PDF parse failures.

The covered directions are: asynchronous FL, communication efficiency, cross-silo/device systems, decentralized FL, domain adaptation/generalization, fairness, federated distillation, federated foundation models, federated graph learning, federated multimodal learning, federated optimization, federated unlearning, foundations, model heterogeneity, personalized FL, privacy preservation, security/robustness, statistical heterogeneity, systems/benchmarks/evaluation, and vertical FL.

The corpus manifest is stored at [`data/knowledge/papers_manifest.jsonl`](data/knowledge/papers_manifest.jsonl), and the current chunks, metadata, statistics, and FAISS index are under `data/knowledge/processed/v3_100papers/`. The original 13-paper corpus remains preserved as the seed corpus and legacy retrieval build.

Raw PDFs are not intended to be redistributed through this repository. Users should legally obtain the papers themselves and place them in:

```text
data/knowledge/raw/
```

Processed chunks and FAISS indexes are local, rebuildable artifacts and may be ignored by Git where large. See [data/knowledge/README.md](data/knowledge/README.md) for the legacy retrieval artifact layout.

## Retrieval Evaluation

The checked-in evaluation reports preserve the early 13-paper retrieval iterations:

| Retrieval setting | Top-3 hit rate |
| --- | ---: |
| Pure vector retrieval | 6/10 = 60.0% |
| Title-informed vector retrieval | 7/10 = 70.0% |
| Evidence-clean hybrid retrieval | 10/10 = 100.0% |

Important interpretation notes:

- Evidence-clean hybrid retrieval includes title-aware embedding input, direct algorithm-paper prioritization, evidence cleaning, and rule-based reranking.
- Evidence-clean hybrid retrieval should not be treated as directly comparable to pure vector retrieval.
- The evaluation set contains only 10 targeted federated learning retrieval questions.
- The hit metric checks whether the expected paper source appears in Top-3. It is not an answer factuality score and does not imply general QA accuracy.
- Additional evidence-clean hybrid checks reported: garbage marker count is `0`, multi-algorithm FedProx + FedBN evidence coverage succeeds, and the production security aggregation detail question returns `evidence_status=insufficient`.

The current 100-paper benchmark contains 60 fixed cases: 3 questions for each of the 20 categories, evenly divided into direct paper identification, method/mechanism, and comparison questions. It reports the following retrieval recall:

| 100-paper retrieval setting | Top-1 Recall | Top-3 Recall | Top-5 Recall |
| --- | ---: | ---: | ---: |
| Dense retrieval baseline | 48/60 = 80.00% | 52/60 = 86.67% | 53/60 = 88.33% |
| Current hybrid retrieval | **54/60 = 90.00%** | **57/60 = 95.00%** | **59/60 = 98.33%** |

The current hybrid retriever also reaches 20/20 Top-5 recall for direct identification, 19/20 for method/mechanism, and 20/20 for comparison questions. Under the stricter comparison criterion requiring both expected papers, Top-5 recall is also 20/20. The legacy 10-case regression suite is restored to 10/10 Top-3 without filename-specific routing.

The **98.33% figure is Top-5 retrieval recall on this fixed 60-case benchmark**. It is not answer accuracy, factuality, groundedness, or general QA accuracy. A hit means that at least one expected paper appears within the first five retrieved paper sources, except for the separately reported strict comparison metric.

See [docs/evaluation.md](docs/evaluation.md), [the 100-paper knowledge-base report](results/fl100_v3_final_report.md), [the current hybrid retriever report](results/retriever_v3_1_final_report.md), and the result files in `results/`.

## Project Structure

```text
FL-LLM/
├── src/
│   ├── rag_agent.py
│   ├── app.py
│   ├── retriever.py                 # legacy retrieval implementations
│   ├── retriever_v3_1.py            # current 100-paper hybrid retriever
│   ├── context_builder.py
│   ├── generator_backend.py         # Qwen2.5 / optional LoRA boundary
│   ├── sft_pipeline.py
│   ├── evidence_cleaning.py
│   ├── 05_build_faiss_index.py
│   ├── 10_build_v2_1_evidence_clean_chunks.py
│   ├── 11_evaluate_v2_1_evidence_clean.py
│   ├── 13_build_fl100_v3_index.py
│   ├── 17_evaluate_retriever_v3_1.py
│   └── 19_train_lora_sft.py
├── data/
│   ├── evaluation/
│   │   └── retrieval_eval_100papers.jsonl
│   ├── knowledge/
│   │   ├── raw/                       # user-provided PDFs, ignored by Git
│   │   ├── papers_manifest.jsonl
│   │   ├── processed/v3_100papers/    # 7,000 chunks + 100-paper FAISS index
│   │   └── README.md
│   └── sft/                           # Evidence-First / runtime-matched datasets
├── results/
│   ├── retrieval_eval_top3.json
│   ├── retrieval_eval_v2_comparison.json
│   ├── retrieval_eval_v2_1_evidence_clean.json
│   ├── retrieval_eval_v3_100papers.json
│   ├── retrieval_eval_v3_1_100papers.json
│   └── retriever_v3_1_final_report.md
├── adapters/                          # local experimental LoRA adapters
├── checkpoints/                       # resumable training state
├── docs/
│   └── evaluation.md
├── assets/
│   └── README.md
├── README.md
├── requirements.txt
└── .gitignore
```

## Quick Start

These commands use a local Windows virtual environment. Python 3.10 or later is recommended.

1. Create a local virtual environment and install dependencies.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

2. Install and start [Ollama](https://ollama.com/), then pull the configured local generator model.

```powershell
ollama pull qwen2.5:7b-instruct-q4_K_M
```

3. Place legally obtained federated learning paper PDFs in:

```text
data/knowledge/raw/
```

The current 100-paper corpus is tracked by `data/knowledge/papers_manifest.jsonl`; each manifest entry must point to its corresponding local PDF before rebuilding the 100-paper index.

4. Build evidence-clean chunks (legacy 13-paper rebuild pipeline).

```powershell
.\.venv\Scripts\python.exe src\10_build_v2_1_evidence_clean_chunks.py
```

5. Build the evidence-clean FAISS index (legacy).

```powershell
.\.venv\Scripts\python.exe src\05_build_faiss_index.py --index-version v2_1_evidence_clean
```

For the current 100-paper index, use the validated manifest and run:

```powershell
.\.venv\Scripts\python.exe src\13_build_fl100_v3_index.py
```

The current hybrid retriever uses that frozen 100-paper index with BM25, RRF, metadata, alias, specificity, comparison-coverage, and diversity logic at query time. Run the fixed 60-case retrieval evaluation with:

```powershell
.\.venv\Scripts\python.exe src\17_evaluate_retriever_v3_1.py
```

Programmatic current hybrid retrieval is selected explicitly:

```python
import sys

sys.path.insert(0, "src")
from rag_agent import FLResearchAgent

agent = FLResearchAgent(
    retriever_version="v3_1",
    generator_backend="ollama",
    generator_model_name="qwen2.5:7b-instruct-q4_K_M",
)
result = agent.ask("How does FedProx address client drift?")
```

6. Launch the Gradio app.

```powershell
.\.venv\Scripts\python.exe src\app.py
```

The current `app.py` entrypoint uses the current hybrid retriever and the Ollama `qwen2.5:7b-instruct-q4_K_M` backend by default. Ollama must be running locally before a sufficient-evidence query reaches generation. Insufficient-evidence queries return without invoking the generator.

7. Optional: run the legacy evidence-clean retrieval evaluation.

```powershell
.\.venv\Scripts\python.exe src\11_evaluate_v2_1_evidence_clean.py
```

The generated PDFs-derived chunks and FAISS indexes are local rebuildable artifacts. They should not be committed to GitHub.

## Experimental LoRA / SFT Engineering

The repository includes an experimental training path for evidence-grounded behavior on top of `Qwen/Qwen2.5-0.5B-Instruct`:

- PEFT/LoRA runtime loading through the same generator backend used by RAG
- Evidence-First and runtime-matched SFT dataset builders
- standardized question, retrieved evidence, `evidence_status`, and answer records
- exact runtime prompt/context serialization
- assistant-only loss masking
- resumable checkpoints containing adapter, optimizer, scheduler, RNG, and data-position state
- held-out behavior and pair-consistency evaluation tooling

The project has completed experimental LoRA/SFT training runs on `Qwen/Qwen2.5-0.5B-Instruct` and provides a full training, adapter-loading, held-out evaluation, and checkpoint/resume pipeline. PEFT adapters have been generated, saved, and successfully reloaded. These experiments focus on adapting the generator to federated-learning terminology, academic paper language, and evidence-grounded research QA.

A final Full SFT model satisfying the project's end-to-end behavior criteria has not yet been validated, so no production-level SFT accuracy is claimed. Local datasets, adapters, and checkpoints are intentionally excluded from Git; compact experiment reports remain under `results/`.

## Evidence-first Output

`evidence_status`:

- `sufficient`: retrieved evidence is considered adequate for a local summary.
- `insufficient`: the system did not retrieve enough direct paper evidence for the requested detail. In this case, the agent returns a refusal message and does not produce a long generated answer.

`selection_reason`:

- `direct_algorithm_source`: selected because the question explicitly mentions an algorithm and the chunk comes from that algorithm's paper with acceptable semantic similarity and evidence quality.
- `semantic`: selected by semantic similarity.
- `diversity_fill`: selected to improve source diversity after direct/semantic candidates.

The current hybrid retriever additionally emits:

- `hybrid_rank`: selected from the primary Dense + BM25 + RRF and metadata-aware ranking while preserving per-paper diversity.
- `hybrid_fill`: selected from the remaining ranked candidates to fill the requested Top-K under the evidence-quality and per-paper limits.
- `entity_coverage`: selected to cover an otherwise missing detected title/alias in a multi-method or comparison query.

The Gradio page displays evidence status and Top-3 evidence cards before the **Experimental Research Summary**. For sufficient evidence, the interface exposes the retrieved evidence first and then waits for local Qwen2.5 7B generation. For insufficient evidence, it returns a fixed refusal without invoking the generator.

## Limitations

- The knowledge base is broader than the original prototype but remains bounded to 100 selected federated learning papers.
- PDF text extraction quality depends on the original paper text layer.
- The `10/10 = 100.0%` result for the early evidence-clean hybrid retriever is a hit rate on a small targeted retrieval benchmark, not a general QA accuracy score.
- The current hybrid retriever's `59/60 = 98.33%` result is Top-5 retrieval recall on the fixed 60-case benchmark, not answer-level QA accuracy.
- The local Qwen2.5 7B generator can still omit mechanisms or produce unreliable summaries, and its latency depends on local hardware.
- LoRA/SFT support is experimental; the repository does not currently claim a validated Full SFT model or production answer quality.
- Users should rely on the original paper evidence and page references.
- This project should not be used for high-risk or production-grade decision making.

## Roadmap

- Broader knowledge base beyond the current 100 papers
- Stronger answer-level factual and groundedness evaluation
- Broader generator and citation-grounding evaluation
- User-uploaded paper support
- Further evidence-grounded SFT experiments

## Disclaimer

Generated summaries are experimental. Important claims should be verified against the retrieved paper evidence and the original papers.

## Screenshots

No screenshots are included yet. Future screenshots should be placed under:

```text
assets/screenshots/
```

Suggested files:

- `assets/screenshots/evidence_first_demo.png`
- `assets/screenshots/multi_algorithm_demo.png`
- `assets/screenshots/insufficient_evidence_demo.png`
