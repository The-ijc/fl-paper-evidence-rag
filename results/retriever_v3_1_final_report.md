# Retriever V3.1 Final Report

## 1. Resume State

- The interrupted evaluator had actually completed with exit code 0.
- `src/retriever_v3_1.py`, `src/16_analyze_v3_retrieval_failures.py`, and `src/17_evaluate_retriever_v3_1.py` were complete on disk.
- No merge markers, TODOs, placeholder functions, or partial writes were found.
- All three files pass `py_compile`; imports complete without an exception.
- The interruption happened after evaluation started and after result files were written, before the previous task could present its final response.

## 2. Frozen V3 Baseline Failure Taxonomy

Official baseline misses: Top-1 12, Top-3 8, Top-5 7. Strict comparison Top-5 was incomplete in 4 cases. The analysis covers the 12 official Top-1 misses plus two additional strict-comparison cases.

| Failure type | Count |
| --- | ---: |
| A. Candidate recall failure | 0 |
| B. Ranking failure | 7 |
| C. Generic-background interference | 7 |
| D. Method alias failure in the 60-case set | 0 |
| E. Mechanism semantic mismatch | 4 |
| F. Comparison multi-source failure | 4 |
| G. Metadata weakness | 1 |

The V3 baseline searches all FAISS vectors, so all seven official Top-5 expected papers existed in its full candidate pool. Four mechanism targets were outside a practical Dense Top-30, but this is recorded as mechanism/ranking weakness rather than an index-level candidate absence.

Top-5 failures:

| Case | Category | Best quality dense rank | Main causes |
| --- | --- | ---: | --- |
| FL100-R002 | asynchronous_fl | 31 | B, C, E |
| FL100-R005 | communication_efficiency | 15 | B, C |
| FL100-R008 | cross_silo_device_systems | 31 | B, C, E |
| FL100-R029 | federated_multimodal | 55 | B, E |
| FL100-R032 | federated_optimization | 10 | B, C |
| FL100-R051 | security_robustness | 6 / 7 | B, F, G |
| FL100-R053 | statistical_heterogeneity | 216 | B, E |

Detailed questions, expected papers, scores, text previews, and candidate diagnostics are stored in:

- `results/retrieval_eval_v3_failure_analysis.json`
- `results/retrieval_eval_v3_failure_analysis.md`

## 3. V3.1 Capabilities

- Dense retrieval uses the frozen 7,000-vector E5/FAISS V3 index.
- Sparse retrieval is an in-memory BM25 Okapi implementation with `k1=1.5` and `b=0.75`; it adds no package dependency.
- BM25 documents combine title, derived aliases, category, secondary categories, and chunk text.
- Dense Top-30 and BM25 Top-30 are fused with Reciprocal Rank Fusion using `k=60`.
- Method aliases are derived from manifest titles and corpus evidence. For corpus-derived `Fed*` aliases, the earliest paper with repeated use is selected; there is no paper-specific alias map.
- Metadata priors use exact alias/entity matches, title overlap, and category overlap.
- Generic background handling combines corpus IDF-weighted query specificity with a small penalty for generic FL-definition chunks that lack title/entity support.
- Multi-entity comparison queries reserve coverage opportunities for each detected title/alias while retaining semantic and quality thresholds.
- Existing evidence quality filtering and per-paper diversity limits remain active.
- `diagnose_expected_papers()` is read-only and reports Dense rank, BM25 rank, candidate inclusion, RRF rank, and final pre-selection rank.

## 4. Ablation

| Profile | Top-1 | Top-3 | Top-5 | Mechanism Top-5 | Comparison Top-5 | Strict both-paper Top-5 | Old 10 Top-3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A. V3 Dense + existing rules | 80.0% | 86.7% | 88.3% | 70.0% | 95.0% | 80.0% | 50.0% |
| B. Dense + metadata | 83.3% | 90.0% | 90.0% | 70.0% | 100.0% | 100.0% | 90.0% |
| C. Dense + BM25 + RRF | 90.0% | 95.0% | 96.7% | 90.0% | 100.0% | 85.0% | 80.0% |
| D. Full V3.1 | 90.0% | 95.0% | 98.3% | 95.0% | 100.0% | 100.0% | 100.0% |

Interpretation:

- Metadata alone repairs comparison coverage and most filename-dependent legacy routing, but does not improve mechanism Top-5.
- BM25 + RRF produces the largest mechanism gain: 70% to 90% before metadata/specificity reranking.
- Full metadata/reranking adds one more mechanism hit and restores strict comparison coverage from 85% to 100%.

## 5. V3.1 Full Results

- Top-1: 54/60 = 90.00%
- Top-3: 57/60 = 95.00%
- Top-5: 59/60 = 98.33%
- Direct identification: 20/20 at Top-1, Top-3, and Top-5
- Method/mechanism: Top-1 70%, Top-3 85%, Top-5 95%
- Comparison: Top-1, Top-3, and Top-5 all 100%
- Strict two-paper comparison Top-5: 20/20 = 100%
- Old 10-case regression suite: 10/10, restored from V3's 5/10 without filename routing

All categories reach 100% Top-5 except `statistical_heterogeneity`, which remains 2/3 (66.7%). Full category details are in `results/retrieval_eval_v3_1_ablation.md`.

## 6. Remaining Failure

Only `FL100-R053` remains an official Top-5 miss.

- Expected: `kopparapu-2020-fedcd-improving-performance-in-non`
- Dense rank: 216
- BM25 rank: 1
- Entered V3.1 candidate pool: yes
- RRF rank: 7
- Final reranked candidate rank: 15
- Selected Top-5 rank: none
- Failure type: B ranking failure + E mechanism semantic mismatch
- Conclusion: candidate recall is working; generic wording and later metadata/specificity boosts still favor other papers.

The complete Top-5 records and scores are stored in `results/retrieval_eval_v3_1_failures.json`.

## 7. Regression Check

- No Top-3 regression.
- No Top-5 regression.
- One Top-1 regression: `FL100-R035` moved from rank 1 to rank 2, while remaining a Top-3/Top-5 hit.
- Seven new Top-1 hits produce a net gain of six Top-1 cases.
- Six of the seven V3 Top-5 failures are repaired; the only unrepaired case is R053.

## 8. Files

New source files:

- `src/retriever_v3_1.py`
- `src/16_analyze_v3_retrieval_failures.py`
- `src/17_evaluate_retriever_v3_1.py`

New result files:

- `results/retrieval_eval_v3_failure_analysis.json`
- `results/retrieval_eval_v3_failure_analysis.md`
- `results/retrieval_eval_v3_1_100papers.json`
- `results/retrieval_eval_v3_1_100papers.md`
- `results/retrieval_eval_v3_1_ablation.json`
- `results/retrieval_eval_v3_1_ablation.md`
- `results/retrieval_eval_v3_1_failures.json`
- `results/retriever_v3_1_final_report.md`

The frozen V3 index, benchmark, baseline code, and baseline result were not overwritten.

## 9. Hard-Code Audit

The V3.1 ranking path contains no benchmark question checks, expected-paper checks, or paper-specific routing table. Alias extraction is corpus-driven. The analysis-only V3 taxonomy script contains a vocabulary of legacy method names to label baseline alias failures; that vocabulary is not imported by V3.1 and cannot affect retrieval scores.

## 10. Freeze Decision

Retriever V3.1 is stable enough to freeze for the current RAG baseline and proceed to the SFT phase. Its only official Top-5 miss is a ranking ambiguity already present in the candidate pool, not a systemic candidate recall failure. A V3.2 CrossEncoder is not justified before broader out-of-sample retrieval evaluation.
