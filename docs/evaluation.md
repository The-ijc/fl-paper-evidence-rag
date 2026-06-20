# Evaluation

This project currently reports retrieval evaluation, not general answer factuality.

## Retrieval Protocol

The main retrieval benchmark contains 10 targeted federated learning questions. Each question has an expected paper-source keyword such as `fedavg`, `fedprox`, `scaffold`, or `kairouz`.

A case is counted as a hit if the expected source appears in the Top-3 retrieved evidence cards.

This means:

- The metric is **Top-3 expected-source hit rate**.
- It is not an answer-level factuality score.
- It does not imply general-purpose QA accuracy.

## Pure Vector vs Hybrid Retrieval

The project reports both pure vector retrieval and hybrid retrieval:

- **Pure vector retrieval** ranks by embedding similarity only.
- **Hybrid retrieval** may use title-aware embeddings, direct algorithm-paper prioritization, evidence cleaning, source diversity, and rule-based reranking.

These settings should not be treated as interchangeable.

## Current Results

| Retrieval setting | Top-3 hit rate |
| --- | ---: |
| V1 pure vector | 6/10 = 60.0% |
| V2 title-aware pure vector | 7/10 = 70.0% |
| V2.1 evidence-clean hybrid | 10/10 = 100.0% |

## V2.1 Additional Checks

The V2.1 report also checks:

- whether retrieved evidence contains garbage markers such as `<latexit`, `sha1_base64`, or `/uni000`;
- whether a multi-algorithm FedProx + FedBN question retrieves direct evidence from both papers;
- whether a production security aggregation detail question returns `evidence_status=insufficient`;
- whether the FedProx client-drift question is routed as `concept`.

## Result Files

Historical and current reports are stored in:

```text
results/retrieval_eval_top3.json
results/retrieval_eval_v2_comparison.json
results/retrieval_eval_v2_comparison.md
results/retrieval_eval_v2_1_evidence_clean.json
results/retrieval_eval_v2_1_evidence_clean.md
```

For answer-level evaluation, see:

```text
results/rag_answer_eval_predictions.jsonl
results/rag_answer_eval_manual_score_template.md
```

Those files are intended for manual review of generated local summaries and should not be confused with retrieval hit-rate metrics.
