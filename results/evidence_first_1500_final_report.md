# Evidence-First 1500 SFT Dataset Report

## Outcome

1. Local Qwen batch data generation was fully stopped. No local model was used
   to construct the final question/answer records.
2. Historical checkpoints contained 89 samples. The audit retained 86 and
   rejected 3: two had unsupported answer numbers and one contained an answer
   artifact inside the question. Historical files were not deleted or changed.
3. Codex/offline construction contributed 1,414 final records: 1,034 new
   sufficient records and 380 insufficient records.
4. Final total: 1,500.
5. Split: train 1,200; validation 140; test 160.
6. Evidence status: sufficient 1,120; insufficient 380.
7. All 20 categories contain exactly 75 records.
8. Paper coverage: 100/100 papers. Per-paper quotas are train 20, validation 7,
   and test 8.
9. Paper-level leakage: none. Paper overlap is empty for every split pair.
10. Unwanted duplicates: 0 sufficient questions, 0 sufficient answers, and 0
    question/evidence pairs. There are 380 intentional sufficient/insufficient
    question pairs and 379 repeated fixed refusal answers by design.
11. Evidence traceability: all evidence fields (`chunk_id`, `paper_id`, title,
    page, text, and source file) exactly match the frozen V3 metadata. Error
    count: 0.
12. Token lengths: mean 529.64; median 524; P90 584; P95 614.05; P99 677.02;
    maximum 764. Counts above 512/1024/1536/2048 are 937/0/0/0.
13. Selected `max_length`: 1,024.
14. Tiny overfit used 16 train records (12 sufficient, 4 insufficient), three
    epochs, and assistant-only loss. Reference loss decreased from 0.907825 to
    0.083172.
15. Adapter path: `adapters/sft_tiny_overfit_1500/`.
16. Runtime adapter loading: successful. The active model was
    `PeftModelForCausalLM`, and the smoke test used Retriever V3.1 with the
    frozen 7,000-vector V3 index.
17. Sufficient Runtime test: failed. V3.1 retrieved the expected training chunk
    at rank 1 and the evidence gate returned `sufficient`, but generation still
    answered `证据无法可靠回答此问题。`.
18. Insufficient Runtime test: successful. The evidence gate returned
    `insufficient` and the Runtime returned its fixed refusal.

## Additional Notes

- Negative evidence used another same-category, same-split paper for 300
  records. The 80 validation/test records used a related paper from another
  category in the same split because the fixed 3/1/1 paper design leaves only
  one validation and one test paper per category. Split isolation took priority.
- Newly constructed sufficient answers use a Chinese evidence-grounding lead-in
  followed by a support sentence extracted from the visible V3 evidence. This
  favors traceability and speed over fully natural Chinese paraphrasing.
- `FLResearchAgent` still imports the legacy `Retriever` by default. The smoke
  harness injected `RetrieverV31` during construction without editing the
  frozen retriever, FAISS index, context builder, or Runtime prompt.
- PEFT saved 1,081,344 trainable LoRA parameters (0.2184% of 495,114,112 total)
  across `q_proj`, `k_proj`, `v_proj`, and `o_proj` in all 24 layers.

## Readiness Decision

Do not start the formal 1,200-sample LoRA SFT yet. First make Retriever V3.1 an
explicit Runtime dependency and rerun a small training smoke test built with the
same top-k context distribution used at inference. Proceed only after a
sufficient query with correctly retrieved evidence produces a grounded answer
instead of a refusal.
