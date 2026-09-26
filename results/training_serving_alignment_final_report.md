# FL-LLM Training-Serving Alignment Final Report

Checkpoint time: 2026-09-25 11:38:45 +08:00

## Executive conclusion

The integration fault is fixed: `FLResearchAgent` can explicitly use `RetrieverV31`, Runtime exposes a read-only end-to-end trace, and the training and serving message serializers are byte-identical for equivalent evidence. The original failure was an LLM-generated refusal after a `sufficient` gate decision, not an Agent Gate refusal.

The original 1-chunk training distribution does not match the live Top-3 context distribution. A separate 40-record runtime-matched dataset and adapter were built. The refined adapter passes a representative 4-case A/B suite and a 4-case full Runtime C suite, including train-in and train-out sufficient samples. However, the fixed difficult sufficient sample still refuses and only 21/32 sufficient training records choose the expected answer prefix in a first-token sweep. The systematic all-sufficient refusal is resolved, but sufficient-answer behavior is not yet stable enough to declare the overall issue fully solved or to begin formal 1200-sample SFT.

## Required results

1. **Original FLResearchAgent Retriever**

   It directly constructed the legacy `Retriever`, corresponding to the V2.1 evidence-clean index. Merely having `retriever_v3_1.py` in the repository did not put V3.1 in the actual serving chain.

2. **Explicit Retriever V3.1 support**

   Yes. `FLResearchAgent(retriever_version="v3_1", ...)` now constructs `RetrieverV31`. The default remains `legacy`, retrieval-only mode remains supported, and old experiments are not removed. A live trace confirmed `RetrieverV31`, index version `v3_1_hybrid`, and 7,000 indexed chunks.

3. **Origin of the sufficient failure**

   LLM-generated refusal. The supporting chunk was rank 1, `evaluate_evidence_status()` returned `sufficient`, and the trace recorded `gate_action="invoke_generator"`. The adapter then generated refusal text. Unsupported control questions were refused by the Agent Gate with `gate_action="program_refusal"`.

4. **Baseline Test A, exact training replay**

   Selected sufficient: pass. Selected insufficient: pass. The broader old-adapter sufficient sweep was unstable: 5/12 samples answered and 7/12 refused, so one successful replay did not establish robust memorization.

5. **Baseline Test B, ContextBuilder replay**

   Selected sufficient: pass. Selected insufficient: pass. Stored training messages and rebuilt Runtime messages were equal for both cases; system and user message diffs were empty.

6. **Baseline Test C, live Retriever V3.1**

   Sufficient: fail. Supporting chunk rank was 1, gate status was `sufficient`, and refusal origin was `llm_generated`. Insufficient: pass, refused by the Agent Gate.

7. **Training evidence chunks per sample**

   Original Evidence-First training examples used 1 evidence chunk per sample for this alignment comparison.

8. **Runtime evidence chunks per query**

   The tested serving path used Top-3, so ContextBuilder received 3 chunks per query.

9. **Training versus Runtime formatting differences**

   There was no serializer mismatch when the same evidence was supplied: question prefix, evidence prefix, numbering, source, page, separators, newlines, system prompt, user envelope, and chat template matched. Live retrieval changes the distribution by adding two distractor or generic chunks and by using live scores, order, and `hybrid_rank` selection metadata.

10. **Context distribution mismatch**

    Confirmed. The decisive mismatch was clean single-chunk training context versus live Top-3 context, not a different prompt template or tokenizer serialization.

11. **Runtime-matched tiny dataset**

    Built separately at `data/sft/runtime_matched_tiny/train.jsonl`. Sufficient examples use unmodified live Retriever V3.1 Top-3 results and require the support chunk to be present. Insufficient examples retain their existing refusal answers and use Runtime ContextBuilder formatting.

12. **Runtime-matched dataset quantity**

    40 total: 32 sufficient and 8 insufficient. Every record has 3 evidence chunks. Support rank is 1 in 31 cases and 2 in 1 case. Token length is 845 to 1,553, mean 1,069.75; selected `max_length` is 2,048.

13. **New Tiny Adapter loss**

    Initial runtime-matched training: loss 1.1149325371 to 0.0717253461 over 3 epochs and 120 steps. LoRA remained `r=8`, `alpha=16`, `dropout=0.05`, targeting `q_proj/k_proj/v_proj/o_proj`; assistant-only masking was verified.

    A one-epoch continuation produced the refined adapter. Its fixed reference loss changed from 0.0717253461 to 0.0962741151, so the refinement did not improve that aggregate reference-loss measurement and no further automatic training was performed.

14. **New Adapter paths**

    Initial: `adapters/sft_tiny_runtime_matched/`

    Refined diagnostic continuation: `adapters/sft_tiny_runtime_matched_refined/`

15. **New Adapter A/B/C results**

    Initial runtime-matched adapter: A 1/4, B 1/4, C sufficient 0/2, C insufficient 2/2.

    Refined adapter with the fixed difficult train-in sample: A 3/4, B 3/4, C sufficient 1/2, C insufficient 2/2. All four A/B message pairs were equal. The same difficult train-in sample failed in A, B, and C.

    Refined adapter supplementary representative suite: A 4/4, B 4/4, C sufficient 2/2, C insufficient 2/2. This includes one runtime-matched train-in sufficient sample, one train-out sufficient sample, one train-in insufficient sample, and one train-out insufficient sample.

    Stability check across all 32 runtime-matched sufficient training records: 21/32, or 65.625%, chose the reference answer's first token under greedy decoding; 11/32 chose a refusal prefix. This is why the representative pass is not treated as full resolution.

16. **Retriever algorithm modified**

    No. Dense retrieval, BM25, RRF, metadata/title/alias priors, generic-background handling, comparison coverage, and final V3.1 ranking were not changed. Only construction/integration and a read-only Runtime trace were added. The V3 FAISS index was not rebuilt or overwritten.

17. **Original 1500-record dataset modified**

    No. The 1,500 records, split files, answers, split ratios, and 100-paper corpus were not regenerated or edited. The runtime-matched 40-record dataset is a separate artifact.

## Runtime trace and generation parity

The read-only trace records query, retriever version/class, requested Top-K, chunk ID, paper ID, title, page, rank, score, selection reason, evidence status, gate action, final context, final system/user messages, rendered prompt, input token count, base/LoRA mode, resolved adapter path, and generation settings.

Tests and serving share `max_new_tokens=220`, greedy decoding (`do_sample=false`), no temperature, tokenizer chat template with generation prompt, and tokenizer EOS as both EOS and pad token. Direct token-ID comparison also confirmed that training-time `apply_chat_template(tokenize=True)` and Runtime render-then-tokenize serialization produce the same input IDs.

## Diagnosis

The original Runtime failure had two layers:

1. The serving agent silently used the legacy retriever unless V3.1 was injected externally. This integration gap is fixed through explicit retriever selection.
2. The Tiny adapter was trained mostly on a cleaner 1-chunk decision surface but served 3-chunk contexts. Runtime-matched training removed the universal refusal behavior, yet a 0.5B model trained on only 40 records still has an unstable first-token answer/refusal boundary.

Adapter tensor checks found no loading defect: all saved LoRA tensors matched the Runtime-loaded tensors. The remaining failure is therefore not explained by retriever selection, Agent Gate behavior, prompt formatting, chat-template serialization, or adapter loading.

## Artifacts

- Baseline diagnostics: `results/training_serving_alignment_baseline.json`
- Runtime-matched dataset stats: `data/sft/runtime_matched_tiny/dataset_stats.json`
- Initial adapter report: `adapters/sft_tiny_runtime_matched/alignment_test_report.json`
- Refined fixed-case report: `adapters/sft_tiny_runtime_matched_refined/alignment_test_report.json`
- Refined supplementary report: `adapters/sft_tiny_runtime_matched_refined/alignment_test_report_supplementary.json`
- Refined first-token sweep: `results/refined_sufficient_first_token_sweep.json`

## Readiness decision

**Has the sufficient Runtime refusal problem been solved?** Partially. The systemic behavior where all sufficient Runtime cases refuse is solved, and the complete serving chain can answer both train-in and train-out sufficient examples. It is not fully or stably solved because the fixed difficult case still fails and the all-sufficient first-token pass rate is only 21/32.

**Ready for formal 1200-sample SFT?** No. The integration layer is ready, but formal training should wait until the full training input construction is Runtime-matched and a broader deterministic preflight shows stable answer/refusal separation. No formal SFT was started.
