# FL-LLM Runtime-Matched Pilot Report

## Decision

**PILOT FAILED.** The 200-sample adapter reached a 77.5% sufficient answer rate and a 50.0% insufficient refusal accuracy. Both required thresholds were 80%, so the formal Runtime-Matched Full SFT was not started.

## Runtime-Matched Dataset

| Split | Original | Aligned | Rejected | Sufficient | Insufficient |
|---|---:|---:|---:|---:|---:|
| Train | 1200 | 290 | 910 | 167 | 123 |
| Val | 140 | 61 | 79 | 39 | 22 |
| Test | 160 | 71 | 89 | 46 | 25 |
| Total | 1500 | 422 | 1078 | 252 | 170 |

Train sufficient support statistics:

- Exact/same-paper support in Top-1: 151/167 = 90.42%
- Support in Top-3: 167/167 = 100.00%
- Same-paper support: 3/167 = 1.80%
- Paper-level leakage: 0
- V3 metadata traceability errors: 0
- Original answers modified: No
- Original Evidence-First 1500 modified: No

Rejections across all splits:

- `no_runtime_support`: 694
- `over_max_length`: 219, Train only
- `runtime_answerable`: 146 insufficient records
- `runtime_fewer_than_top3`: 17
- `runtime_gate_insufficient`: 2 sufficient records

The 1024-token training limit was enforced without truncation. Evidence-valid Val/Test records over 1024 tokens were retained only for full-generation evaluation and marked ineligible for training.

## Pilot Data

- Train: 200 records, 160 sufficient and 40 insufficient
- Held-out eval: 60 records, 40 sufficient and 20 insufficient
- Train categories: all 20 represented
- Eval categories: all 20 represented
- Eval source: 59 Val records and 1 Test record
- Pilot train/eval ID overlap: 0
- Reserved independent Full Test: 70 records, 45 sufficient and 25 insufficient
- Pilot eval/reserved Full Test overlap: 0

## Pilot Training

- Base model: `Qwen/Qwen2.5-0.5B-Instruct`
- LoRA: r=8, alpha=16, dropout=0.05
- Targets: `q_proj`, `k_proj`, `v_proj`, `o_proj`
- Assistant-only loss: verified
- Trainable parameters: 1,081,344 / 495,114,112 = 0.2184%
- Epochs: 3
- Steps: 600/600
- Learning rate: 1e-4 with linear warmup/decay
- Batch size: 1
- Seed: 20260925
- Max length: 1024, truncation disabled
- Initial reference loss: 1.5686858892
- Final reference loss: 0.6743312478
- Final step loss: 0.1241245791
- NaN/divergence: No
- Adapter: `adapters/sft_runtime_matched_pilot/`
- Adapter reload through `QwenGeneratorBackend`: Passed
- Complete loss history: 600 entries in `training_report.json`

## Held-Out Evaluation

All models used the same 60 questions, live `RetrieverV31`, Top-3 evidence, evidence gate, ContextBuilder, system/user prompt, greedy decoding, and `max_new_tokens=220`. Saved and live Top-3 chunk IDs matched for all 60 records.

| Model | Sufficient Answer Rate | Insufficient Refusal Accuracy | Behavior Accuracy | Grounded Answer Rate |
|---|---:|---:|---:|---:|
| Base Qwen2.5 | 97.5% (39/40) | 0.0% (0/20) | 65.0% | 92.5% |
| Refined Tiny 40 | 60.0% (24/40) | 50.0% (10/20) | 56.67% | 60.0% |
| Pilot 200 | 77.5% (31/40) | 50.0% (10/20) | 68.33% | 77.5% |

Pilot failure counts:

- False refusals: 9
- False answers: 10
- Invalid outputs: 0
- Sufficient false-refusal rate: 22.5%
- Insufficient false-answer rate: 50.0%

The evidence gate returned `sufficient` for all 60 evaluation cases. Therefore all 9 Pilot false refusals and all 10 correct Pilot refusals were model-generated; there was no program-gate refusal in this evaluation.

## Failure Analysis

False refusals by supporting rank:

- Rank 1: 6
- Rank 2: 1
- Rank 3: 2

False-refusal categories were federated optimization (2), federated unlearning (2), fairness (2), federated multimodal (1), personalized FL (1), and model heterogeneity (1). Since 6/9 had direct rank-1 support, retrieval noise does not explain most false refusals.

False answers occurred in federated distillation (2), foundations/general (2), and one each in cross-silo/device systems, domain adaptation/generalization, statistical heterogeneity, federated foundation models, privacy preserving, and fairness. The Pilot improved refusal behavior over Base from 0% to 50%, but did not learn a reliable evidence-insufficiency boundary.

There is no universal or catastrophic all-refusal collapse: Pilot answered 77.5% of sufficient cases and improved over Tiny's 60%. There is still a material refusal bias relative to Base (22.5% versus 2.5% false refusals). Over-answering remains severe because half of insufficient cases received answers.

## Checkpoint Status

The Pilot process started before checkpoint hooks existed. Its optimizer, scheduler, RNG, and step state existed only in PID 30780 memory, so `CURRENT_PROCESS_CHECKPOINT_SUPPORTED = NO`. It was not interrupted and completed all 600 steps before saving the final adapter.

`src/19_train_lora_sft.py` now supports subsequent runs with:

- `--save_steps`, default 50
- `--save_total_limit`, default 3
- `--checkpoint_dir`
- `--resume_from_checkpoint`
- Atomic temporary-directory save then rename
- LoRA weights, optimizer, scheduler, training state, loss history, config, dataset identifiers, and Python/NumPy/PyTorch CPU/CUDA RNG state
- Deterministic epoch sampler and batch-position resume without replaying completed batches
- `KeyboardInterrupt` emergency checkpoint at the last completed optimizer step

The checkpoint smoke test saved and reloaded a real PEFT checkpoint at `checkpoints/checkpoint_resume_smoke/checkpoint-50`. It restored global step 50, epoch 1, batch position 50, optimizer, scheduler, and RNG state.

## Engineering Constraints

- Retriever V3.1 modified: **No**
- Dense/BM25/RRF/metadata ranking modified: **No**
- Runtime Prompt modified: **No**
- ContextBuilder semantics modified: **No**
- Base model or LoRA architecture modified: **No**
- Original 1500 dataset modified: **No**
- Test records entered Pilot Train: **No**
- Benchmark-specific hard-code added: **No**
- New Training-Serving mismatch found: **No**
- Full SFT started: **No**

## Recommendation

The next most valuable step is a focused audit of the 10 false answers and 9 false refusals to improve runtime-matched decision-boundary data quality before another Pilot. Do not start Full SFT from this Pilot configuration: it failed both automatic gates, and scaling it would likely preserve both refusal bias and over-answering.
