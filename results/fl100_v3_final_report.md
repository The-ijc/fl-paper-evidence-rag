# FL-LLM 100-Paper Knowledge Base V3 Final Report

完成时间：2026-09-24 16:30 +08:00

## 1. Acquisition 结果

- 最终有效论文：100
- 昨日 checkpoint 已下载并验证：44
- 今日新增并验证：56
- 原始 13 篇论文：全部保留
- 相对原始 13-paper corpus 的新增论文：87
- 最终 failed：0
- 重复 PDF：0
- PDF parse failure：0
- 总页数：1,873
- Manifest：`data/knowledge/papers_manifest.jsonl`
- Corpus report：`data/knowledge/fl100_corpus_report.json`

网络恢复测试结果：arXiv、PMLR、NeurIPS 可访问；OpenReview 返回 HTTP 403。昨日遗留的 18 次失败和 38 个未开始任务均通过有限重试完成，没有替换 selected paper，也没有重新下载已验证 PDF。

## 2. Corpus 分布

每个方向均为 5 篇：

| Category | Papers |
| --- | ---: |
| asynchronous_fl | 5 |
| communication_efficiency | 5 |
| cross_silo_device_systems | 5 |
| decentralized_fl | 5 |
| domain_adaptation_generalization | 5 |
| fairness | 5 |
| federated_distillation | 5 |
| federated_foundation_models | 5 |
| federated_graph_learning | 5 |
| federated_multimodal | 5 |
| federated_optimization | 5 |
| federated_unlearning | 5 |
| foundations_general | 5 |
| model_heterogeneity | 5 |
| personalized_fl | 5 |
| privacy_preserving | 5 |
| security_robustness | 5 |
| statistical_heterogeneity | 5 |
| systems_benchmarks_evaluation | 5 |
| vertical_fl | 5 |

Year 分布：2017: 3，2018: 4，2019: 15，2020: 19，2021: 16，2022: 8，2023: 15，2024: 10，2025: 4，2026: 6。

Venue 分布：arXiv 78；其余 22 篇分别来自或标注为 AISTATS/PMLR、ICML/PMLR、NeurIPS、ICLR、AAAI、USENIX OSDI、IEEE ICC、IEEE GLOBECOM、IEEE Access、IEEE Network、IEEE TDSC、IEEE TNNLS、IEEE TMI、IEEE TSIPN、IEEE TBD、ICCS/Springer、TMLR 等正式 venue 或公开 proceedings。逐项原始字符串见 `data/knowledge/processed/v3_100papers/knowledge_base_statistics.json`。

## 3. V3 Index

- Chunking：原 V2.1 evidence-clean pipeline
- Chunk size：900 chars
- Overlap：150 chars
- Embedding：`intfloat/multilingual-e5-small`
- Embedding dimension：384
- FAISS：`IndexFlatIP`
- Similarity：归一化向量的 cosine similarity
- Chunks：7,000
- Vectors：7,000
- Metadata records：7,000
- 覆盖论文：100
- 每篇 chunks：最少 23，最多 414，平均 70.0
- 去重 chunks：3

一致性验证：`FAISS ntotal == metadata count == chunk count == 7000`，metadata vector IDs 从 0 到 6999 连续。

V3 文件：

- `data/knowledge/processed/v3_100papers/fl_papers_v3_100papers.faiss`
- `data/knowledge/processed/v3_100papers/fl_papers_v3_100papers_metadata.jsonl`
- `data/knowledge/processed/v3_100papers/chunks_v3_100papers.jsonl`
- `data/knowledge/processed/v3_100papers/index_config_v3_100papers.json`
- `data/knowledge/processed/v3_100papers/knowledge_base_statistics.json`

旧 13-paper V2.1 index 未覆盖。其 index、metadata、chunks 和 config 的修改时间仍为 2026-06-20。

## 4. 60-Case Retrieval Benchmark

Benchmark：`data/evaluation/retrieval_eval_100papers.jsonl`

- Cases：60
- Categories：20，每类 3 题
- Difficulty：easy 20，medium 20，hard 20
- Question types：direct identification 20，method/mechanism 20，comparison 20
- Retriever：未修改的 V2.1 Retriever selection logic

正式指标采用保存 evaluator 的定义：只要 Top-K 中出现任一 expected paper 即记为 hit。

| Metric | Hits | Cases | Recall |
| --- | ---: | ---: | ---: |
| Top-1 | 48 | 60 | 80.00% |
| Top-3 | 52 | 60 | 86.67% |
| Top-5 | 53 | 60 | 88.33% |

按 question type：

| Type | Top-1 | Top-3 | Top-5 |
| --- | ---: | ---: | ---: |
| direct_paper_identification | 100% | 100% | 100% |
| method_mechanism | 55% | 65% | 70% |
| comparison | 85% | 95% | 95% |

Comparison case 每题有两篇 expected papers。若改用“必须同时召回两篇”的严格完整性口径，20 个 comparison cases 的 Top-3 为 13/20 (65%)，Top-5 为 16/20 (80%)。该补充口径不改变正式 evaluator 结果。

## 5. Category-Level Performance

| Category | Top-1 | Top-3 | Top-5 |
| --- | ---: | ---: | ---: |
| asynchronous_fl | 66.7% | 66.7% | 66.7% |
| communication_efficiency | 66.7% | 66.7% | 66.7% |
| cross_silo_device_systems | 66.7% | 66.7% | 66.7% |
| decentralized_fl | 100% | 100% | 100% |
| domain_adaptation_generalization | 100% | 100% | 100% |
| fairness | 100% | 100% | 100% |
| federated_distillation | 100% | 100% | 100% |
| federated_foundation_models | 66.7% | 66.7% | 100% |
| federated_graph_learning | 100% | 100% | 100% |
| federated_multimodal | 66.7% | 66.7% | 66.7% |
| federated_optimization | 66.7% | 66.7% | 66.7% |
| federated_unlearning | 100% | 100% | 100% |
| foundations_general | 33.3% | 100% | 100% |
| model_heterogeneity | 66.7% | 100% | 100% |
| personalized_fl | 66.7% | 100% | 100% |
| privacy_preserving | 100% | 100% | 100% |
| security_robustness | 66.7% | 66.7% | 66.7% |
| statistical_heterogeneity | 66.7% | 66.7% | 66.7% |
| systems_benchmarks_evaluation | 100% | 100% | 100% |
| vertical_fl | 100% | 100% | 100% |

## 6. Top-5 Failure Cases

完整 question、expected papers、Top-1/3/5、scores、page、chunk ID 和 selection reason 已保存到 `results/retrieval_eval_v3_100papers.json`。下面列出 7 个正式 Top-5 miss：

1. `FL100-R002` (`asynchronous_fl`, mechanism): expected Buffered Asynchronous Aggregation。Top-5 为 Kairouz (0.868430)、FedGKT (0.862915)、FedML (0.856732)、Subgraph FL (0.852911)、FedScale (0.852884)。Expected paper 在扩展到 Top-25 后位于 selected rank 14，raw semantic rank 31。
2. `FL100-R005` (`communication_efficiency`, mechanism): expected FedPAQ。Top-5 为 Sparsified Secure Aggregation (0.879499)、Kairouz survey (0.876040)、FedAvg (0.875233)、FedDyn (0.870685)、FedNova paper (0.868818)。Expected paper 在 selected rank 10，raw semantic rank 15。
3. `FL100-R008` (`cross_silo_device_systems`, mechanism): expected Oort。Top-5 为 FedML (0.884172)、Kairouz survey (0.878441)、FedScale (0.875861)、Edge AI (0.874863)、FL at Scale (0.868158)。Expected paper 在 selected rank 16，raw semantic rank 31。
4. `FL100-R029` (`federated_multimodal`, mechanism): expected Multimodal FL via Contrastive Representation Ensemble。Top-5 为 Kairouz survey (0.836773)、Edge AI (0.828796)、FedAvg (0.826824)、DP RNN (0.825865)、FedML (0.821605)。Expected paper 在 selected rank 20，raw semantic rank 55。
5. `FL100-R032` (`federated_optimization`, mechanism): expected Mime。Top-5 为 HeteroFL (0.874192)、Kairouz survey (0.873630)、FedGraphNN (0.871529)、FedOpt (0.871289)、FedAvg (0.870393)。Expected paper 在 selected rank 8，raw semantic rank 10。
6. `FL100-R051` (`security_robustness`, comparison): expected How To Backdoor FL + Deep Leakage from Gradients。Top-5 为 FedBuff (0.884990)、Efficient VFL (0.873460)、FedKD (0.873206)、Practical VFL (0.872994)、Can You Really Backdoor FL (0.871637)。两篇 expected papers 分别在 selected rank 6/7，raw semantic rank 6/7。
7. `FL100-R053` (`statistical_heterogeneity`, mechanism): expected FedCD。Top-5 为 Kairouz survey (0.879782)、FedAvg (0.871544)、Per-FedAvg (0.867384)、Edge AI (0.867137)、How To Backdoor FL (0.865204)。Expected paper 未进入 selected Top-25。

## 7. 与旧 13-Paper RAG 的比较

旧 V2.1 报告在原 10-case benchmark 上为 10/10 Top-3。将同一组 10 个问题原样运行到 V3 index，结果为 5/10；未覆盖旧报告，也未计入正式 60-case 指标。

主要新增问题：

1. Corpus 扩大后，survey、foundation、system overview 等通用段落会与泛化问题形成高相似度，挤压真正目标论文。
2. V2.1 的算法直达规则只检查 `source_file` / `source_stem`。V3 使用规范化 paper slug；FedAvg、FedProx、FedNova、FedDF、FedAsync 等方法名不一定出现在 slug 中，因此原有 direct algorithm source routing 失效。旧 10-case 中恰好是这 5 项失去命中。
3. V2.1 所谓 title-aware embedding 实际输入是 `source_stem + source_file + page + text`，没有使用 V3 metadata 中明确的 `title` 字段。规范化 slug 与论文正式标题不等价。
4. 60-case 中 6/7 Top-5 misses 来自 method/mechanism 问题；这些问题使用的 abstract excerpt 多为高度通用的背景首句，区分度不足。该现象同时反映 Retriever 的大语料抗干扰能力和 benchmark 的问题构造质量。
5. Comparison evaluator 的正式 hit 定义为 expected set 的任意交集，可能高估“同时找齐两篇论文”的能力；严格 Top-5 完整召回为 80%。

本轮遵守冻结约束，没有修改 Retriever、hybrid reranking、evidence sufficiency、ContextBuilder、GeneratorBackend、Prompt，也没有执行 SFT。

## 8. 输出与复现

- 正式 JSON：`results/retrieval_eval_v3_100papers.json`
- 正式 Markdown：`results/retrieval_eval_v3_100papers.md`
- 本报告：`results/fl100_v3_final_report.md`

复现 V3 evaluation 时，应使用本地模型缓存并启用 Hugging Face offline mode；V3 evaluator 会在运行期把原 Retriever 指向独立 V3 文件，不覆盖 V2.1 index。
