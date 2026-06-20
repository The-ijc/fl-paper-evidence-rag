# Retrieval V2.1 Evidence-Clean Evaluation

说明：V2.1 指标是 evidence-clean 索引 + agent 混合检索结果；V1/V2 指标读取历史结果文件，未覆盖旧结果。

## Metrics

| Metric | Hit Count | Total | Hit Rate |
| --- | ---: | ---: | ---: |
| V1 pure vector Top-3 | 6 | 10 | 60.0% |
| V2 title-aware pure vector Top-3 | 7 | 10 | 70.0% |
| V2.1 evidence-clean hybrid Top-3 | 10 | 10 | 100.0% |

## Additional Checks

- Garbage marker count in V2.1 retrieval results: `0`
- Multi-algorithm FedProx + FedBN direct evidence: `True`
- Security aggregation evidence_status: `insufficient`
- FedProx route: `concept`

## V2.1 Per-Case Results

| ID | Question | Expected | Hit | Top-3 Sources |
| --- | --- | --- | --- | --- |
| R01 | FedAvg 的核心聚合思想是什么？ | fedavg | HIT | 1. 01_FedAvg_McMahan2017.pdf p.5 0.8240 direct_algorithm_source<br>2. 01_FedAvg_McMahan2017.pdf p.6 0.8226 direct_algorithm_source<br>3. 05_FedBN_Li2021.pdf p.3 0.8367 semantic |
| R02 | FedProx 为什么能够缓解 Non-IID 数据下的 client drift？ | fedprox | HIT | 1. 02_FedProx_Li2020.pdf p.9 0.8649 direct_algorithm_source<br>2. 02_FedProx_Li2020.pdf p.3 0.8645 direct_algorithm_source<br>3. 05_FedBN_Li2021.pdf p.1 0.8890 semantic |
| R03 | SCAFFOLD 中控制变量的作用是什么？ | scaffold | HIT | 1. 03_SCAFFOLD_Karimireddy2020.pdf p.9 0.8473 direct_algorithm_source<br>2. 03_SCAFFOLD_Karimireddy2020.pdf p.5 0.8472 direct_algorithm_source<br>3. 09_FedAsync_Xie2020.pdf p.11 0.8185 diversity_fill |
| R04 | FedNova 主要解决客户端本地训练步数不一致导致的什么问题？ | fednova | HIT | 1. 04_FedNova_Wang2020.pdf p.8 0.8493 direct_algorithm_source<br>2. 04_FedNova_Wang2020.pdf p.8 0.8466 direct_algorithm_source<br>3. 09_FedAsync_Xie2020.pdf p.6 0.8479 semantic |
| R05 | FedBN 为什么不聚合 Batch Normalization 参数？ | fedbn | HIT | 1. 05_FedBN_Li2021.pdf p.3 0.8701 direct_algorithm_source<br>2. 05_FedBN_Li2021.pdf p.9 0.8654 direct_algorithm_source<br>3. 08_FedDF_Lin2020.pdf p.6 0.8664 semantic |
| R06 | Ditto 如何兼顾全局共享知识和客户端个性化？ | ditto | HIT | 1. 06_Ditto_Li2021.pdf p.1 0.8660 direct_algorithm_source<br>2. 06_Ditto_Li2021.pdf p.1 0.8524 direct_algorithm_source<br>3. 13_FedLLM_Survey_Yao2024.pdf p.3 0.8318 diversity_fill |
| R07 | FedProto 为什么使用类别原型进行通信？ | fedproto | HIT | 1. 07_FedProto_Tan2022.pdf p.1 0.8477 direct_algorithm_source<br>2. 07_FedProto_Tan2022.pdf p.4 0.8448 direct_algorithm_source<br>3. 11_FDLoRA_Qi2024.pdf p.8 0.8356 diversity_fill |
| R08 | FedDF 如何利用知识蒸馏聚合客户端模型？ | feddf | HIT | 1. 08_FedDF_Lin2020.pdf p.7 0.8547 direct_algorithm_source<br>2. 08_FedDF_Lin2020.pdf p.2 0.8545 direct_algorithm_source<br>3. 11_FDLoRA_Qi2024.pdf p.11 0.8587 semantic |
| R09 | FedAsync 中的 staleness 为什么会影响模型更新？ | fedasync | HIT | 1. 09_FedAsync_Xie2020.pdf p.6 0.8753 direct_algorithm_source<br>2. 09_FedAsync_Xie2020.pdf p.5 0.8599 direct_algorithm_source<br>3. 10_FL_Survey_Kairouz2021.pdf p.81 0.8470 diversity_fill |
| R10 | 联邦学习中的统计异质性通常包含哪些类型？ | kairouz | HIT | 1. 10_FL_Survey_Kairouz2021.pdf p.19 0.8694 semantic<br>2. 06_Ditto_Li2021.pdf p.6 0.8625 semantic<br>3. 05_FedBN_Li2021.pdf p.1 0.8608 semantic |

## V2.1 Misses

V2.1 evidence-clean hybrid Top-3 无 MISS。
