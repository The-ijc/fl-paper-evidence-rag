# Retriever V3.1 Evaluation and Ablation

The frozen 60-case benchmark is evaluated without changing its questions or ground truth.

## Ablation

| Profile | Top-1 | Top-3 | Top-5 | Mechanism Top-5 | Comparison Top-5 | Strict Both Top-5 | Old 10 Top-3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A. V3 Dense + existing rules | 80.0% | 86.7% | 88.3% | 70.0% | 95.0% | 80.0% | 50.0% |
| B. V3.1 Dense + metadata | 83.3% | 90.0% | 90.0% | 70.0% | 100.0% | 100.0% | 90.0% |
| C. V3.1 Dense + BM25 + RRF | 90.0% | 95.0% | 96.7% | 90.0% | 100.0% | 85.0% | 80.0% |
| D. V3.1 Full hybrid | 90.0% | 95.0% | 98.3% | 95.0% | 100.0% | 100.0% | 100.0% |

## V3.1 Full By Category

| Category | Top-1 | Top-3 | Top-5 |
| --- | ---: | ---: | ---: |
| asynchronous_fl | 66.7% | 100.0% | 100.0% |
| communication_efficiency | 66.7% | 66.7% | 100.0% |
| cross_silo_device_systems | 66.7% | 66.7% | 100.0% |
| decentralized_fl | 100.0% | 100.0% | 100.0% |
| domain_adaptation_generalization | 100.0% | 100.0% | 100.0% |
| fairness | 100.0% | 100.0% | 100.0% |
| federated_distillation | 100.0% | 100.0% | 100.0% |
| federated_foundation_models | 100.0% | 100.0% | 100.0% |
| federated_graph_learning | 100.0% | 100.0% | 100.0% |
| federated_multimodal | 66.7% | 100.0% | 100.0% |
| federated_optimization | 100.0% | 100.0% | 100.0% |
| federated_unlearning | 66.7% | 100.0% | 100.0% |
| foundations_general | 100.0% | 100.0% | 100.0% |
| model_heterogeneity | 100.0% | 100.0% | 100.0% |
| personalized_fl | 100.0% | 100.0% | 100.0% |
| privacy_preserving | 100.0% | 100.0% | 100.0% |
| security_robustness | 100.0% | 100.0% | 100.0% |
| statistical_heterogeneity | 66.7% | 66.7% | 66.7% |
| systems_benchmarks_evaluation | 100.0% | 100.0% | 100.0% |
| vertical_fl | 100.0% | 100.0% | 100.0% |

## Remaining Failures

- `FL100-R053` (statistical_heterogeneity): B_ranking_failure, E_mechanism_semantic_mismatch. Expected paper entered the V3.1 candidate pool but did not survive final Top-5 ranking/coverage.
