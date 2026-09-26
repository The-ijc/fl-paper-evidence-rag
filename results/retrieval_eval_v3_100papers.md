# FL100 Retrieval Evaluation

The V3 index is evaluated with the unchanged V2.1 Retriever selection logic.

## Overall

| Metric | Hits | Cases | Recall |
| --- | ---: | ---: | ---: |
| Top-1 | 48 | 60 | 80.0% |
| Top-3 | 52 | 60 | 86.7% |
| Top-5 | 53 | 60 | 88.3% |

## By Category

| Category | Cases | Top-1 | Top-3 | Top-5 |
| --- | ---: | ---: | ---: | ---: |
| asynchronous_fl | 3 | 66.7% | 66.7% | 66.7% |
| communication_efficiency | 3 | 66.7% | 66.7% | 66.7% |
| cross_silo_device_systems | 3 | 66.7% | 66.7% | 66.7% |
| decentralized_fl | 3 | 100.0% | 100.0% | 100.0% |
| domain_adaptation_generalization | 3 | 100.0% | 100.0% | 100.0% |
| fairness | 3 | 100.0% | 100.0% | 100.0% |
| federated_distillation | 3 | 100.0% | 100.0% | 100.0% |
| federated_foundation_models | 3 | 66.7% | 66.7% | 100.0% |
| federated_graph_learning | 3 | 100.0% | 100.0% | 100.0% |
| federated_multimodal | 3 | 66.7% | 66.7% | 66.7% |
| federated_optimization | 3 | 66.7% | 66.7% | 66.7% |
| federated_unlearning | 3 | 100.0% | 100.0% | 100.0% |
| foundations_general | 3 | 33.3% | 100.0% | 100.0% |
| model_heterogeneity | 3 | 66.7% | 100.0% | 100.0% |
| personalized_fl | 3 | 66.7% | 100.0% | 100.0% |
| privacy_preserving | 3 | 100.0% | 100.0% | 100.0% |
| security_robustness | 3 | 66.7% | 66.7% | 66.7% |
| statistical_heterogeneity | 3 | 66.7% | 66.7% | 66.7% |
| systems_benchmarks_evaluation | 3 | 100.0% | 100.0% | 100.0% |
| vertical_fl | 3 | 100.0% | 100.0% | 100.0% |

## Top-5 Failures

- FL100-R002 (asynchronous_fl): Which paper addresses the following research problem or mechanism? Scalability and privacy are two critical concerns for cross-device federated learning (FL) systems. Expected: nguyen-2021-federated-learning-with-buffered-asynchronous.
- FL100-R005 (communication_efficiency): Which paper addresses the following research problem or mechanism? Federated learning is a distributed framework according to which a model is trained over a set of devices, while keeping data localized. Expected: reisizadeh-2019-fedpaq-a-communication-efficient-federated.
- FL100-R008 (cross_silo_device_systems): Which paper addresses the following research problem or mechanism? Federated Learning (FL) is an emerging direction in distributed machine learning (ML) that enables in-situ model training and testing on edge data. Expected: lai-2020-oort-efficient-federated-learning-via.
- FL100-R029 (federated_multimodal): Which paper addresses the following research problem or mechanism? With the increasing amount of multimedia data on modern mobile systems and IoT infrastructures, harnessing these rich multimodal data without breaching user privacy becomes a critical issue. Expected: yu-2023-multimodal-federated-learning-via-contrastive.
- FL100-R032 (federated_optimization): Which paper addresses the following research problem or mechanism? Federated learning (FL) is a challenging setting for optimization due to the heterogeneity of the data across different clients which gives rise to the client drift phenomenon. Expected: karimireddy-2020-mime-mimicking-centralized-stochastic-algorithms.
- FL100-R051 (security_robustness): Which papers should be retrieved to compare "How To Backdoor Federated Learning" with "Deep Leakage from Gradients"? Expected: bagdasaryan-2018-how-to-backdoor-federated-learning, zhu-2019-deep-leakage-from-gradients.
- FL100-R053 (statistical_heterogeneity): Which paper addresses the following research problem or mechanism? Federated learning has been widely applied to enable decentralized devices, which each have their own local data, to learn a shared model. Expected: kopparapu-2020-fedcd-improving-performance-in-non.
