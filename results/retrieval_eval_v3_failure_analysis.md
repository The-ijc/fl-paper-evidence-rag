# V3 Retrieval Failure Analysis

This report analyzes the frozen V3 baseline without changing retrieval behavior.

## Summary

- Top-1 misses: 12
- Top-3 misses: 8
- Top-5 misses: 7
- Strict comparison Top-5 incomplete: 4
- Dense diagnostic cutoff: Top-30
- The baseline searches all FAISS vectors, so `paper_in_full_candidate_pool` means the paper has at least one indexed chunk.

## Failure Taxonomy

- `B_ranking_failure`: 7
- `C_generic_background_interference`: 7
- `E_mechanism_semantic_mismatch`: 4
- `F_comparison_multi_source_failure`: 4
- `G_metadata_weakness`: 1

## Top-5 Failures

### FL100-R002 - asynchronous_fl

- Question: Which paper addresses the following research problem or mechanism? Scalability and privacy are two critical concerns for cross-device federated learning (FL) systems.
- Query type: `method_mechanism`
- Expected: nguyen-2021-federated-learning-with-buffered-asynchronous
- Failure types: B_ranking_failure, C_generic_background_interference, E_mechanism_semantic_mismatch
- Expected candidate diagnostics:
  - `nguyen-2021-federated-learning-with-buffered-asynchronous`: full_pool=True, best_dense_rank=31, best_quality_rank=31, best_score=0.846879
- Retrieved Top-5:
  1. `kairouz-2019-advances-and-open-problems-in` score=0.868430; 1 Introduction Federated learning (FL) is a machine learning setting where many clients (e.g. mobile devices or whole or- ganizations) collaboratively train a model under the orchestration of a central server (e.g. service provider), while keeping the training data decentralized. It embodies the principles of focused c
  2. `he-2020-group-knowledge-transfer-federated-learning` score=0.862915; 5 Discussion Federated learning (FL) is an art of trade-offs among many aspects, including model accuracy, data privacy, computational efficiency, communication cost, and scalability. We recognize the challenges of developing a universal method that can address all problems; thus, we discuss some limitations of our met
  3. `he-2020-fedml-a-research-library-and` score=0.856732; techniques for adversarial attacks to make FL robust [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 22], and proposing methods such as differential privacy (DP) and secure multiparty computation (SMPC) to protect privacy [25, 26, 27, 28, 29, 30, 31, 32, 33]. Although a lot of progress has been made, existing efforts
  4. `zhang-2021-subgraph-federated-learning-with-missing` score=0.852911; Though FedSage manifests advantageous performance, it confronts additional communication cost and potential privacy concerns. As communications are vital for federated learning, properly reducing communication and rigorously guaranteeing privacy protection in the distributed subgraph system can both be promising future
  5. `lai-2021-fedscale-benchmarking-model-and-system` score=0.852884; scale, all with minimal developer efforts. We com- bine the two to perform systematic benchmark- ing experiments and highlight potential opportu- nities for heterogeneity-aware co-optimizations in FL. FedScale is open-source and actively main- tained by contributors from different institutions at http://fedscale.ai. We

### FL100-R005 - communication_efficiency

- Question: Which paper addresses the following research problem or mechanism? Federated learning is a distributed framework according to which a model is trained over a set of devices, while keeping data localized.
- Query type: `method_mechanism`
- Expected: reisizadeh-2019-fedpaq-a-communication-efficient-federated
- Failure types: B_ranking_failure, C_generic_background_interference
- Expected candidate diagnostics:
  - `reisizadeh-2019-fedpaq-a-communication-efficient-federated`: full_pool=True, best_dense_rank=15, best_quality_rank=15, best_score=0.864993
- Retrieved Top-5:
  1. `ergun-2021-sparsified-secure-aggregation-for-privacy` score=0.879499; Federated learning is a distributed training framework to train machine learning models over the data collected and stored at a large number of data owners (users) [1]. Training is carried out through an iterative process coordinated by a central server, who maintains a global model. At each iteration, the server sends
  2. `kairouz-2019-advances-and-open-problems-in` score=0.876040; 8 Concluding Remarks Federated learning enables distributed client devices to collaboratively learn a shared prediction model while keeping all the training data on device, decoupling the ability to do machine learning from the need to store the data in the cloud. This goes beyond the use of local models that make pred
  3. `mcmahan-2017-communication-efficient-learning-of-deep` score=0.875233; meta-data over a mix network such as Tor [7] or via a trusted third party. We briefly discuss the possibility of combining federated learning with secure multiparty computation and differential privacy at the end of the paper. Federated Optimization We refer to the optimization problem implicit in federated learning as
  4. `acar-2021-federated-learning-based-on-dynamic` score=0.870685; Published as a conference paper at ICLR 2021 FEDERATED LEARNING BASED ON DYNAMIC REGULARIZATION Durmus Alp Emre Acar∗ alpacar@bu.edu Yue Zhao† yue.zhao@arm.com Ramon Matas Navarro† ramon.matas@arm.com Matthew Mattina† matthew.mattina@arm.com Paul N. Whatmough† paul.whatmough@arm.com Venkatesh Saligrama∗ srv@bu.edu ABST
  5. `wang-2020-tackling-the-objective-inconsistency-problem` score=0.868818; Broader Impact The future of machine learning lies in moving both data collection as well as model training to the edge. This nascent research field called federated learning considers a large number of resource- constrained devices such as cellphones or IoT sensors that collect training data from their environment. Du

### FL100-R008 - cross_silo_device_systems

- Question: Which paper addresses the following research problem or mechanism? Federated Learning (FL) is an emerging direction in distributed machine learning (ML) that enables in-situ model training and testing on edge data.
- Query type: `method_mechanism`
- Expected: lai-2020-oort-efficient-federated-learning-via
- Failure types: B_ranking_failure, C_generic_background_interference, E_mechanism_semantic_mismatch
- Expected candidate diagnostics:
  - `lai-2020-oort-efficient-federated-learning-via`: full_pool=True, best_dense_rank=31, best_quality_rank=31, best_score=0.859175
- Retrieved Top-5:
  1. `he-2020-fedml-a-research-library-and` score=0.884172; FedML supports three computing paradigms: on-device training for edge devices, distributed computing, and single-machine simulation. FedML also promotes di- verse algorithmic research with flexible and generic API design and comprehensive reference baseline implementations (optimizer, models, and datasets). We hope Fed
  2. `kairouz-2019-advances-and-open-problems-in` score=0.878441; 23University of Warwick, 24University of Washington, 25University of Wisconsin–Madison Abstract Federated learning (FL) is a machine learning setting where many clients (e.g. mobile devices or whole organizations) collaboratively train a model under the orchestration of a central server (e.g. service provider), while k
  3. `lai-2021-fedscale-benchmarking-model-and-system` score=0.875861; scale, all with minimal developer efforts. We com- bine the two to perform systematic benchmark- ing experiments and highlight potential opportu- nities for heterogeneity-aware co-optimizations in FL. FedScale is open-source and actively main- tained by contributors from different institutions at http://fedscale.ai. We
  4. `wang-2018-in-edge-ai-intelligentizing-mobile` score=0.874863; Learning (DRL) to jointly manage the communication and computation resources. And both cases of computation of- floading and edge caching among the MEC system (illustrated in Fig. 1) is discussed. In addition, Federated Learning [11 ] is introduced as a framework for training DRL agents in a distributed manner while 1)
  5. `bonawitz-2019-towards-federated-learning-at-scale` score=0.868158; TOWARDS FEDERATED LEARNING AT SCALE : S YSTEM DESIGN Keith Bonawitz 1 Hubert Eichner 1 Wolfgang Grieskamp 1 Dzmitry Huba 1 Alex Ingerman 1 Vladimir Ivanov 1 Chlo ́e Kiddon 1 Jakub Koneˇcn ́y 1 Stefano Mazzocchi 1 H. Brendan McMahan 1 Timon Van Overveldt1 David Petrou 1 Daniel Ramage 1 Jason Roselander 1 ABSTRACT Federa

### FL100-R029 - federated_multimodal

- Question: Which paper addresses the following research problem or mechanism? With the increasing amount of multimedia data on modern mobile systems and IoT infrastructures, harnessing these rich multimodal data without breaching user privacy becomes a critical issue.
- Query type: `method_mechanism`
- Expected: yu-2023-multimodal-federated-learning-via-contrastive
- Failure types: B_ranking_failure, E_mechanism_semantic_mismatch
- Expected candidate diagnostics:
  - `yu-2023-multimodal-federated-learning-via-contrastive`: full_pool=True, best_dense_rank=55, best_quality_rank=55, best_score=0.814282
- Retrieved Top-5:
  1. `kairouz-2019-advances-and-open-problems-in` score=0.836773; mechanisms can achieve more utility from a given userbase, compared to purely local or central DP mecha- nisms. For instance, [40] describes a system in which most users contribute their data in the local model of privacy, and a small fraction of users opt-in to contributing their data in the central DP model. This ena
  2. `wang-2018-in-edge-ai-intelligentizing-mobile` score=0.828796; (MEC) is proposed [1] as a novel paradigm for easing the bur- den of backbone networks by pushing the computation/storag e resources to the proximity of the User Equipments (UEs). On the other hand, MEC circumvents the long propagation delays introduced by transmitting data from mobile devices @ 2019 IEEE. Personal use
  3. `mcmahan-2017-communication-efficient-learning-of-deep` score=0.826824; meta-data over a mix network such as Tor [7] or via a trusted third party. We briefly discuss the possibility of combining federated learning with secure multiparty computation and differential privacy at the end of the paper. Federated Optimization We refer to the optimization problem implicit in federated learning as
  4. `mcmahan-2017-learning-differentially-private-recurrent-language` score=0.825865; plicit risk. The main goal of our work is to provide a strong guarantee that the trained model protects the privacy of individuals’ data without undue sacrifice in model quality. We are motivated by the problem of training models for next-word prediction in a mobile keyboard, and use this as a running example. This pro
  5. `he-2020-fedml-a-research-library-and` score=0.821605; may still be concerned about partial leakage of their data which may be inferred from the communi- cated model (e.g., [113]). Aside from protecting the privacy of users’ data, another critical security requirement for the FL platform, especially when operating over mobile devices, is the robustness towards user dropout

### FL100-R032 - federated_optimization

- Question: Which paper addresses the following research problem or mechanism? Federated learning (FL) is a challenging setting for optimization due to the heterogeneity of the data across different clients which gives rise to the client drift phenomenon.
- Query type: `method_mechanism`
- Expected: karimireddy-2020-mime-mimicking-centralized-stochastic-algorithms
- Failure types: B_ranking_failure, C_generic_background_interference
- Expected candidate diagnostics:
  - `karimireddy-2020-mime-mimicking-centralized-stochastic-algorithms`: full_pool=True, best_dense_rank=10, best_quality_rank=10, best_score=0.864532
- Retrieved Top-5:
  1. `diao-2020-heterofl-computation-and-communication-efficient` score=0.874192; Published as a conference paper at ICLR 2021 HETERO FL: C OMPUTATION AND COMMUNICATION EFFICIENT FEDERATED LEARNING FOR HETEROGE - NEOUS CLIENTS Enmao Diao Department of Electrical and Computer Engineering Duke University Durhm, NC 27705, USA enmao.diao@duke.edu Jie Ding School of Statistics University of Minnesota-Twi
  2. `kairouz-2019-advances-and-open-problems-in` score=0.873630; 23University of Warwick, 24University of Washington, 25University of Wisconsin–Madison Abstract Federated learning (FL) is a machine learning setting where many clients (e.g. mobile devices or whole organizations) collaboratively train a model under the orchestration of a central server (e.g. service provider), while k
  3. `he-2021-fedgraphnn-a-federated-learning-system` score=0.871529; Federated Learning (FL) is a distributed learning paradigm that addresses this data isolation prob- lem. In FL, training is an act of collaboration between multiple clients without requiring cen- tralized local data [54, 39]. Despite its successful application in domains like computer vision [32, 48, 37, 36] and natura
  4. `reddi-2020-adaptive-federated-optimization` score=0.871289; and analyze their convergence in the presence of heterogeneous data for general nonconvex settings. Our results highlight the interplay between client heterogeneity and communication efficiency. We also perform extensive experiments on these methods and show that the use of adaptive optimizers can significantly improve
  5. `mcmahan-2017-communication-efficient-learning-of-deep` score=0.870393; meta-data over a mix network such as Tor [7] or via a trusted third party. We briefly discuss the possibility of combining federated learning with secure multiparty computation and differential privacy at the end of the paper. Federated Optimization We refer to the optimization problem implicit in federated learning as

### FL100-R051 - security_robustness

- Question: Which papers should be retrieved to compare "How To Backdoor Federated Learning" with "Deep Leakage from Gradients"?
- Query type: `comparison`
- Expected: bagdasaryan-2018-how-to-backdoor-federated-learning, zhu-2019-deep-leakage-from-gradients
- Failure types: B_ranking_failure, F_comparison_multi_source_failure, G_metadata_weakness
- Expected candidate diagnostics:
  - `bagdasaryan-2018-how-to-backdoor-federated-learning`: full_pool=True, best_dense_rank=6, best_quality_rank=6, best_score=0.87032
  - `zhu-2019-deep-leakage-from-gradients`: full_pool=True, best_dense_rank=7, best_quality_rank=7, best_score=0.869388
- Retrieved Top-5:
  1. `nguyen-2021-federated-learning-with-buffered-asynchronous` score=0.884990; Ma, and T.-Y. Liu. Asynchronous stochastic gradient descent with delay compensation. InInternational Conference on Machine Learning, pages 4120–4129. PMLR, 2017. L. Zhu and S. Han. Deep leakage from gradients. In Federated learning, pages 17–31. Springer, 2020.
  2. `qiu-2023-efficient-vertical-federated-learning-with` score=0.873460; Zhu, L., Liu, Z., and Han, S. Deep leakage from gradients. Advances in neural information processing systems, 32, 2019.
  3. `wu-2021-fedkd-communication-efficient-federated-learning` score=0.873206; Attention-based lstm network for cross-lingual sen- timent classification. In EMNLP, pages 247–256. Ligeng Zhu and Song Han. 2020. Deep leakage from gradients. In Federated Learning , pages 17–31. Springer.
  4. `wu-2022-practical-vertical-federated-learning-with` score=0.872994; attacks. Such an attack could be similarly designed as the reconstruction attack [34] in horizontal federated learning. This privacy risk indicates merely prohibiting unnecessary data sharing is not sufficient to guarantee privacy. More strict and clear regulations above GDPR are desired to measure the permitted inform
  5. `sun-2019-can-you-really-backdoor-federated` score=0.871637; the learned model behaves differently on certain targeted sub-tasks while maintaining good overall performance on the primary task. For example, in image classification, the attacker may want the model to misclassify some “green cars” as birds while ensuring that other cars are correctly classified. For both targeted a

### FL100-R053 - statistical_heterogeneity

- Question: Which paper addresses the following research problem or mechanism? Federated learning has been widely applied to enable decentralized devices, which each have their own local data, to learn a shared model.
- Query type: `method_mechanism`
- Expected: kopparapu-2020-fedcd-improving-performance-in-non
- Failure types: B_ranking_failure, E_mechanism_semantic_mismatch
- Expected candidate diagnostics:
  - `kopparapu-2020-fedcd-improving-performance-in-non`: full_pool=True, best_dense_rank=216, best_quality_rank=216, best_score=0.846589
- Retrieved Top-5:
  1. `kairouz-2019-advances-and-open-problems-in` score=0.879782; 8 Concluding Remarks Federated learning enables distributed client devices to collaboratively learn a shared prediction model while keeping all the training data on device, decoupling the ability to do machine learning from the need to store the data in the cloud. This goes beyond the use of local models that make pred
  2. `mcmahan-2017-communication-efficient-learning-of-deep` score=0.871544; meta-data over a mix network such as Tor [7] or via a trusted third party. We briefly discuss the possibility of combining federated learning with secure multiparty computation and differential privacy at the end of the paper. Federated Optimization We refer to the optimization problem implicit in federated learning as
  3. `fallah-2020-personalized-federated-learning-a-meta` score=0.867384; Personalized Federated Learning: A Meta-Learning Approach Alireza Fallah∗, Aryan Mokhtari †, Asuman Ozdaglar ∗ Abstract In Federated Learning, we aim to train models across multiple computing units (users), while users can only communicate with a common central server, without exchanging their data samples. This mechan
  4. `wang-2018-in-edge-ai-intelligentizing-mobile` score=0.867137; Learning (DRL) to jointly manage the communication and computation resources. And both cases of computation of- floading and edge caching among the MEC system (illustrated in Fig. 1) is discussed. In addition, Federated Learning [11 ] is introduced as a framework for training DRL agents in a distributed manner while 1)
  5. `bagdasaryan-2018-how-to-backdoor-federated-learning` score=0.865204; reduce the accuracy of complex models on non-i.i.d. data [11] and are incompatible with secure aggregation. They cannot be applied to federated learning while protecting participants’ privacy. 3 Federated Learning Federated learning [43] distributes the training of a deep neural network across n participants by iterati


## Additional Strict Comparison Failures

- `FL100-R039` expected ['mcmahan-2017-communication-efficient-learning-of-deep', 'li-2023-towards-interpretable-federated-learning']; retrieved papers: ['bonawitz-2019-towards-federated-learning-at-scale', 'reisizadeh-2019-fedpaq-a-communication-efficient-federated', 'mcmahan-2017-communication-efficient-learning-of-deep', 'liu-2020-federated-unlearning', 'sattler-2019-robust-and-communication-efficient-federated']
- `FL100-R054` expected ['li-2018-federated-optimization-in-heterogeneous-networks', 'cheng-2023-momentum-benefits-non-iid-federated']; retrieved papers: ['cheng-2023-momentum-benefits-non-iid-federated', 'kairouz-2019-advances-and-open-problems-in', 'diao-2020-heterofl-computation-and-communication-efficient', 'li-2021-ditto-fair-and-robust-federated', 'alam-2022-fedrolex-model-heterogeneous-federated-learning']
- `FL100-R057` expected ['caldas-2018-leaf-a-benchmark-for-federated', 'beutel-2020-flower-a-friendly-federated-learning']; retrieved papers: ['caldas-2018-leaf-a-benchmark-for-federated', 'kairouz-2019-advances-and-open-problems-in', 'he-2020-fedml-a-research-library-and', 'lai-2021-fedscale-benchmarking-model-and-system', 'li-2019-fair-resource-allocation-in-federated']
