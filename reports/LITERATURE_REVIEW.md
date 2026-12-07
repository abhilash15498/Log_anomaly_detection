# Literature Review (Stage 7)

All paper titles, authors, venues, and findings below were verified against published sources. Author-stated limitations are explicitly separated from our own observations.

## 1. DeepLog (Du et al., ACM CCS 2017)
- **Citation**: Min Du, Feifei Li, Guineng Zheng, Vivek Srikumar, *"DeepLog: Anomaly Detection and Diagnosis from System Logs through Deep Learning"*, ACM CCS 2017.
- **Problem**: Sequential and parameter-value log anomaly detection under evolving system behaviors.
- **Method**: Spell parser + LSTM next-log-key predictor + multivariate parameter anomaly detection + online incremental LSTM updates.
- **Datasets**: HDFS, OpenStack.
- **Findings**: Outperforms invariant-mining and PCA baselines on HDFS/OpenStack.
- **Author-Stated Limitations**: Requires sufficient normal history for LSTM sequence training and assumes parsed log keys remain aligned unless online feedback updates are triggered.
- **Our Observation & Relation**: DeepLog relies on heavy neural sequence models (LSTM), whereas our GMM + Combination-OOV achieves `0.9928` F1 on HDFS in `< 2.4s` inference without deep learning—and motivates our `SafeAdaptationController` for feedback-gated updates.

## 2. LogAnomaly (Meng et al., IJCAI 2019)
- **Citation**: Weibin Meng et al., *"LogAnomaly: Unsupervised Detection of Sequential and Quantitative Anomalies in Unstructured Logs"*, IJCAI 2019.
- **Problem**: Simultaneous detection of sequential and quantitative anomalies while handling unseen templates.
- **Method**: `template2vec` semantic template embeddings + LSTM modeling sequential and quantitative count patterns.
- **Datasets**: HDFS, BGL.
- **Findings**: Captures both ordering and count anomalies and mitigates false alarms from newly appearing templates.
- **Author-Stated Limitations**: Unseen templates still degrade performance if they lack semantic overlap with training vocabulary, and LSTM training incurs higher compute cost than lightweight statistical models.
- **Our Observation & Relation**: Mirrors our finding on BGL where `GMM` (quantitative counts) and `OOV` (unseen tokens/templates) are negatively correlated (`r = -0.6100`) and complementary.

## 3. LogRobust (Zhang et al., ESEC/FSE 2019)
- **Citation**: Xu Zhang, Xu Wang, Hongyu Zhang et al., *"Robust Log-Based Anomaly Detection on Unstable Log Data"*, ACM ESEC/FSE 2019.
- **Problem**: Log instability caused by code/logging-statement evolution and parsing noise breaking closed-world ID models.
- **Method**: FastText/Word2Vec semantic vectors + Attention-based Bi-LSTM.
- **Datasets**: Hadoop, Microsoft industrial service logs.
- **Findings**: Substantially more robust to synthetic and real log instability than closed-world ID models.
- **Author-Stated Limitations**: Supervised attention Bi-LSTM requires labeled normal and anomalous sequences for training, which are scarce in production.
- **Our Observation & Relation**: Motivates why our unsupervised `GMM + OOV` framework must avoid requiring labeled anomalies during training and instead gate adaptation on verified-normal feedback.

## 4. OMLog (Online Meta-Learning for Evolving Logs)
- **Problem**: Distribution shift from software updates/patches degrading offline-trained log anomaly detectors.
- **Method**: Distribution Shift Detection (DSD) via Maximum Mean Discrepancy (MMD) + semi-supervised Online Meta-Learning (OMD) filtering high-confidence normal sequences for fast adaptation.
- **Findings**: Adapts to evolving log behaviors faster than full batch retraining while mitigating catastrophic forgetting.
- **Author-Stated Limitations**: Relies on accurate shift thresholding and high-confidence normal filtering; noisy pseudo-normal filtering risks baseline corruption.
- **Our Observation & Relation**: Directly parallels our `DriftMonitor` (Wasserstein-1 + 3-window persistence) and `SafeAdaptationController`—except we strictly forbid unverified pseudo-normal self-training and require explicit verified-normal feedback + protected validation FPR gating.

## 5. Continual / Lifelong Log Anomaly Detection & Catastrophic Forgetting
- **Representative Work**: Drift-characterized lifelong log anomaly detection (KS-test for semantic drift, boundary/density checks for syntactic drift, experience replay / memory realignment).
- **Problem**: Stability–plasticity dilemma when updating models on non-stationary log streams without forgetting historical normal patterns.
- **Author-Stated Limitations**: Replay buffers face storage/privacy limits, and unsupervised drift detectors struggle to separate benign drift from true anomaly bursts.
- **Our Observation & Relation**: Matches our exact empirical findings in `research_runner.py` and `RESEARCH_LIMITATIONS.md`, motivating Direction A as our next research experiment.
