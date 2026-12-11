# Budget-Aware Log Anomaly Detection Under Changing Log Patterns (GMM + OOV)

> **Course**: BAI506 Mini Project — Academic Year 2026–27  
> **Department**: Artificial Intelligence and Machine Learning, BMSIT&M  
> **Batch**: C3 | **Guide**: Dr. Archana Bhat  

---

## 👥 Team & Role Allocation

| Role | Team Member | USN | Core Responsibilities |
|---|---|---|---|
| **Member 1 — Data & Preprocessing Lead** | Abhilash Hiremath | `1BY24AI002` | Dataset acquisition (HDFS, BGL), fault-injection scenarios, regex/Drain3 log parsing, vectorization (`src/ingestion`, `src/preprocessing`, `data/`) |
| **Member 2 — ML Detection Lead** | Shrikrishna R Prabhu | `1BY24AI157` | Gaussian Mixture Model (GMM), Out-of-Vocabulary (OOV) & Combination-OOV, tail-preserving calibration, disagreement scoring, drift monitoring, safe continual adaptation (`src/detection`) |
| **Member 3 — LLM / Diagnosis Lead** | Deepak Suresh Naik | `1BY24AI037` | Context window aggregation, budget-aware & async Groq LLM root-cause diagnosis, remediation playbooks (`src/llm`) |
| **Member 4 — Integration & Dashboard Lead** | Vishnu Karanth A | `1BY24AI191` | Non-blocking Streamlit dashboard, background file processing, batch-scoped persistence, administrator triage loop, regression test suite (`src/dashboard`, `tests/`) |

---

## 📌 Project Overview

Modern cloud and enterprise infrastructures continuously emit high-volume log streams whose patterns evolve over time (concept drift). Static rules and single-signal detectors suffer from either high false-positive rates or missed novel failures.

This project implements a **leakage-safe, budget-aware GMM + OOV anomaly detection and incident recommendation platform**:

1. **Stage 1 — Hybrid Unsupervised Detection (`GMM + OOV`)**:
   - **Gaussian Mixture Model (GMM)**: Scores multivariate event-frequency and embedding deviations using negative log-likelihood.
   - **Out-of-Vocabulary (OOV) Detection**: Flags unseen log templates, unseen tokens, rare templates, and (for low-vocabulary block logs like HDFS) unseen event-set combinations.
   - **Tail-Preserving Calibration & Fusion**: Maps in-distribution scores monotonically via empirical percentiles and preserves upper-tail ordering (`tail_preserving_percentile`) without collapsing extreme anomalies to `1.0000`. Combines calibrated signals using validation-selected weights and disagreement (`|G - O|`).
2. **Stage 2 — Concept Drift Monitoring & Safe Continual Adaptation**:
   - **Wasserstein Drift Monitor**: Tracks consecutive windows of GMM scores, OOV novelty, and unseen-template rates with configurable persistence so isolated bursts do not trigger retraining.
   - **Guarded Adaptation & Coreset Replay**: Only administrator-verified normal samples enter the historical replay coreset (`Template + GMM` stratified). Candidate updates are accepted only if protected-normal FPR stays within bounds; otherwise automatic rollback restores the prior detector.
3. **Stage 3 — Budget-Aware Async LLM Root-Cause Diagnosis**:
   - **Alert-Budgeted Groq Integration**: Prioritizes top anomalies via disagreement-aware ranking and runs Groq root-cause diagnosis asynchronously (`AsyncDiagnosisManager`) with timeouts and graceful `diagnosis_unavailable` fallback when offline.
4. **Stage 4 — Non-Blocking Streamlit Operations Dashboard**:
   - Supports live telemetry streaming, large `.log`/`.txt` file upload via a background worker (`BackgroundFileProcessor`), file-signature-cached KPIs, batch-scoped incident investigation (`PersistedIncident` schema `2.0`), and a dedicated **HDFS & BGL Benchmark** tab.

---

## 📊 Verified Benchmark Results (5 Seeds: `42, 7, 13, 101, 202`)

All benchmark metrics are evaluated on **untouched test partitions** with strict Fit / Normal-Calibration / Validation / Test separation (`experiments/phase12/benchmark_hdfs_bgl.json`):

### 1. HDFS (575,061 blocks; 115,013 untouched test blocks, 3,340 anomalies)
| Method | Precision | Recall | F1 (Mean ± Std) | PR-AUC (Mean ± Std) | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| GMM only (`K=8, diag`) | 0.9708 | 0.9996 | 0.9850 ± 0.0019 | 0.9962 ± 0.0007 | 101.0 | 1.4 |
| OOV only (Combination-OOV) | 0.9780 | 0.9681 | 0.9730 ± 0.0009 | 0.9977 ± 0.0005 | 73.0 | 107.0 |
| **GMM + OOV (Proposed)** | **0.9874** | **0.9982** | **0.9928 ± 0.0006** | **0.9982 ± 0.0006** | **42.6** | **6.0** |

### 2. BGL (14,494 chronological 5-min windows; 2,899 untouched test windows, 225 anomalies)
| Method | Precision | Recall | F1 (Mean ± Std) | PR-AUC (Mean ± Std) | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| GMM only | 0.5745 | 0.1324 | 0.2106 ± 0.0581 | 0.2827 ± 0.0283 | 25.2 | 195.2 |
| OOV only (`ImprovedOOV`) | 0.6508 | 0.1822 | 0.2847 ± 0.0000 | 0.3545 ± 0.0000 | 22.0 | 184.0 |
| **GMM + OOV (Proposed)** | **0.4550** | **0.4489** | **0.3902 ± 0.0570** | **0.4014 ± 0.0583** | **176.2** | **124.0** |

### 3. Synthetic Microservice Target-Domain Validation (`models/microservice/`)
*Note: Clearly separated from offline HDFS/BGL benchmarks; uses reproducible synthetic microservice baseline and injected fault scenarios (`Fault A: Memory Leak/OOM`, `Fault B: DB Connection Starvation`, `Fault C: Cascading HTTP 500`).*
- Regenerated via `python -m src.detection.target_domain_validation`.
- Multi-seed (`42, 7, 13`): F1 `0.9293 ± 0.0220`, Recall `1.0000 ± 0.0000`, PR-AUC `0.9727 ± 0.0387`, Normal-only FPR `0.0767 ± 0.0258`.

---

## 📁 Repository Structure

```text
Log_anomaly_detection-main/
├── data/
│   ├── manifests/             # Dataset metadata & checksums
│   ├── processed/             # Incident/adaptation JSONL, session caches
│   └── raw/                   # Raw logs & uploaded .log/.txt files
├── docs/                      # Architecture, calibration, drift, coreset & performance docs
├── experiments/               # Reproducible JSON outputs (phase12, milestone6-8, coreset, target_domain)
├── models/                    # Saved HDFS, BGL, and microservice GMM + OOV artifacts
├── reports/                   # Evaluation reports & plots
├── src/
│   ├── schemas.py             # Pydantic data contracts (A.1 - A.4)
│   ├── ingestion/             # Live fault injector & stream emitters
│   ├── preprocessing/         # Log parser, vectorizer, multi-dataset loader
│   ├── detection/             # GMM, OOV, fusion, drift_monitor, adaptation, coreset_replay, monitoring_pipeline
│   ├── llm/                   # Groq client, prompt templates, diagnose_anomaly
│   └── dashboard/             # Non-blocking Streamlit app & admin feedback
└── tests/                     # 98 automated unit, integration, and AppTest regression tests
```

---

## 🛠️ Technology Stack

| Layer | Technology / Library |
|---|---|
| **Language** | Python 3.10+ (tested on Python 3.14) |
| **Benchmark Datasets** | LogHub (`HDFS_v1`, `BGL`) + Synthetic Microservice Target-Domain Stream |
| **Log Parsing & Vectorization** | Regex template normalization + deterministic `LogVectorizer` |
| **Anomaly Detection** | `scikit-learn` (`GaussianMixture`), `ImprovedOOVDetector`, `CombinationOOVDetector` |
| **Drift & Adaptation** | `scipy.stats.wasserstein_distance`, Template+GMM Coreset Replay, Protected-FPR Rollback |
| **LLM Diagnosis** | Groq API (`src/llm/client.py`) via bounded `AsyncDiagnosisManager` |
| **Dashboard & Charts** | Streamlit (`@st.cache_data`, `@st.cache_resource`, `@st.fragment`), Altair, Pandas |
| **Testing** | `pytest`, Streamlit `AppTest` (**97 passed, 1 skipped** when optional `embeddings.npz` is absent) |

---

## 🎯 Definition of Done

- [x] **Quantitative Evaluation**: 5-seed Precision, Recall, F1, PR-AUC, ROC-AUC, FP, and FN reported on untouched HDFS and BGL test splits.
- [x] **False-Positive & Drift Validation**: Protected-normal FPR checks, Wasserstein drift monitoring, and coreset replay validated across 5-seed and chronological experiments.
- [x] **Fault-Injection Showcase**: Memory Leak/OOM, DB Connection Starvation, and Cascading HTTP 500 scenarios detected and diagnosed end-to-end.
- [x] **Non-Blocking Interactive Dashboard**: 4-tab Streamlit UI with background file processing, file analytics histograms, incident investigation, and admin confirm/suppress feedback.
- [x] **Automated Regression Suite**: `pytest -v` passes (**97 passed, 1 skipped**).

---

## 🚀 Getting Started

### 1. Environment Setup
```bash
git clone https://github.com/abhilash15498/Log_anomaly_detection.git
cd Log_anomaly_detection

python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Running the Application & Benchmarks
- **Launch the Streamlit Monitoring Dashboard** (`http://localhost:8501`):
  ```bash
  streamlit run src/dashboard/app.py
  ```
- **Regenerate Microservice Target-Domain Models**:
  ```bash
  python -m src.detection.target_domain_validation
  ```
- **Regenerate Phase 12 HDFS & BGL 5-Seed Benchmark**:
  ```bash
  python -m src.detection.phase12_benchmark
  ```
- **Run Full Test Suite**:
  ```bash
  pytest -v
  ```

### 3. Environment Variables (Optional LLM Diagnosis)
- `GROQ_API_KEY`: Optional API key for live Groq LLM root-cause diagnosis (`src/llm/client.py`). Never commit API keys to Git. If unset or unreachable, the pipeline retains all anomaly alerts and marks `diagnosis_status="diagnosis_unavailable"`.

---

## 📚 Key Documentation
- [End-to-End Architecture](docs/END_TO_END_ARCHITECTURE.md)
- [Phase 12 Benchmark & Performance](docs/PHASE12_BENCHMARK_AND_PERFORMANCE.md)
- [Dashboard Performance Engineering (Phase 14)](docs/DASHBOARD_PERFORMANCE.md)
- [Streamlit Stability Validation (Phase 14)](docs/STREAMLIT_STABILITY_VALIDATION.md)
- [Target-Domain Calibration & Results](docs/TARGET_DOMAIN_CALIBRATION.md) | [Results](docs/TARGET_DOMAIN_RESULTS.md)
- [Clean-Clone Setup Guide](docs/CLEAN_CLONE_SETUP.md)
