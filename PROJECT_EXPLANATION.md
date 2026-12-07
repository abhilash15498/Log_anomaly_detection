# AI-Driven Infrastructure Monitoring and Intelligent Incident Recommendation System
## Complete Phase 1 Project Explainer & Technical Guide

> **Course**: BAI506 Mini Project — Academic Year 2026–27  
> **Department**: Artificial Intelligence and Machine Learning, BMSIT&M  
> **Batch**: C3 | **Guide**: Dr. Archana Bhat  

---

## 👥 Team & Role Allocation

| Role | Team Member | USN | Core Ownership |
|---|---|---|---|
| **Member 1 — Data & Preprocessing Lead** | Abhilash Hiremath | `1BY24AI002` | HDFS acquisition, Log sanitization, `sentence-transformers` embeddings, synthetic fault injector (`src/ingestion`, `src/preprocessing`, `data/`) |
| **Member 2 — ML Detection Lead** | Shrikrishna R Prabhu | `1BY24AI157` | GMM density detector, Out-of-Vocabulary (OOV) detector, hybrid percentile calibration & evaluation (`src/detection`, `src/models/`) |
| **Member 3 — LLM / RAG Lead** | Deepak Suresh Naik | `1BY24AI037` | Context window aggregator, structured prompt engineering, local Ollama / API LLM client (`src/llm/`) |
| **Member 4 — Integration & Dashboard Lead** | Vishnu Karanth A | `1BY24AI191` | Streamlit interactive UI, administrator feedback loop, end-to-end integration pipeline (`src/dashboard/`, `tests/`) |

---

## 💡 The Core Mental Model (How It Works)

Modern enterprise servers continuously produce millions of lines of unstructured logs every minute. When a server crashes, finding the root cause is like searching for a needle in a haystack.

To solve this efficiently, our system uses a **two-stage cooperative architecture**:

```text
+-----------------------------------------------------------------------------------------+
|                                    INCOMING RAW LOGS                                    |
+-----------------------------------------------------------------------------------------+
                                             │
                                             ▼
+─────────────────────────────────────────────────────────────────────────────────────────+
| STAGE 1: THE SCOUT (Lightweight ML Detection Engine)                                     |
| • Operates in milliseconds with low compute overhead                                    |
| • Sanitizes logs -> Converts to 384-dim semantic embeddings -> Evaluates in ML models   |
| • 95%+ of routine, normal logs pass through quietly without waking anyone               |
+─────────────────────────────────────────────────────────────────────────────────────────+
                                             │ (Only when Anomaly Threshold is breached!)
                                             ▼
+─────────────────────────────────────────────────────────────────────────────────────────+
| STAGE 2: THE DOCTOR (LLM Reasoning Layer)                                               |
| • Wakes up ONLY when an anomaly is confirmed by the Scout                               |
| • Pulls the 5-log temporal context window (2 logs before, the anomaly, 2 logs after)    |
| • Reads the story of the incident and diagnoses the root cause in plain English         |
| • Recommends concrete shell commands and remediation actions                             |
+─────────────────────────────────────────────────────────────────────────────────────────+
                                             │
                                             ▼
+─────────────────────────────────────────────────────────────────────────────────────────+
| STAGE 3: ADMINISTRATOR DASHBOARD & FEEDBACK LOOP (Streamlit UI)                         |
| • Visualizes live alerts, metric charts, and the LLM recommendation card                |
| • Admin clicks [Confirm] or [Dismiss (False Alarm)]                                     |
| • Dismissals dynamically adapt detection thresholds to curb alert fatigue over time     |
+─────────────────────────────────────────────────────────────────────────────────────────+
```

---

## ⚡ How the System Works in Real-Time (End-to-End Operational Lifecycle)

In production environments, servers do not wait for an engineer to upload log files or copy-paste text. The system operates autonomously via an event-driven, closed-loop pipeline from log generation to automated remediation:

```text
[External Services / OS / Containers]
                 │  (Writes to disk / stdout)
                 ▼
  ┌────────────────────────────────┐
  │  data/raw/live_stream.log      │  <── Live append-only log file
  └────────────────────────────────┘
                 │
                 │ 1. Passive Polling (every 250ms) + Host Hardware Sampling (CPU/RAM)
                 ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ ⚡ AUTONOMOUS REAL-TIME OBSERVER (src/dashboard/app.py)                │
  │ • Detects newly appended log lines without human intervention          │
  │ • Samples live machine load via psutil (CPU %, Memory %)               │
  └────────────────────────────────────────────────────────────────────────┘
                 │
                 │ 2. Sub-millisecond Regex Parsing & Vectorization (<0.05ms)
                 ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ 🧹 STAGE 1A: TEMPLATE SANITIZATION & VECTORIZATION                     │
  │ • Strips volatile IPs, Block IDs, and hex addresses into clean tokens  │
  │ • Maps template into a 384-dimensional dense semantic embedding        │
  │ • Uses in-memory template cache for instantaneous embedding lookup     │
  └────────────────────────────────────────────────────────────────────────┘
                 │
                 │ 3. Multi-Model Inference (<0.2ms)
                 ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ 🤖 STAGE 1B: GMM + OOV HYBRID ANOMALY DETECTOR                         │
  │ • Detector 1: Gaussian Mixture Model (Diagonal-covariance density NLL) │
  │ • Detector 2: Out-of-Vocabulary (OOV) unseen token & template novelty  │
  │ • Decision Rule: Empirical mid-rank percentiles fused with equal       │
  │   weight: (gmm_percentile + oov_percentile) / 2.0 >= hybrid_threshold  │
  └────────────────────────────────────────────────────────────────────────┘
         │                                         │
         │ (below threshold)                       │ (above threshold: ANOMALY!)
         ▼                                         ▼
  [Normal Log Event]               ┌──────────────────────────────────────────────┐
  Passed quietly to stream         │ 📦 STAGE 1C: 5-LOG TEMPORAL CONTEXT PACKAGING│
  (95%+ of routine traffic)        │ • 2 logs prior (antecedents / buildup)       │
                                   │ • 1 root log (triggering anomalous event)    │
                                   │ • 2 logs after (cascading failure / fallout) │
                                   │ • Packaged into Contract A.2 DetectionResult │
                                   └──────────────────────────────────────────────┘
                                                   │
                                                   │ 4. Dispatched to LLM Doctor
                                                   ▼
                                   ┌──────────────────────────────────────────────┐
                                   │ 🧠 STAGE 2: LLM SRE REASONING ENGINE         │
                                   │ (Groq API: openai/gpt-oss-20b + Heuristic)   │
                                   │ • Evaluates the chronological story          │
                                   │ • Filters out false alarms (e.g. MapReduce)  │
                                   │ • Assesses severity (Critical/High/Med/Low)  │
                                   │ • Synthesizes root-cause explanation         │
                                   │ • Emits executable bash remediation playbook │
                                   │ • Packaged into Contract A.3 IncidentReport  │
                                   └──────────────────────────────────────────────┘
                                                   │
                                                   │ 5. Displayed on Dashboard
                                                   ▼
                                   ┌──────────────────────────────────────────────┐
                                   │ 🖥️ STAGE 3: INTERACTIVE INCIDENT DASHBOARD    │
                                   │ • Real-time alerts & visual log timeline     │
                                   │ • AI root-cause diagnosis & bash scripts     │
                                   │ • Live host CPU % and RAM % resource meters  │
                                   └──────────────────────────────────────────────┘
                                                   │
                                                   │ 6. Human-in-the-Loop Feedback
                                                   ▼
                                   ┌──────────────────────────────────────────────┐
                                   │ 🔄 STAGE 4: CLOSED-LOOP SENSITIVITY FEEDBACK │
                                   │ • [Confirm Incident] -> Generates SRE Ticket │
                                   │ • [Suppress Alert]   -> Auto-adapts detector │
                                   │   thresholds to silence repeat noise (A.4)   │
                                   └──────────────────────────────────────────────┘
```

### Detailed Real-Time Step Breakdown:

#### 1. Passive Log Acquisition (Zero Manual Pasting)
* Real enterprise systems do not require engineers to upload CSVs or paste error messages into text boxes.
* The system monitors a target file (default: `data/raw/live_stream.log`). Whenever an external service (or our built-in fault simulator) writes a line of text, the observer detects the byte offset change and immediately processes the new lines.
* Python's `psutil` library runs concurrently, sampling host CPU load and virtual memory usage so hardware context is tied to log anomalies.

#### 2. Sub-Millisecond Normalization & Embedding (<0.05ms)
* When a log line arrives, `src/preprocessing/parser.py` strips dynamic parameters (e.g., `/10.250.19.102:54106` $\rightarrow$ `<IP>`, `blk_-19428...` $\rightarrow$ `<BLOCK>`).
* The sanitized template is converted into a 384-dimensional dense semantic vector via `src/preprocessing/vectorizer.py`.
* An in-memory cache ensures that previously seen log templates are vectorized in **microseconds** without re-running the neural model.

#### 3. GMM + OOV Hybrid Evaluation
* Incoming log events are scored by the two active detectors:
  1. **Gaussian Mixture Model (`GMMDetector`)** computes negative log-likelihood (NLL) over the 384-dimensional log embedding (optionally reduced via PCA inside `GMMDetector`). Higher NLL indicates lower density under the normal traffic distribution.
  2. **Out-of-Vocabulary Detector (`OOVDetector`)** measures `unseen_token_ratio` and `unseen_template` against normal training vocabulary/templates, producing `0.5 * (unseen_token_ratio + float(unseen_template))`.
* **Combined Decision Rule**: Both raw scores are mapped to `[0, 1]` empirical mid-rank percentiles against the held-out calibration reference distributions (`_empirical_percentile`), then fused with equal weight (`fuse_calibrated_scores`: `(gmm_percentile + oov_percentile) / 2.0`). An event is flagged as anomalous when the fused score meets or exceeds the calibrated `hybrid` threshold (adaptable via administrator feedback).

#### 4. The 5-Log Temporal Context Window
* A single error log rarely explains why a server crashed. The critical root cause usually happened seconds earlier (e.g., a memory allocation burst or connection pool exhaustion).
* The observer maintains a rolling buffer and packages the **5-log chronological sequence**:
  * 2 context logs immediately preceding the event (the buildup)
  * 1 root event log (the incident)
  * 2 context logs immediately following (the aftermath)
* This window, along with live CPU/RAM metrics, is packaged into standardized Pydantic schema **Contract A.2 (`DetectionResult`)**.

#### 5. Autonomous LLM SRE Triage & Remediation (<1.5s)
* Contract A.2 is dispatched to the LLM Reasoning Layer (`src/llm/client.py`).
* Acting as a virtual Senior Site Reliability Engineer (SRE), the LLM:
  * Reads the sequence of events as an unfolding story.
  * Filters out harmless bursts (such as routine MapReduce block allocations, correctly labeling them **LOW SEVERITY**).
  * Pinpoints genuine faults (e.g., database connection pool exhaustion or heap memory saturation).
  * Generates an actionable, copy-pasteable **Operational Remediation Playbook** with exact bash commands (`hdfs fsck`, `docker restart`, `systemctl status`).
  * Emits standardized Pydantic schema **Contract A.3 (`IncidentReport`)**.
* If the remote cloud API is unreachable, an **offline heuristic fallback engine** guarantees zero downtime.

#### 6. Interactive Dashboard & Closed-Loop Adaptive Feedback
* The incident appears in the Streamlit UI (`src/dashboard/app.py`):
  * **Tab 1 (Autonomous Real-Time Observer)**: Live event interceptor, hardware meters, and on-demand failure burst injection.
  * **Tab 2 (Active Incident Queue & Audit)**: Benchmark audit of 84 HDFS incidents with interactive single-row selection, 5-log timeline, and AI diagnosis.
* **Administrator Triage Action**:
  * **Confirm Incident (Valid Anomaly)**: Validates the issue and generates an incident ticket.
  * **Suppress Alert (False Alarm)**: Appends a record to `feedback_records.jsonl` (Contract A.4) and calls `adapt_threshold()`. The system automatically raises the sensitivity threshold for that pattern, dynamically eliminating alert fatigue over time.

---

## 📖 Deep-Dive: Concepts Explained for Complete Beginners

### 1. What is a Server Log?
A server log is a line of timestamped text that a program writes to record what it just did:
```text
081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010
```
Logs contain critical clues, but machine learning algorithms cannot compute on raw text strings—they can only perform math on matrices of numbers.

### 2. Log Parsing & Template Sanitization
* **The Problem**: Look at the log above. It has random IDs like `blk_-1608999...` and IP addresses like `/10.250.19.102:54106`. If we feed unique IDs to an ML model, it will think *every single log line is new and unique*.
* **The Solution**: We apply regular expression sanitization in `src/preprocessing/parser.py` to replace dynamic variables with standardized tokens:
  * Block IDs $\rightarrow$ `<BLOCK>`
  * IP Addresses $\rightarrow$ `<IP>`
  * Numbers $\rightarrow$ `<NUM>`
* **Result**: `10,000` noisy, chaotic log lines collapse into just **`422` clean semantic templates**:
  ```text
  "Receiving block <BLOCK> src: <IP> dest: <IP>"
  ```

### 3. Vectorization & Semantic Embeddings
* **What is Vectorization?** The process of turning a sentence into a list of numbers (a vector) so machine learning algorithms can calculate geometric distances between messages.
* **Why Not TF-IDF?**
  * **TF-IDF (Term Frequency - Inverse Document Frequency)** only counts literal word overlaps. If one log says `"Connection timeout"` and another says `"Socket unreachable"`, TF-IDF treats them as completely unrelated because the words are different.
* **Why We Use `sentence-transformers` (`all-MiniLM-L6-v2`)**:
  * It is a deep Transformer neural network trained on over 1 billion sentence pairs.
  * It maps the **meaning** of a log message into a **384-dimensional dense vector of floats**.
  * Logs with similar operational meanings naturally cluster close together in 384D space, allowing the ML models to detect anomalies based on semantics rather than exact keyword matches.
* **Performance Optimization**: Because 10,000 logs share only 422 templates, our vectorizer caches embeddings in RAM, processing 10,000 logs in **under 35 seconds** on a standard CPU.

### 4. What is a Threshold?
* Anomaly detectors output a continuous "anomaly score" (e.g. from `0.0` to `1.0`).
* The **threshold** is the cut-off boundary:
  * $\text{Score} < \text{Threshold} \implies$ **Normal** (pass quietly).
  * $\text{Score} \ge \text{Threshold} \implies$ **Anomaly** (trigger an alert).
* **Calibration**: In `src/detection/train.py`, we set thresholds at the **95th percentile** of the training distribution. This guarantees that 95% of routine logs pass without triggering false alarms.

### 5. What is Synthetic Fault Injection?
Reviewers will ask: *"How will you test this if your servers don't crash during the demo?"*  
We created a live generator in `src/ingestion/fault_injector.py` that emits normal web logs and injects 3 realistic failure bursts on demand:
* **Fault A (Memory Leak / Out-Of-Memory)**: Emits `java.lang.OutOfMemoryError: Java heap space` and spikes RAM to 95%+.
* **Fault B (Database Connection Pool Exhaustion)**: Emits `HikariPool connection timeout` + Gateway 504.
* **Fault C (Cascading HTTP 500 Error Burst)**: Emits `NullPointerException` and triggers downstream circuit breakers.
* Alongside logs, it samples physical hardware stats via Python's **`psutil`** library (`psutil.cpu_percent()`, `psutil.virtual_memory().percent`).

---

## 🤖 The Detection Models (Stage 1)

Member 2's active detection engine uses **ONLY** two complementary unsupervised detectors:

### 1. Gaussian Mixture Model (`GMMDetector`)
* **How it works**: Fits a diagonal-covariance Gaussian Mixture Model (`n_components=3`, with optional internal PCA dimensionality reduction) on normal training vectors.
* **Score**: Negative log-likelihood (`-score_samples`). Higher values indicate observations that fall in low-density regions of the normal log distribution.

### 2. Out-of-Vocabulary Detector (`OOVDetector`)
* **How it works**: Builds a vocabulary of known message tokens and sanitized event templates from normal training logs only.
* **Score**: Combines `unseen_token_ratio` and `unseen_template` (`0.5 * (unseen_token_ratio + float(unseen_template))`) to catch previously unseen log patterns and vocabulary drift.

### 3. Combined GMM + OOV Fusion
* Raw GMM and OOV scores are converted to `[0, 1]` empirical mid-rank percentiles using normal calibration-split reference scores (`_empirical_percentile`), then averaged with equal weight:
  $$\text{Hybrid Score} = \frac{\text{GMM Percentile} + \text{OOV Percentile}}{2}$$
* An event is flagged when $\text{Hybrid Score} \ge \text{threshold}$.

---

## 🔄 Standard Data Contracts (Interface Schemas)

All components communicate strictly via standardized Pydantic schemas in `src/schemas.py`:

### Contract A.1: Preprocessed Log Record (`Member 1` $\rightarrow$ `Member 2`)
```json
{
  "log_id": "log_0000000",
  "timestamp": "2026-10-06T09:00:00Z",
  "raw_text": "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-160899...",
  "source": "dfs.DataNode$DataXceiver",
  "embedding": [-0.0623, 0.0512, -0.0631, "... 384 floats ..."],
  "metrics": {
    "cpu_percent": 15.2,
    "memory_percent": 45.0
  }
}
```

### Contract A.2: Detection Result (`Member 2` $\rightarrow$ `Members 3 & 4`)
```json
{
  "log_id": "log_0000409",
  "anomaly_score": 0.4400,
  "is_anomaly": true,
  "threshold_used": 0.5263,
  "context_window": [
    "081109 203531 31 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: ... blk_-2444...",
    "081109 203531 31 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: ... blk_9069...",
    "081109 203531 31 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: ... blk_-1942...",
    "081109 203531 31 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: ... blk_4649...",
    "081109 203531 31 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: ... blk_1998..."
  ]
}
```

### Contract A.3: Incident Report (`Member 3` $\rightarrow$ `Member 4`)
```json
{
  "log_id": "log_0000409",
  "explanation": "DataNode failed to replicate block blk_-19428 due to connection reset by upstream peer.",
  "severity": "high",
  "recommended_actions": [
    "Check network connectivity between DataNode-1 and DataNode-2",
    "Restart dfs.DataNode daemon on host 10.251.31.5"
  ],
  "retrieved_context": []
}
```

### Contract A.4: Administrator Feedback (`Member 4` $\rightarrow$ `Member 2`)
```json
{
  "log_id": "log_0000409",
  "administrator_verdict": "confirmed",
  "timestamp": "2026-10-08T20:00:00Z"
}
```

---

## 📊 Current Project Status & Model Performance

Leakage-safe evaluation on **LogHub HDFS_v1** (`HDFS_v1/preprocessed/Event_occurrence_matrix.csv` with separate `anomaly_label.csv`, deterministic 60/20/20 fit/calibration/test split, 99th-percentile calibration on normal calibration blocks only):

```text
=====================================================================================
      GMM + OOV LOG ANOMALY DETECTION - LEAKAGE-SAFE EVALUATION
=====================================================================================
Thresholds were calibrated from normal calibration blocks only.
           precision  recall     f1  pr_auc  false_positives  false_negatives  threshold  inference_seconds  inference_ms_per_block
detector
GMM only      0.7811  1.0000 0.8771  0.9903              936                0  -115.7608             0.0568                  0.0005
OOV only      1.0000  0.2263 0.3691  0.2488                0             2584     0.0000             0.0325                  0.0003
GMM + OOV     0.7811  1.0000 0.8771  0.9905              936                0     0.7452             0.1188                  0.0010
=====================================================================================
```

### 🎓 Key Takeaways:
1. **Leakage-Safe Separation**: Model fitting and threshold calibration use normal blocks from the training/calibration partitions only; test labels are read only after all scores and thresholds are finalized.
2. **Complementary Signals**: GMM captures statistical deviations in event distributions (high recall and PR-AUC), while OOV flags strictly unseen templates/tokens with zero false positives on known patterns.
3. **The Value of Stage 2 (LLM Doctor)**: When an anomaly is flagged, the LLM reads the surrounding 5-log context window to filter out benign operational shifts and explain genuine incidents to administrators.

---

## 📁 Repository Structure

```text
Mini Project/
├── requirements.txt                   # Project Python dependencies
├── .gitignore                         # Excludes heavy caches and 1.5GB raw logs
├── README.md                          # Original project documentation & roadmap
├── PROJECT_EXPLANATION.md             # This comprehensive technical guide
├── demo.py                            # Standalone end-to-end detection demo
│
├── HDFS_v1/                           # Raw LogHub benchmark dataset
│   ├── HDFS.log                       # 1.5GB raw HDFS logs (~11 million lines)
│   └── preprocessed/                  # Benchmark block labels & occurrence matrices
│
├── data/
│   ├── raw/
│   │   ├── hdfs_sample.log            # Sampled 10,000 raw HDFS log lines
│   │   ├── hdfs_sample_labels.csv     # Matched BlockId -> Normal/Anomaly labels
│   │   └── synthetic_fault_stream.log # Output of live fault injector
│   └── processed/
│       ├── preprocessed_logs.jsonl    # Contract A.1 records with 384D embeddings
│       └── embeddings.npz             # (10000, 384) NumPy float32 matrix for fast ML loading
│
├── src/
│   ├── schemas.py                     # Pydantic data contracts (A.1 to A.4)
│   ├── ingestion/
│   │   ├── dataset_sampler.py         # Memory-efficient raw log sampler & label mapper
│   │   └── fault_injector.py          # Simulates live microservice logs & 3 fault types
│   ├── preprocessing/
│   │   ├── parser.py                  # Regex parser & template sanitizer (<BLOCK>, <IP>)
│   │   ├── vectorizer.py              # SentenceTransformer embedding generator with RAM cache
│   │   └── pipeline.py                # Preprocessing coordinator -> exports JSONL & NPZ
│   ├── detection/
│   │   ├── data_loader.py             # Optimized lazy loader for preprocessed records
│   │   ├── gmm.py                     # Gaussian Mixture Model (GMMDetector)
│   │   ├── oov.py                     # Out-of-Vocabulary detector (OOVDetector)
│   │   ├── hybrid_evaluation.py       # Leakage-safe GMM + OOV calibration & evaluation
│   │   ├── threshold.py               # Percentile-based cut-off selector
│   │   ├── train.py                   # GMM + OOV trainer & threshold calibrator
│   │   ├── infer.py                   # GMM + OOV anomaly scorer & context extractor (Contract A.2)
│   │   └── evaluate.py                # Quantitative evaluation runner
│   ├── models/
│   │   ├── config.json                # Calibrated GMM + OOV thresholds & references
│   │   ├── gmm.joblib                 # Serialized GMMDetector
│   │   └── oov.joblib                 # Serialized OOVDetector
│   ├── llm/                           # Phase 2: LLM context reasoning & prompts [Member 3]
│   └── dashboard/                     # Phase 2: Streamlit web interface [Member 4]
│
└── tests/
    ├── conftest.py                    # Pytest path configuration
    ├── test_member1_pipeline.py       # Automated tests for ingestion & preprocessing
    └── test_member2_detection.py      # Automated tests for detection & contract compliance
```

---

## 🚀 Step-by-Step Setup & How to Run Everything

### 1. Environment Setup
```bash
# Clone the repository
git clone <repo-url>
cd "Mini Project"

# Install all dependencies
pip install -r requirements.txt
```

### 2. Run Automated Test Suite (All 8 Tests Passing)
```bash
pytest -v
```

### 3. Run the Live Anomaly Detection Demo
```bash
python demo.py
```
* Analyzes logs in **0.3 seconds**.
* Displays the anomaly count, anomaly rate (8.40%), and prints top anomalous events with full 5-line context windows (`>>` indicating the anomaly).

### 4. Run Quantitative Model Performance Evaluation
```bash
python -m src.detection.evaluate
```
* Computes Precision, Recall, F1-Score, Accuracy, and Confusion Matrices across all models against ground-truth benchmark labels.

### 5. Run Live Fault Injection Showcase (Great for Viva Demo)
```bash
# Inject Fault A (Memory Leak / OOM) at event #10
python -m src.ingestion.fault_injector --fault A --count 20 --fault-at 10 --interval 0.3

# Inject Fault B (Database Connection Pool Exhaustion)
python -m src.ingestion.fault_injector --fault B --count 20 --fault-at 10 --interval 0.3

# Inject Fault C (Cascading HTTP 500 Error Burst)
python -m src.ingestion.fault_injector --fault C --count 20 --fault-at 10 --interval 0.3
```

### 6. Re-sample or Re-run Data Preprocessing
```bash
# Sample 10,000 raw lines
python -m src.ingestion.dataset_sampler --lines 10000

# Run parser and vectorizer pipeline
python -m src.preprocessing.pipeline

# Retrain models and calibrate thresholds
python -m src.detection.train
```

---

## 🎯 Full System Integration & Phase Completion

All modules across all 4 team roles are completely implemented, integrated, and verified:
* **Member 1 (Data & Preprocessing — Abhilash)**: Drain3 log parsing, 384D embedding vectorizer, HDFS dataset pipeline, and synthetic fault injector (`src/preprocessing`, `src/ingestion`).
* **Member 2 (ML Detection — Shrikrishna / Chandan)**: Gaussian Mixture Model (`GMMDetector`), Out-of-Vocabulary (`OOVDetector`), empirical percentile calibration, and equal-weight score fusion (`src/detection`, `src/models`).
* **Member 3 (LLM & Remediation — Deepak)**: Structured prompt engineering, Groq cloud LLM integration (`openai/gpt-oss-20b`), offline SRE heuristic fallback, and incident diagnosis (`src/llm`).
* **Member 4 (Dashboard & Integration — Vishnu)**: Streamlit interactive UI, real-time autonomous observer, live CPU/RAM telemetry, active benchmark queue, and closed-loop feedback threshold adaptation (`src/dashboard`).

### Automated Test Suite Status:
```bash
pytest -v
```
**17 / 17 tests PASSED** across all pipeline modules (`test_member1_pipeline.py`, `test_member2_detection.py`, `test_member3_llm.py`, `test_member4_dashboard.py`).

### Launching the Dashboard:
```bash
streamlit run src/dashboard/app.py
```
