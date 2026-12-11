# Dashboard Performance Engineering (Phase 14)

## 1. Root Causes of Freezing & Slow Reloads
1. **Unbounded 180.76 MB `incidents.jsonl` Full-File Reads on Reruns:**
   - `data/processed/incidents.jsonl` grew to 138,592 records (180.76 MB).
   - `load_persisted_incidents()` previously ran in Tab 1 (top-level KPIs), Tab 2 (incident queue), Tab 3 (`_render_uploaded_audit_view`), and inside `process_log_file_in_batches()` (`4.225s` per full hydration + `764.4 MB` process RSS).
2. **Synchronous File Processing on Streamlit Main Thread:**
   - `process_log_file_in_batches` blocked Streamlit's main thread until all batches completed, preventing tab switching and UI updates.
3. **Synchronous Groq API Calls:**
   - Calling `diagnose_anomaly(...)` synchronously blocked the UI thread during incident inspection and batch completion.

## 2. Optimizations Implemented
- **Background File Job Manager (`BackgroundFileProcessor`):**
  - Single-worker (`max_workers=1`) thread-safe background processor with `job_id`, `cancel_event`, duplicate-job prevention, and `@st.fragment(run_every=0.5)` live progress polling.
- **Targeted Streaming Persistence:**
  - `load_incidents_for_batch(batch_id)` pre-filters raw JSON lines before `json.loads(...)` (`0.622s` vs `4.225s` full hydration, **6.8x faster**).
  - `get_incident_history_summary()` computes unique counts and batch IDs without hydrating 138,592 dataclasses (`2.813s` uncached, `0.000s` cached via `@st.cache_data`).
  - `_PERSISTENCE_LOCK` (`threading.Lock`) protects append-only writes.
- **Asynchronous Groq Queue (`AsyncDiagnosisManager`):**
  - Bounded `ThreadPoolExecutor(max_workers=2)` with `10.0s` timeout and explicit `pending`, `diagnosed_llm`, `budget_deferred`, and `diagnosis_unavailable` states.
- **Measured Performance:**
  - 10,000-line background job (`batch_size=1000`, `models/microservice`): **2.471s** (**4,047.6 logs/s**, **0.247 ms/log** average inference latency), **500 / 10,000** anomalies detected.
  - Process RSS memory: **764.4 MB** (measured via `psutil.Process().memory_info().rss`).
