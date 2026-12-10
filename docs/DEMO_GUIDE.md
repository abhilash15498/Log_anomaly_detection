# Live Demonstration Guide

## 1. Prerequisites & Environment

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional) Configure Groq LLM credentials in your shell (never commit API keys):
   ```powershell
   $env:GROQ_API_KEY = "your-api-key-here"
   ```
   If `GROQ_API_KEY` is unset, anomalies are still detected, persisted, and displayed with `diagnosis_status="diagnosis_unavailable"`.

## 2. Startup Command

Run from the repository root (`Log_anomaly_detection-main/Log_anomaly_detection-main`):

```bash
streamlit run src/dashboard/app.py
```

- **Dashboard URL**: `http://localhost:8501`

## 3. Fault-Injection Demonstration Steps

1. Open `http://localhost:8501` in your browser.
2. In **Tab 1 (`Live Log Monitor & Anomaly Detection`)**, select:
   - **Telemetry Stream Source**: `Live Production Cluster Stream (Real-Time Service Emitter)` (or `Tail Monitored Log File` pointing to `data/raw/live_stream.log` for incremental tailing).
   - **Inject Chaos / Fault Pattern**: Choose one of the three verified fault scenarios:
     - `A`: Memory Leak / Out of Memory
     - `B`: Database Connection Starvation
     - `C`: Cascading HTTP 500 Outage
3. Click **Start Real-Time Infrastructure Stream & Observer**.
4. Observe live GMM score, OOV score, combined hybrid score, threshold comparison, unseen templates/tokens, and persisted anomaly alert + root-cause diagnosis status.
5. Switch to **Tab 2 (`Drift, Adaptation & Incident Queue`)** to:
   - Inspect Wasserstein drift distance, sustained drift status, verified-normal buffer size, and adaptation budget (`accepted / max_updates`).
   - Inspect persisted incidents (which survive application restarts via `data/processed/incidents.jsonl`).
   - Submit administrator feedback (`Confirm Persisted Incident` vs `Dismiss as Normal` to populate the verified-normal buffer).
   - Trigger guarded adaptation or roll back to the previous model snapshot.
