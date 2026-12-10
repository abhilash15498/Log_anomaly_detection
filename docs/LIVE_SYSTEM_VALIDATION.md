# Live System & LLM Validation Report

## 1. Real LLM (Groq) Validation Status

- **Environment check**: `GROQ_API_KEY` is **unset** and `.env` is absent in the execution environment.
- **Live Groq API test**: **Skipped** (`test_real_groq_api_or_explicit_skip` verifies `get_reasoner().is_connected is False` and skips live API assertion when `GROQ_API_KEY` is unset). No live API results were fabricated.
- **Graceful offline handling**: Verified in `test_llm_unavailable_handled_safely_without_fabrication` — anomaly alerts remain active with `diagnosis_status="diagnosis_unavailable"`.
- **Mocked online LLM & alert budget**: Verified in `test_llm_diagnosis_success_and_budget_enforcement` — mocked `diagnose_anomaly` returns root-cause explanation and remediation commands while `llm_budget_fraction` defers excess alerts (`budget_deferred`).

## 2. Sustained Live Stream & Dashboard Validation

- **Sustained stream**: Verified 600-event chronological stream (Healthy -> Fault A -> Recovery -> Fault B -> Recovery -> Fault C -> Recovery) via `python -m src.detection.target_domain_validation`.
- **Dashboard verification**: `streamlit run src/dashboard/app.py --server.headless true --server.port 8501` returned `HTTP 200` on `http://localhost:8501` with `models/microservice` selected as the default live domain.
