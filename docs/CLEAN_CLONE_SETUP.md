# Clean-Clone Setup & Reproducibility Guide

Because `models/` is excluded by `.gitignore`, a clean clone must regenerate the target-domain microservice models before launching the live dashboard.

## 1. Environment Setup

```bash
git clone https://github.com/abhilash15498/Log_anomaly_detection.git
cd Log_anomaly_detection
git checkout research/budget-drift-gmm-oov
pip install -r requirements.txt
```

## 2. Regenerate Target-Domain Microservice Models & Validation

```bash
python -m src.detection.target_domain_validation
```

This creates:
- `models/microservice/gmm.joblib`
- `models/microservice/oov.joblib`
- `models/microservice/config.json`
- `experiments/target_domain_validation/*.json` and `microservice_dataset.jsonl`

Existing HDFS benchmark models (`src/models/` and `models/HDFS/`) remain untouched.

## 3. Run Tests & Dashboard

```bash
# Optional: set GROQ_API_KEY for live LLM root-cause diagnosis
# PowerShell: $env:GROQ_API_KEY = "<your-key>"
pytest -v
streamlit run src/dashboard/app.py
```

Dashboard URL: `http://localhost:8501` (`Microservice Target-Domain` selected by default).
