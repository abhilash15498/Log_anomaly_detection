# Optimization Results Summary (Milestone 4)

Verified from [`experiments/milestone4/milestone4_results.json`](../experiments/milestone4/milestone4_results.json).

1. **Preserved Models**: `models/HDFS/gmm_best.joblib`, `models/HDFS/oov_best.joblib`, `models/BGL/gmm_best.joblib`, `models/BGL/oov_best.joblib`, and all `fusion_config.json` files were preserved untouched.
2. **Selected Models (`models/<DATASET>/selected/`)**:
   - **HDFS**: Validation selection picked **`gmm_only`** (`K=8, diag, reg=1e-6`), achieving **`F1 = 0.8891`**, **`PR-AUC = 0.9870`**, **`ROC-AUC = 0.9997`** (`TP=3340, FP=833, FN=0`).
   - **BGL**: Validation selection picked **`template_aware`** (`top_k=128, cal_pct=99.0`), achieving `val F1 = 0.5890` and `test F1 = 0.4163, PR-AUC = 0.4324`. Across the candidate family on BGL, `unseen_token_aware` achieved `F1 = 0.5058, PR-AUC = 0.4570, ROC-AUC = 0.8766`, and `weighted_g0.30_tok` achieved `PR-AUC = 0.5625, ROC-AUC = 0.9490`.
3. **Training Volume**: Full `4.75M`-line training on BGL (`7,954` normal windows) lifted `unseen_token_aware` PR-AUC from `0.3544` (`100k` lines) to **`0.5429 ± 0.0406`** (`F1 = 0.4808 ± 0.0186`), while HDFS saturated at `10k–50k` normal blocks (`PR-AUC ~0.97–0.99`).
