"""
Quantitative Model Evaluation Script for the GMM + OOV Detection Pipeline.

Runs the leakage-safe HDFS evaluation (GMM only, OOV only, and GMM + OOV)
using ``src.detection.hybrid_evaluation`` by default, or evaluates the saved
GMM detector against an optional ``embeddings.npz`` file.
"""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.detection.gmm import GMMDetector
from src.detection.hybrid_evaluation import run_experiment
from src.detection.infer import GMM_MODEL_PATH, _load_config


def evaluate_npz(npz_path: Path) -> None:
    """Evaluate the saved GMM detector on an embeddings.npz archive."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"Embeddings archive not found at {npz_path}")

    data = np.load(npz_path)
    y_true = data["labels"]
    embeddings = data["embeddings"]

    cfg = _load_config()
    gmm = GMMDetector.load(GMM_MODEL_PATH)
    gmm_scores = gmm.score_batch(embeddings)
    gmm_pred = (gmm_scores > cfg["thresholds"]["gmm"]).astype(int)

    p = precision_score(y_true, gmm_pred, zero_division=0) * 100
    r = recall_score(y_true, gmm_pred, zero_division=0) * 100
    f1 = f1_score(y_true, gmm_pred, zero_division=0) * 100
    acc = accuracy_score(y_true, gmm_pred) * 100
    auc = roc_auc_score(y_true, gmm_scores) * 100 if len(np.unique(y_true)) == 2 else 0.0

    print("=" * 75)
    print("      GMM DETECTOR EVALUATION ON EMBEDDINGS ARCHIVE")
    print("=" * 75)
    print(f"Precision: {p:.2f}% | Recall: {r:.2f}% | F1: {f1:.2f}% | Accuracy: {acc:.2f}% | ROC-AUC: {auc:.2f}%")
    print("=" * 75)


def evaluate_models(
    npz_path: Optional[str] = None,
    *,
    n_components: int = 3,
    calibration_percentile: float = 99.0,
    seed: int = 42,
):
    """Evaluate GMM, OOV, and combined GMM + OOV detectors."""
    if npz_path is not None:
        return evaluate_npz(Path(npz_path))

    report = run_experiment(
        n_components=n_components,
        calibration_percentile=calibration_percentile,
        seed=seed,
    )
    print("=" * 85)
    print("      GMM + OOV LOG ANOMALY DETECTION - LEAKAGE-SAFE EVALUATION")
    print("=" * 85)
    print("Thresholds were calibrated from normal calibration blocks only.")
    print(report.to_string(float_format=lambda value: f"{value:.4f}"))
    print("=" * 85)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate GMM + OOV anomaly detection")
    parser.add_argument("--npz", type=str, default=None, help="Optional path to embeddings.npz")
    parser.add_argument("--components", type=int, choices=(2, 3, 5), default=3)
    parser.add_argument("--calibration-percentile", type=float, default=99.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate_models(
        npz_path=args.npz,
        n_components=args.components,
        calibration_percentile=args.calibration_percentile,
        seed=args.seed,
    )
