"""Training entry point for the GMM + OOV anomaly detection pipeline."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .data_loader import load_preprocessed
from .gmm import GMMDetector
from .hybrid_evaluation import (
    _calibrate_upper_threshold,
    _empirical_percentile,
    _event_novelty,
    fuse_calibrated_scores,
)
from .oov import OOVDetector

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = MODEL_DIR / "config.json"
GMM_MODEL_PATH = MODEL_DIR / "gmm.joblib"
OOV_MODEL_PATH = MODEL_DIR / "oov.joblib"


def _save_config(config: dict, config_path: Path = CONFIG_PATH) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def _split_fit_calibration_indices(
    n_samples: int,
    fit_fraction: float = 0.75,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Deterministically split sample indices into fit and calibration subsets."""
    if n_samples < 6:
        raise ValueError(f"At least 6 samples are required for fit/calibration split; got {n_samples}")
    if not 0 < fit_fraction < 1:
        raise ValueError("fit_fraction must be strictly between 0 and 1")

    seed_text = str(seed)
    ordered = sorted(
        range(n_samples),
        key=lambda idx: hashlib.blake2b(
            f"{seed_text}:{idx}".encode("utf-8"), digest_size=8
        ).digest(),
    )
    fit_end = max(3, int(n_samples * fit_fraction))
    fit_end = min(fit_end, n_samples - 1)
    return ordered[:fit_end], ordered[fit_end:]


def train_gmm(
    embeddings: np.ndarray,
    *,
    n_components: int = 3,
    pca_components: Optional[int] = 32,
    seed: int = 42,
    save_path: Optional[Path] = GMM_MODEL_PATH,
) -> GMMDetector:
    """Fit a GMMDetector on normal/training embeddings and optionally persist it."""
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("embeddings must be a 2D array")
    effective_pca = pca_components
    if effective_pca is not None and (effective_pca >= arr.shape[1] or effective_pca >= arr.shape[0]):
        effective_pca = None

    detector = GMMDetector(
        n_components=n_components,
        pca_components=effective_pca,
        random_state=seed,
    ).fit(arr)
    if save_path is not None:
        detector.save(save_path)
    return detector


def train_oov(
    raw_logs: List[str],
    *,
    lowercase: bool = True,
    save_path: Optional[Path] = OOV_MODEL_PATH,
) -> OOVDetector:
    """Build vocabulary and templates with OOVDetector and optionally persist it."""
    detector = OOVDetector(lowercase=lowercase).fit(raw_logs)
    if save_path is not None:
        detector.save(save_path)
    return detector


def train_all(
    limit: Optional[int] = None,
    *,
    n_components: int = 3,
    pca_components: Optional[int] = 32,
    calibration_percentile: float = 95.0,
    fit_fraction: float = 0.75,
    seed: int = 42,
    model_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Train GMM and OOV detectors with separate fit and calibration splits."""
    if not 0 < calibration_percentile < 100:
        raise ValueError("calibration_percentile must be strictly between 0 and 100")

    target_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    gmm_path = target_dir / "gmm.joblib"
    oov_path = target_dir / "oov.joblib"
    cfg_path = target_dir / "config.json"

    df = load_preprocessed(limit=limit)
    if df.empty:
        raise ValueError("Preprocessed dataset is empty; cannot train GMM + OOV detectors")

    embeddings = np.stack(df["embedding"].values).astype(np.float64, copy=False)
    raw_texts = df["raw_text"].astype(str).tolist()

    fit_idx, cal_idx = _split_fit_calibration_indices(
        len(df), fit_fraction=fit_fraction, seed=seed
    )

    X_fit = embeddings[fit_idx]
    X_cal = embeddings[cal_idx]
    logs_fit = [raw_texts[i] for i in fit_idx]
    logs_cal = [raw_texts[i] for i in cal_idx]

    gmm = train_gmm(
        X_fit,
        n_components=n_components,
        pca_components=pca_components,
        seed=seed,
        save_path=gmm_path,
    )
    oov = train_oov(logs_fit, lowercase=True, save_path=oov_path)

    # Calibrate on the held-out calibration split (no test labels used)
    gmm_cal = gmm.score_batch(X_cal)
    oov_cal = np.asarray([_event_novelty(oov, text) for text in logs_cal], dtype=np.float64)

    gmm_ref = np.sort(gmm_cal)
    oov_ref = np.sort(oov_cal)
    gmm_cal_rank = _empirical_percentile(gmm_cal, gmm_ref)
    oov_cal_rank = _empirical_percentile(oov_cal, oov_ref)
    hybrid_cal = fuse_calibrated_scores(gmm_cal_rank, oov_cal_rank)

    gmm_thr = _calibrate_upper_threshold(gmm_cal, calibration_percentile)
    oov_thr = _calibrate_upper_threshold(oov_cal, calibration_percentile)
    hybrid_thr = _calibrate_upper_threshold(hybrid_cal, calibration_percentile)

    gmm_norm_thr = _calibrate_upper_threshold(gmm_cal_rank, calibration_percentile)
    oov_norm_thr = _calibrate_upper_threshold(oov_cal_rank, calibration_percentile)

    config = {
        "architecture": "gmm+oov",
        "detectors": ["gmm", "oov"],
        "thresholds": {
            "gmm": gmm_thr,
            "oov": oov_thr,
            "hybrid": hybrid_thr,
        },
        "norm_thresholds": {
            "gmm": gmm_norm_thr,
            "oov": oov_norm_thr,
            "hybrid": hybrid_thr,
        },
        "consensus_cutoff": hybrid_thr,
        "calibration_percentile": float(calibration_percentile),
        "fit_samples": len(fit_idx),
        "calibration_samples": len(cal_idx),
        "gmm_config": {
            "n_components": gmm.n_components,
            "pca_components": gmm.pca_components,
            "input_dim": gmm.input_dim_,
            "random_state": seed,
        },
        "oov_config": {
            "lowercase": oov.lowercase,
            "vocab_size": len(oov.vocabulary),
            "template_count": len(oov.known_templates),
        },
        "calibration_references": {
            "gmm": gmm_ref.tolist(),
            "oov": oov_ref.tolist(),
        },
    }
    _save_config(config, cfg_path)
    print(f"Training complete. GMM + OOV models and config saved to {target_dir}")
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GMM and OOV anomaly detection models")
    parser.add_argument("--limit", type=int, default=None, help="Load only first N rows for quick dev runs")
    parser.add_argument("--n-components", type=int, choices=(2, 3, 5), default=3)
    parser.add_argument("--pca-components", type=int, default=32)
    parser.add_argument("--calibration-percentile", type=float, default=95.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_all(
        limit=args.limit,
        n_components=args.n_components,
        pca_components=args.pca_components,
        calibration_percentile=args.calibration_percentile,
        seed=args.seed,
    )
