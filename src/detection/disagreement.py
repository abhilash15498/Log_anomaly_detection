"""Disagreement-aware scoring between calibrated GMM and OOV detectors."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.detection.hybrid_evaluation import _calibrate_upper_threshold, fuse_calibrated_scores


@dataclass(frozen=True)
class DisagreementOutput:
    """Container preserving GMM, OOV, fused, disagreement, and priority scores."""

    gmm_scores: np.ndarray
    oov_scores: np.ndarray
    fused_scores: np.ndarray
    disagreement: np.ndarray
    uncertainty_threshold: float
    uncertainty_flags: np.ndarray
    priority_scores: np.ndarray


def _validate_unit_scores(scores, name: str) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    if ((arr < 0.0) | (arr > 1.0)).any():
        raise ValueError(f"{name} must be within [0, 1]")
    return arr


def compute_disagreement(gmm_scores, oov_scores) -> np.ndarray:
    """Compute per-sample disagreement D_i = |G_i - O_i| for scores in [0, 1]."""
    g = _validate_unit_scores(gmm_scores, "gmm_scores")
    o = _validate_unit_scores(oov_scores, "oov_scores")
    if g.shape != o.shape:
        raise ValueError("gmm_scores and oov_scores must have matching shapes")
    return np.abs(g - o)


def calibrate_disagreement_threshold(
    cal_gmm_scores,
    cal_oov_scores,
    percentile: float = 95.0,
) -> float:
    """Calibrate uncertainty threshold from normal calibration scores only."""
    cal_disagreement = compute_disagreement(cal_gmm_scores, cal_oov_scores)
    return _calibrate_upper_threshold(cal_disagreement, percentile)


def compute_priority_scores(
    gmm_scores,
    oov_scores,
    disagreement_weight: float = 0.25,
) -> np.ndarray:
    """Combine equal-weight fusion with disagreement for uncertainty-aware ranking.

    P_i = clip((G_i + O_i) / 2 + disagreement_weight * |G_i - O_i|, 0, 1).
    When disagreement_weight == 0, this reduces to equal-weight score fusion.
    When disagreement_weight == 0.5, this equals max(G_i, O_i).
    """
    if not np.isfinite(disagreement_weight) or not (0.0 <= disagreement_weight <= 0.5):
        raise ValueError("disagreement_weight must be in [0.0, 0.5]")
    g = _validate_unit_scores(gmm_scores, "gmm_scores")
    o = _validate_unit_scores(oov_scores, "oov_scores")
    fused = fuse_calibrated_scores(g, o)
    disagreement = np.abs(g - o)
    return np.clip(fused + float(disagreement_weight) * disagreement, 0.0, 1.0)


def evaluate_disagreement(
    gmm_scores,
    oov_scores,
    *,
    uncertainty_threshold: float,
    disagreement_weight: float = 0.25,
) -> DisagreementOutput:
    """Compute disagreement, uncertainty flags, and priority scores while preserving inputs."""
    g = _validate_unit_scores(gmm_scores, "gmm_scores")
    o = _validate_unit_scores(oov_scores, "oov_scores")
    if not np.isfinite(uncertainty_threshold) or uncertainty_threshold < 0.0:
        raise ValueError("uncertainty_threshold must be a finite non-negative number")

    fused = fuse_calibrated_scores(g, o)
    disagreement = np.abs(g - o)
    uncertainty_flags = disagreement >= float(uncertainty_threshold)
    priority_scores = compute_priority_scores(g, o, disagreement_weight=disagreement_weight)

    return DisagreementOutput(
        gmm_scores=g,
        oov_scores=o,
        fused_scores=fused,
        disagreement=disagreement,
        uncertainty_threshold=float(uncertainty_threshold),
        uncertainty_flags=uncertainty_flags,
        priority_scores=priority_scores,
    )
