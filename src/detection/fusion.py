"""Comparison of GMM + OOV fusion strategies using calibration-only parameters."""

from typing import Dict, Tuple

import numpy as np

from src.detection.disagreement import compute_priority_scores
from src.detection.hybrid_evaluation import _empirical_percentile, fuse_calibrated_scores
from src.detection.oov_improved import zero_variance_safe_percentile


def calibrate_and_fuse_all(
    gmm_cal: np.ndarray,
    oov_cal: np.ndarray,
    gmm_test: np.ndarray,
    oov_test: np.ndarray,
    *,
    weighted_gmm_weight: float = 0.7,
    disagreement_alpha: float = 0.25,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Produce (cal_scores, test_scores) for all 6 fusion methods without test labels.

    Methods:
    1. gmm_only: calibrated GMM score
    2. oov_only: zero-variance-safe calibrated OOV score
    3. existing_gmm_oov: original mid-rank empirical percentile equal-weight fusion
    4. corrected_gmm_oov: zero-variance-safe equal-weight fusion
    5. calibrated_weighted: w * G + (1 - w) * O (with zero-variance-safe OOV)
    6. disagreement_aware: clip(F + alpha * |G - O|, 0, 1) (with zero-variance-safe OOV)
    """
    g_ref = np.sort(np.asarray(gmm_cal, dtype=np.float64))
    o_ref = np.sort(np.asarray(oov_cal, dtype=np.float64))

    g_cal_pct = _empirical_percentile(gmm_cal, g_ref)
    g_test_pct = _empirical_percentile(gmm_test, g_ref)

    # Original OOV percentile (collapses to 0.5 when o_ref is constant)
    o_cal_legacy = _empirical_percentile(oov_cal, o_ref)
    o_test_legacy = _empirical_percentile(oov_test, o_ref)

    # Corrected zero-variance-safe OOV percentile
    o_cal_safe = zero_variance_safe_percentile(oov_cal, o_ref)
    o_test_safe = zero_variance_safe_percentile(oov_test, o_ref)

    existing_cal = fuse_calibrated_scores(g_cal_pct, o_cal_legacy)
    existing_test = fuse_calibrated_scores(g_test_pct, o_test_legacy)

    corrected_cal = fuse_calibrated_scores(g_cal_pct, o_cal_safe)
    corrected_test = fuse_calibrated_scores(g_test_pct, o_test_safe)

    w = float(weighted_gmm_weight)
    weighted_cal = np.clip(w * g_cal_pct + (1.0 - w) * o_cal_safe, 0.0, 1.0)
    weighted_test = np.clip(w * g_test_pct + (1.0 - w) * o_test_safe, 0.0, 1.0)

    dis_cal = compute_priority_scores(g_cal_pct, o_cal_safe, disagreement_weight=disagreement_alpha)
    dis_test = compute_priority_scores(g_test_pct, o_test_safe, disagreement_weight=disagreement_alpha)

    return {
        "1_gmm_only": (g_cal_pct, g_test_pct),
        "2_oov_only": (o_cal_safe, o_test_safe),
        "3_existing_gmm_oov": (existing_cal, existing_test),
        "4_corrected_gmm_oov": (corrected_cal, corrected_test),
        "5_calibrated_weighted": (weighted_cal, weighted_test),
        "6_disagreement_aware": (dis_cal, dis_test),
    }
