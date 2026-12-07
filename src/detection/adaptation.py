"""Safe feedback-gated recalibration for GMM + OOV detectors."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.detection.gmm import GMMDetector
from src.detection.hybrid_evaluation import (
    _calibrate_upper_threshold,
    _empirical_percentile,
    _event_novelty,
    fuse_calibrated_scores,
)
from src.detection.oov import OOVDetector


@dataclass(frozen=True)
class AdaptationOutcome:
    """Result of an attempted drift-proposed adaptation."""

    status: str  # "accepted", "rejected", "unavailable", "not_proposed"
    accepted: bool
    reason: str
    verified_buffer_size: int
    protected_fpr_before: Optional[float] = None
    protected_fpr_after: Optional[float] = None


class SafeAdaptationController:
    """Guarded recalibration controller with verification buffer, safety checks, and rollback."""

    def __init__(
        self,
        initial_gmm: GMMDetector,
        initial_oov: OOVDetector,
        initial_config: Dict[str, Any],
        *,
        base_normal_features: np.ndarray,
        base_normal_templates: Sequence[str],
        protected_normal_features: np.ndarray,
        protected_normal_templates: Sequence[str],
        min_verified_samples: int = 50,
        max_protected_fpr: float = 0.05,
        calibration_percentile: float = 99.0,
    ):
        self.active_gmm = initial_gmm
        self.active_oov = initial_oov
        self.active_config = deepcopy(initial_config)

        self.base_normal_features = np.asarray(base_normal_features, dtype=np.float64)
        self.base_normal_templates = list(base_normal_templates)
        self.protected_normal_features = np.asarray(protected_normal_features, dtype=np.float64)
        self.protected_normal_templates = list(protected_normal_templates)

        if self.protected_normal_features.shape[0] == 0:
            raise ValueError("protected_normal_features must be non-empty")
        if len(self.protected_normal_templates) != self.protected_normal_features.shape[0]:
            raise ValueError("protected_normal_templates must match protected_normal_features rows")

        self.min_verified_samples = int(min_verified_samples)
        self.max_protected_fpr = float(max_protected_fpr)
        self.calibration_percentile = float(calibration_percentile)

        self._verified_features: List[np.ndarray] = []
        self._verified_templates: List[str] = []
        self._rollback_stack: List[Tuple[GMMDetector, OOVDetector, Dict[str, Any]]] = []
        self.audit_log: List[AdaptationOutcome] = []

    @property
    def verified_buffer_size(self) -> int:
        return len(self._verified_features)

    def add_verified_feedback(
        self,
        features: np.ndarray,
        templates: Sequence[str],
        verified_normal_mask: Sequence[bool],
    ) -> int:
        """Add ONLY explicitly verified-normal feedback to the adaptation buffer.

        Unreviewed predictions or confirmed anomalies are never added.
        """
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != len(templates) or arr.shape[0] != len(verified_normal_mask):
            raise ValueError("features, templates, and verified_normal_mask lengths must match")

        added = 0
        for row, tpl, is_verified_normal in zip(arr, templates, verified_normal_mask):
            if bool(is_verified_normal) and np.isfinite(row).all():
                self._verified_features.append(row.copy())
                self._verified_templates.append(str(tpl))
                added += 1
        return added

    def _evaluate_protected_fpr(
        self,
        gmm: GMMDetector,
        oov: OOVDetector,
        config: Dict[str, Any],
    ) -> float:
        gmm_raw = gmm.score_batch(self.protected_normal_features)
        oov_raw = np.asarray(
            [_event_novelty(oov, tpl) for tpl in self.protected_normal_templates],
            dtype=np.float64,
        )
        refs = config["calibration_references"]
        gmm_rank = _empirical_percentile(gmm_raw, np.asarray(refs["gmm"], dtype=np.float64))
        oov_rank = _empirical_percentile(oov_raw, np.asarray(refs["oov"], dtype=np.float64))
        hybrid = fuse_calibrated_scores(gmm_rank, oov_rank)
        thr = float(config["thresholds"]["hybrid"])
        return float(np.mean(hybrid > thr))

    def propose_recalibration(self, *, drift_proposed: bool) -> AdaptationOutcome:
        """Attempt guarded recalibration when proposed by drift monitoring."""
        if not drift_proposed:
            outcome = AdaptationOutcome(
                status="not_proposed",
                accepted=False,
                reason="drift_not_sustained",
                verified_buffer_size=self.verified_buffer_size,
            )
            return outcome

        if self.verified_buffer_size < self.min_verified_samples:
            outcome = AdaptationOutcome(
                status="unavailable",
                accepted=False,
                reason=f"insufficient_verified_feedback ({self.verified_buffer_size}/{self.min_verified_samples})",
                verified_buffer_size=self.verified_buffer_size,
            )
            self.audit_log.append(outcome)
            return outcome

        fpr_before = self._evaluate_protected_fpr(
            self.active_gmm, self.active_oov, self.active_config
        )

        # Fit candidate models separately on base normal + verified-normal buffer
        buf_features = np.vstack(self._verified_features)
        combined_features = np.vstack([self.base_normal_features, buf_features])
        combined_templates = self.base_normal_templates + self._verified_templates

        try:
            cand_gmm = GMMDetector(
                n_components=self.active_gmm.n_components,
                pca_components=self.active_gmm.pca_components,
                random_state=self.active_gmm.random_state,
                reg_covar=self.active_gmm.reg_covar,
            ).fit(combined_features)
            cand_oov = OOVDetector(lowercase=self.active_oov.lowercase).fit(combined_templates)

            # Calibrate candidate on protected normal validation reference
            gmm_cal = cand_gmm.score_batch(self.protected_normal_features)
            oov_cal = np.asarray(
                [_event_novelty(cand_oov, tpl) for tpl in self.protected_normal_templates],
                dtype=np.float64,
            )
            gmm_ref = np.sort(gmm_cal)
            oov_ref = np.sort(oov_cal)
            gmm_rank = _empirical_percentile(gmm_cal, gmm_ref)
            oov_rank = _empirical_percentile(oov_cal, oov_ref)
            hybrid_cal = fuse_calibrated_scores(gmm_rank, oov_rank)

            cand_config = deepcopy(self.active_config)
            cand_config["thresholds"] = {
                "gmm": _calibrate_upper_threshold(gmm_cal, self.calibration_percentile),
                "oov": _calibrate_upper_threshold(oov_cal, self.calibration_percentile),
                "hybrid": _calibrate_upper_threshold(hybrid_cal, self.calibration_percentile),
            }
            cand_config["calibration_references"] = {
                "gmm": gmm_ref.tolist(),
                "oov": oov_ref.tolist(),
            }

            fpr_after = self._evaluate_protected_fpr(cand_gmm, cand_oov, cand_config)
        except Exception as exc:
            outcome = AdaptationOutcome(
                status="rejected",
                accepted=False,
                reason=f"candidate_fit_error: {exc}",
                verified_buffer_size=self.verified_buffer_size,
                protected_fpr_before=fpr_before,
            )
            self.audit_log.append(outcome)
            return outcome

        if not np.isfinite(fpr_after) or fpr_after > self.max_protected_fpr:
            outcome = AdaptationOutcome(
                status="rejected",
                accepted=False,
                reason=f"protected_fpr_exceeded ({fpr_after:.4f} > {self.max_protected_fpr:.4f})",
                verified_buffer_size=self.verified_buffer_size,
                protected_fpr_before=fpr_before,
                protected_fpr_after=fpr_after,
            )
            self.audit_log.append(outcome)
            return outcome

        # Accept candidate and preserve previous state for rollback
        self._rollback_stack.append(
            (self.active_gmm, self.active_oov, deepcopy(self.active_config))
        )
        self.active_gmm = cand_gmm
        self.active_oov = cand_oov
        self.active_config = cand_config
        self._verified_features.clear()
        self._verified_templates.clear()

        outcome = AdaptationOutcome(
            status="accepted",
            accepted=True,
            reason="candidate_passed_safety_validation",
            verified_buffer_size=0,
            protected_fpr_before=fpr_before,
            protected_fpr_after=fpr_after,
        )
        self.audit_log.append(outcome)
        return outcome

    def rollback(self) -> bool:
        """Restore the previous model and thresholds if available."""
        if not self._rollback_stack:
            return False
        prev_gmm, prev_oov, prev_cfg = self._rollback_stack.pop()
        self.active_gmm = prev_gmm
        self.active_oov = prev_oov
        self.active_config = prev_cfg
        return True
