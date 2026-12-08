"""Safe feedback-gated recalibration for GMM + OOV detectors with adaptation budget."""

import time
import tracemalloc
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.detection.coreset_replay import select_replay_indices
from src.detection.gmm import GMMDetector
from src.detection.hybrid_evaluation import (
    _calibrate_upper_threshold,
    _empirical_percentile,
    _event_novelty,
    fuse_calibrated_scores,
)
from src.detection.oov import OOVDetector


@dataclass(frozen=True)
class AdaptationBudget:
    """Resource and frequency constraints for safe continual adaptation."""

    max_updates: int = 5
    max_verified_samples_per_update: int = 200
    max_cpu_seconds_per_update: float = 10.0
    max_memory_mb: float = 256.0
    min_windows_between_updates: int = 3
    max_historical_samples: int = 4000


@dataclass(frozen=True)
class AdaptationOutcome:
    """Result of an attempted drift-proposed adaptation."""

    status: str  # "accepted", "rejected", "unavailable", "not_proposed", "budget_blocked"
    accepted: bool
    reason: str
    verified_buffer_size: int
    protected_fpr_before: Optional[float] = None
    protected_fpr_after: Optional[float] = None
    cpu_seconds: float = 0.0
    peak_memory_mb: float = 0.0
    verified_samples_used: int = 0


class SafeAdaptationController:
    """Guarded recalibration controller with separate calibration, budget, safety checks, and rollback."""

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
        calibration_normal_features: Optional[np.ndarray] = None,
        calibration_normal_templates: Optional[Sequence[str]] = None,
        min_verified_samples: int = 50,
        max_protected_fpr: float = 0.05,
        calibration_percentile: float = 99.0,
        budget: Optional[AdaptationBudget] = None,
        replay_strategy: str = "tail_slicing",
    ):
        self.active_gmm = initial_gmm
        self.active_oov = initial_oov
        self.active_config = deepcopy(initial_config)

        self.base_normal_features = np.asarray(base_normal_features, dtype=np.float64)
        self.base_normal_templates = list(base_normal_templates)

        prot_f = np.asarray(protected_normal_features, dtype=np.float64)
        prot_t = list(protected_normal_templates)
        if prot_f.shape[0] == 0:
            raise ValueError("protected_normal_features must be non-empty")
        if len(prot_t) != prot_f.shape[0]:
            raise ValueError("protected_normal_templates must match protected_normal_features rows")

        # Separate candidate threshold calibration from protected-FPR evaluation
        if calibration_normal_features is not None and calibration_normal_templates is not None:
            self.calibration_normal_features = np.asarray(calibration_normal_features, dtype=np.float64)
            self.calibration_normal_templates = list(calibration_normal_templates)
            self.protected_normal_features = prot_f
            self.protected_normal_templates = prot_t
        else:
            self.calibration_normal_features = self.base_normal_features
            self.calibration_normal_templates = self.base_normal_templates
            self.protected_normal_features = prot_f
            self.protected_normal_templates = prot_t

        self.min_verified_samples = int(min_verified_samples)
        self.max_protected_fpr = float(max_protected_fpr)
        self.calibration_percentile = float(calibration_percentile)
        self.budget = budget or AdaptationBudget()
        self.replay_strategy = str(replay_strategy)

        self._verified_features: List[np.ndarray] = []
        self._verified_templates: List[str] = []
        self._rollback_stack: List[Tuple[GMMDetector, OOVDetector, Dict[str, Any], np.ndarray, List[str]]] = []
        self.audit_log: List[AdaptationOutcome] = []
        self.accepted_updates_count: int = 0
        self.rejected_updates_count: int = 0
        self.rollback_count: int = 0
        self._windows_since_last_update: int = self.budget.min_windows_between_updates

    @property
    def verified_buffer_size(self) -> int:
        return len(self._verified_features)

    def step_window(self) -> None:
        self._windows_since_last_update += 1

    def add_verified_feedback(
        self,
        features: np.ndarray,
        templates: Sequence[str],
        verified_normal_mask: Sequence[bool],
    ) -> int:
        """Add ONLY explicitly verified-normal feedback to the adaptation buffer."""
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
            return AdaptationOutcome(
                status="not_proposed",
                accepted=False,
                reason="drift_not_sustained",
                verified_buffer_size=self.verified_buffer_size,
            )

        if self.accepted_updates_count >= self.budget.max_updates:
            outcome = AdaptationOutcome(
                status="budget_blocked",
                accepted=False,
                reason=f"max_updates_reached ({self.accepted_updates_count}/{self.budget.max_updates})",
                verified_buffer_size=self.verified_buffer_size,
            )
            self.audit_log.append(outcome)
            return outcome

        if self._windows_since_last_update < self.budget.min_windows_between_updates:
            outcome = AdaptationOutcome(
                status="budget_blocked",
                accepted=False,
                reason=f"cooldown_active ({self._windows_since_last_update}/{self.budget.min_windows_between_updates})",
                verified_buffer_size=self.verified_buffer_size,
            )
            self.audit_log.append(outcome)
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

        # Enforce max verified samples per update & bounded historical retention
        n_use = min(self.verified_buffer_size, self.budget.max_verified_samples_per_update)
        buf_features = np.vstack(self._verified_features[-n_use:])
        buf_templates = self._verified_templates[-n_use:]

        max_hist = max(1, self.budget.max_historical_samples - n_use)
        if len(self.base_normal_features) <= max_hist:
            hist_f = self.base_normal_features
            hist_t = self.base_normal_templates
        else:
            sel_idx = select_replay_indices(
                [[t] for t in self.base_normal_templates],
                max_samples=max_hist,
                strategy=self.replay_strategy,
                seed=self.active_gmm.random_state,
            )
            hist_f = self.base_normal_features[sel_idx]
            hist_t = [self.base_normal_templates[i] for i in sel_idx]
        combined_features = np.vstack([hist_f, buf_features])
        combined_templates = hist_t + buf_templates

        tracemalloc.start()
        t0 = time.perf_counter()
        try:
            cand_gmm = GMMDetector(
                n_components=self.active_gmm.n_components,
                pca_components=self.active_gmm.pca_components,
                random_state=self.active_gmm.random_state,
                reg_covar=self.active_gmm.reg_covar,
            ).fit(combined_features)
            cand_oov = OOVDetector(lowercase=self.active_oov.lowercase).fit(combined_templates)

            # Calibrate candidate on SEPARATE calibration_normal_features (never protected_normal!)
            gmm_cal = cand_gmm.score_batch(self.calibration_normal_features)
            oov_cal = np.asarray(
                [_event_novelty(cand_oov, tpl) for tpl in self.calibration_normal_templates],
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
            cpu_s = time.perf_counter() - t0
            _, peak_b = tracemalloc.get_traced_memory()
            peak_mb = peak_b / (1024 * 1024)
        except Exception as exc:
            cpu_s = time.perf_counter() - t0
            _, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            self.rejected_updates_count += 1
            outcome = AdaptationOutcome(
                status="rejected",
                accepted=False,
                reason=f"candidate_fit_error: {exc}",
                verified_buffer_size=self.verified_buffer_size,
                protected_fpr_before=fpr_before,
                cpu_seconds=cpu_s,
                peak_memory_mb=peak_b / (1024 * 1024),
                verified_samples_used=n_use,
            )
            self.audit_log.append(outcome)
            return outcome
        tracemalloc.stop()

        if cpu_s > self.budget.max_cpu_seconds_per_update or peak_mb > self.budget.max_memory_mb:
            self.rejected_updates_count += 1
            outcome = AdaptationOutcome(
                status="rejected",
                accepted=False,
                reason=f"resource_budget_exceeded (cpu={cpu_s:.2f}s, mem={peak_mb:.1f}MB)",
                verified_buffer_size=self.verified_buffer_size,
                protected_fpr_before=fpr_before,
                protected_fpr_after=fpr_after,
                cpu_seconds=cpu_s,
                peak_memory_mb=peak_mb,
                verified_samples_used=n_use,
            )
            self.audit_log.append(outcome)
            return outcome

        if not np.isfinite(fpr_after) or fpr_after > self.max_protected_fpr:
            self.rejected_updates_count += 1
            outcome = AdaptationOutcome(
                status="rejected",
                accepted=False,
                reason=f"protected_fpr_exceeded ({fpr_after:.4f} > {self.max_protected_fpr:.4f})",
                verified_buffer_size=self.verified_buffer_size,
                protected_fpr_before=fpr_before,
                protected_fpr_after=fpr_after,
                cpu_seconds=cpu_s,
                peak_memory_mb=peak_mb,
                verified_samples_used=n_use,
            )
            self.audit_log.append(outcome)
            return outcome

        # Accept candidate and preserve previous state + base buffer for rollback
        self._rollback_stack.append(
            (
                self.active_gmm,
                self.active_oov,
                deepcopy(self.active_config),
                self.base_normal_features.copy(),
                list(self.base_normal_templates),
            )
        )
        self.active_gmm = cand_gmm
        self.active_oov = cand_oov
        self.active_config = cand_config
        self.base_normal_features = combined_features
        self.base_normal_templates = combined_templates
        self._verified_features.clear()
        self._verified_templates.clear()
        self.accepted_updates_count += 1
        self._windows_since_last_update = 0

        outcome = AdaptationOutcome(
            status="accepted",
            accepted=True,
            reason="candidate_passed_safety_validation",
            verified_buffer_size=0,
            protected_fpr_before=fpr_before,
            protected_fpr_after=fpr_after,
            cpu_seconds=cpu_s,
            peak_memory_mb=peak_mb,
            verified_samples_used=n_use,
        )
        self.audit_log.append(outcome)
        return outcome

    def rollback(self) -> bool:
        """Restore the previous model, thresholds, and base buffer if available."""
        if not self._rollback_stack:
            return False
        prev_gmm, prev_oov, prev_cfg, prev_f, prev_t = self._rollback_stack.pop()
        self.active_gmm = prev_gmm
        self.active_oov = prev_oov
        self.active_config = prev_cfg
        self.base_normal_features = prev_f
        self.base_normal_templates = prev_t
        self.rollback_count += 1
        return True
