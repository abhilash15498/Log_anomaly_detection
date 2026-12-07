"""Label-free drift monitoring for consecutive GMM and OOV score windows."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import wasserstein_distance


@dataclass(frozen=True)
class WindowDriftReport:
    """Drift assessment for a single monitored window."""

    window_index: int
    gmm_wasserstein: float
    oov_wasserstein: float
    unseen_template_wasserstein: float
    gmm_mean_shift_z: float
    oov_mean_shift_z: float
    unseen_template_rate: float
    window_drifted: bool
    mean_shift_drifted: bool
    consecutive_drifted_windows: int
    sustained_drift: bool
    propose_adaptation: bool


class DriftMonitor:
    """Monitors consecutive windows of GMM, OOV, and unseen-template signals.

    Drift detection is strictly unsupervised (independent of anomaly labels) and
    requires ``persistence_windows`` consecutive shifted windows before declaring
    sustained drift or proposing adaptation, preventing isolated bursts from
    triggering model updates.
    """

    def __init__(
        self,
        ref_gmm_scores: Sequence[float],
        ref_oov_scores: Sequence[float],
        ref_unseen_template_flags: Optional[Sequence[float]] = None,
        *,
        gmm_wasserstein_threshold: Optional[float] = None,
        oov_wasserstein_threshold: Optional[float] = None,
        template_wasserstein_threshold: Optional[float] = None,
        mean_shift_z_threshold: float = 2.0,
        persistence_windows: int = 3,
    ):
        self.ref_gmm = np.asarray(ref_gmm_scores, dtype=np.float64)
        self.ref_oov = np.asarray(ref_oov_scores, dtype=np.float64)
        if self.ref_gmm.ndim != 1 or self.ref_gmm.size < 2:
            raise ValueError("ref_gmm_scores must be a 1D array with at least 2 samples")
        if self.ref_oov.ndim != 1 or self.ref_oov.size < 2:
            raise ValueError("ref_oov_scores must be a 1D array with at least 2 samples")
        if ref_unseen_template_flags is None:
            baseline_val = float(np.min(self.ref_oov))
            self.ref_tpl = (self.ref_oov > baseline_val).astype(np.float64)
        else:
            self.ref_tpl = np.asarray(ref_unseen_template_flags, dtype=np.float64)
            if self.ref_tpl.shape != self.ref_oov.shape:
                raise ValueError("ref_unseen_template_flags must match ref_oov_scores shape")

        if not np.isfinite(self.ref_gmm).all() or not np.isfinite(self.ref_oov).all() or not np.isfinite(self.ref_tpl).all():
            raise ValueError("Reference arrays must be finite")
        if persistence_windows < 1:
            raise ValueError("persistence_windows must be >= 1")

        self.persistence_windows = int(persistence_windows)
        self.mean_shift_z_threshold = float(mean_shift_z_threshold)

        # Calibrate default Wasserstein thresholds from reference split-half dispersion
        self.gmm_threshold = (
            float(gmm_wasserstein_threshold)
            if gmm_wasserstein_threshold is not None
            else self._default_wasserstein_threshold(self.ref_gmm, min_floor=0.05)
        )
        self.oov_threshold = (
            float(oov_wasserstein_threshold)
            if oov_wasserstein_threshold is not None
            else self._default_wasserstein_threshold(self.ref_oov, min_floor=0.02)
        )
        self.tpl_threshold = (
            float(template_wasserstein_threshold)
            if template_wasserstein_threshold is not None
            else self._default_wasserstein_threshold(self.ref_tpl, min_floor=0.02)
        )

        self.consecutive_drifted = 0
        self.window_count = 0
        self.history: List[WindowDriftReport] = []

    @staticmethod
    def _default_wasserstein_threshold(ref: np.ndarray, min_floor: float) -> float:
        # Compare 5 deterministic bootstrap-like slices against full reference
        n = len(ref)
        chunk = max(2, n // 5)
        dists = []
        for i in range(0, n - chunk + 1, chunk):
            dists.append(float(wasserstein_distance(ref, ref[i : i + chunk])))
        baseline = max(dists) if dists else 0.0
        return max(min_floor, baseline * 1.5)

    @staticmethod
    def _z_shift(ref: np.ndarray, win: np.ndarray) -> float:
        ref_std = float(np.std(ref))
        denom = ref_std / max(np.sqrt(len(win)), 1.0)
        return float(abs(np.mean(win) - np.mean(ref)) / max(denom, 1e-6))

    def reset(self) -> None:
        self.consecutive_drifted = 0
        self.window_count = 0
        self.history.clear()

    def update(
        self,
        gmm_window: Sequence[float],
        oov_window: Sequence[float],
        unseen_template_window: Optional[Sequence[float]] = None,
    ) -> WindowDriftReport:
        """Evaluate one incoming window and update sustained drift state."""
        g_win = np.asarray(gmm_window, dtype=np.float64)
        o_win = np.asarray(oov_window, dtype=np.float64)
        if g_win.ndim != 1 or g_win.size == 0 or o_win.shape != g_win.shape:
            raise ValueError("gmm_window and oov_window must be non-empty 1D arrays of matching length")
        if unseen_template_window is None:
            baseline_val = float(np.min(self.ref_oov))
            t_win = (o_win > baseline_val).astype(np.float64)
        else:
            t_win = np.asarray(unseen_template_window, dtype=np.float64)
            if t_win.shape != o_win.shape:
                raise ValueError("unseen_template_window must match oov_window shape")

        g_w = float(wasserstein_distance(self.ref_gmm, g_win))
        o_w = float(wasserstein_distance(self.ref_oov, o_win))
        t_w = float(wasserstein_distance(self.ref_tpl, t_win))

        g_z = self._z_shift(self.ref_gmm, g_win)
        o_z = self._z_shift(self.ref_oov, o_win)

        window_drifted = (
            (g_w > self.gmm_threshold)
            or (o_w > self.oov_threshold)
            or (t_w > self.tpl_threshold)
        )
        mean_shift_drifted = (g_z > self.mean_shift_z_threshold) or (o_z > self.mean_shift_z_threshold)

        if window_drifted:
            self.consecutive_drifted += 1
        else:
            self.consecutive_drifted = 0

        sustained = self.consecutive_drifted >= self.persistence_windows
        self.window_count += 1

        report = WindowDriftReport(
            window_index=self.window_count,
            gmm_wasserstein=g_w,
            oov_wasserstein=o_w,
            unseen_template_wasserstein=t_w,
            gmm_mean_shift_z=g_z,
            oov_mean_shift_z=o_z,
            unseen_template_rate=float(np.mean(t_win)),
            window_drifted=bool(window_drifted),
            mean_shift_drifted=bool(mean_shift_drifted),
            consecutive_drifted_windows=self.consecutive_drifted,
            sustained_drift=bool(sustained),
            propose_adaptation=bool(sustained),
        )
        self.history.append(report)
        return report

    def summary(self) -> Dict[str, object]:
        last = self.history[-1] if self.history else None
        return {
            "windows_observed": self.window_count,
            "consecutive_drifted_windows": self.consecutive_drifted,
            "sustained_drift": last.sustained_drift if last else False,
            "propose_adaptation": last.propose_adaptation if last else False,
            "drifted_windows_total": sum(1 for r in self.history if r.window_drifted),
            "mean_shift_windows_total": sum(1 for r in self.history if r.mean_shift_drifted),
        }
