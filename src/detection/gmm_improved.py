"""Improved GMM anomaly detector with validation-based model selection and scaling."""

import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class GMMConfigCandidate:
    n_components: int
    covariance_type: str
    reg_covar: float
    use_scaler: bool
    pca_components: Optional[int]


class ImprovedGMMDetector:
    """GMM detector supporting scaling, covariance selection, regularization, and PCA."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        n_components: int = 3,
        covariance_type: str = "diag",
        reg_covar: float = 1e-4,
        use_scaler: bool = True,
        pca_components: Optional[int] = None,
        random_state: int = 42,
        max_iter: int = 150,
    ):
        self.n_components = int(n_components)
        self.covariance_type = str(covariance_type)
        self.reg_covar = float(reg_covar)
        self.use_scaler = bool(use_scaler)
        self.pca_components = pca_components
        self.random_state = int(random_state)
        self.max_iter = int(max_iter)

        self._scaler: Optional[StandardScaler] = None
        self._pca: Optional[PCA] = None
        self._gmm: Optional[GaussianMixture] = None
        self.input_dim_: Optional[int] = None
        self.train_seconds_: float = 0.0

    def fit(self, X: np.ndarray) -> "ImprovedGMMDetector":
        values = np.asarray(X, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < self.n_components:
            raise ValueError("X must be 2D with at least n_components samples")

        t0 = time.perf_counter()
        cur = values
        scaler = None
        if self.use_scaler:
            scaler = StandardScaler()
            cur = scaler.fit_transform(cur)

        pca = None
        if self.pca_components is not None and self.pca_components < min(cur.shape[0], cur.shape[1]):
            pca = PCA(n_components=self.pca_components, random_state=self.random_state)
            cur = pca.fit_transform(cur)

        gmm = GaussianMixture(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            reg_covar=self.reg_covar,
            random_state=self.random_state,
            max_iter=self.max_iter,
            n_init=1,
        ).fit(cur)

        self._scaler = scaler
        self._pca = pca
        self._gmm = gmm
        self.input_dim_ = values.shape[1]
        self.train_seconds_ = time.perf_counter() - t0
        return self

    def _transform(self, X: np.ndarray) -> np.ndarray:
        if self._gmm is None:
            raise RuntimeError("ImprovedGMMDetector must be fitted before scoring")
        cur = np.asarray(X, dtype=np.float64)
        if cur.ndim == 1:
            cur = cur.reshape(1, -1)
        if self._scaler is not None:
            cur = self._scaler.transform(cur)
        if self._pca is not None:
            cur = self._pca.transform(cur)
        return cur

    def score_batch(self, X: np.ndarray) -> np.ndarray:
        """Return negative log-likelihood per row (higher = more anomalous)."""
        cur = self._transform(X)
        if cur.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        return -self._gmm.score_samples(cur)

    def mean_log_likelihood(self, X: np.ndarray) -> float:
        cur = self._transform(X)
        return float(self._gmm.score(cur))

    def save(self, path: Path) -> int:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, Path(path))
        return Path(path).stat().st_size

    @classmethod
    def load(cls, path: Path) -> "ImprovedGMMDetector":
        return joblib.load(Path(path))


def select_best_gmm(
    X_fit: np.ndarray,
    X_val_normal: np.ndarray,
    *,
    random_state: int = 42,
    max_select_samples: int = 25000,
) -> Tuple[ImprovedGMMDetector, Dict[str, object]]:
    """Select GMM hyperparameters using normal fit/validation log-likelihood only (no test labels)."""
    if len(X_fit) > max_select_samples:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X_fit), size=max_select_samples, replace=False)
        X_fit = X_fit[idx]
    if len(X_val_normal) > max_select_samples:
        rng = np.random.default_rng(random_state + 1)
        idx = rng.choice(len(X_val_normal), size=max_select_samples, replace=False)
        X_val_normal = X_val_normal[idx]

    n_samples, n_features = X_fit.shape
    cov_types = ["diag", "tied"]
    if n_features <= 64 and n_samples >= n_features * 5:
        cov_types.append("full")

    pca_options: List[Optional[int]] = [None]
    if n_features > 64 and n_samples > 128:
        pca_options.extend([32, 64])
    elif n_features > 32 and n_samples > 64:
        pca_options.extend([16, 32])
    elif n_features > 16 and n_samples > 32:
        pca_options.append(16)

    candidates: List[GMMConfigCandidate] = []
    for k in (1, 2, 3, 5, 8):
        if k > n_samples:
            continue
        for cov in cov_types:
            for reg in (1e-6, 1e-4, 1e-2):
                for use_scaler in (False, True):
                    for pca_dim in pca_options:
                        candidates.append(GMMConfigCandidate(k, cov, reg, use_scaler, pca_dim))

    best_model: Optional[ImprovedGMMDetector] = None
    best_score = -np.inf
    best_cfg: Dict[str, object] = {}

    for cand in candidates:
        try:
            model = ImprovedGMMDetector(
                n_components=cand.n_components,
                covariance_type=cand.covariance_type,
                reg_covar=cand.reg_covar,
                use_scaler=cand.use_scaler,
                pca_components=cand.pca_components,
                random_state=random_state,
            ).fit(X_fit)
            val_ll = model.mean_log_likelihood(X_val_normal)
            if np.isfinite(val_ll) and val_ll > best_score:
                best_score = val_ll
                best_model = model
                best_cfg = {
                    "n_components": cand.n_components,
                    "covariance_type": cand.covariance_type,
                    "reg_covar": cand.reg_covar,
                    "use_scaler": cand.use_scaler,
                    "pca_components": cand.pca_components,
                    "val_mean_log_likelihood": val_ll,
                }
        except Exception:
            continue

    if best_model is None:
        best_model = ImprovedGMMDetector(n_components=2, covariance_type="diag", reg_covar=1e-3, random_state=random_state).fit(X_fit)
        best_cfg = {"n_components": 2, "covariance_type": "diag", "reg_covar": 1e-3, "use_scaler": True, "pca_components": None}

    return best_model, best_cfg
