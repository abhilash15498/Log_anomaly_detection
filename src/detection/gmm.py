"""Density-based anomaly scoring with a diagonal-covariance GMM."""

from pathlib import Path
from typing import Optional, Union

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture


class GMMDetector:
    """Gaussian mixture anomaly detector for numerical log feature vectors.

    Fit this detector with normal training vectors only. It does not accept
    labels and never reads validation or test data. PCA is optional; for the
    project's 384-dimensional embeddings, compare 16 and 32 components on
    training data before choosing a production setting. Diagonal covariance
    keeps the mixture small and relatively inexpensive.
    """

    FORMAT_VERSION = 1
    SUPPORTED_COMPONENTS = (2, 3, 5)

    def __init__(
        self,
        n_components: int = 3,
        pca_components: Optional[int] = None,
        random_state: int = 42,
        reg_covar: float = 1e-6,
        n_init: int = 1,
        max_iter: int = 100,
    ):
        if isinstance(n_components, bool) or n_components not in self.SUPPORTED_COMPONENTS:
            raise ValueError(f"n_components must be one of {self.SUPPORTED_COMPONENTS}")
        if pca_components is not None and (
            isinstance(pca_components, bool)
            or not isinstance(pca_components, int)
            or pca_components <= 0
        ):
            raise ValueError("pca_components must be a positive integer or None")
        if not isinstance(n_init, int) or isinstance(n_init, bool) or n_init < 1:
            raise ValueError("n_init must be a positive integer")
        if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if not np.isfinite(reg_covar) or reg_covar <= 0:
            raise ValueError("reg_covar must be a positive finite number")

        self.n_components = int(n_components)
        self.pca_components = pca_components
        self.random_state = random_state
        self.reg_covar = float(reg_covar)
        self.n_init = n_init
        self.max_iter = max_iter
        self.input_dim_: Optional[int] = None
        self._pca: Optional[PCA] = None
        self._gmm: Optional[GaussianMixture] = None

    @staticmethod
    def _as_matrix(X, *, name: str, allow_vector: bool = False) -> np.ndarray:
        """Convert numeric input to a finite float64 matrix with helpful errors."""
        try:
            values = np.asarray(X, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain numeric feature values") from exc
        if allow_vector and values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2:
            raise ValueError(f"{name} must be a 2D matrix of shape (samples, features)")
        if values.shape[1] < 1:
            raise ValueError(f"{name} must contain at least one feature")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must contain only finite values")
        return values

    def fit(self, X) -> "GMMDetector":
        """Fit optional PCA and the GMM on normal training vectors."""
        values = self._as_matrix(X, name="X")
        n_samples, n_features = values.shape
        if n_samples < self.n_components:
            raise ValueError(
                f"At least {self.n_components} training samples are required; got {n_samples}"
            )
        if self.pca_components is not None:
            if self.pca_components > n_features:
                raise ValueError(
                    f"pca_components ({self.pca_components}) cannot exceed input dimension ({n_features})"
                )
            if self.pca_components > n_samples:
                raise ValueError(
                    f"pca_components ({self.pca_components}) cannot exceed sample count ({n_samples})"
                )

        # Build locally and commit only after successful fitting, so a failed
        # refit does not partially replace an already usable model.
        pca = None
        model_input = values
        if self.pca_components is not None:
            pca = PCA(n_components=self.pca_components, random_state=self.random_state)
            model_input = pca.fit_transform(values)

        gmm = GaussianMixture(
            n_components=self.n_components,
            covariance_type="diag",
            random_state=self.random_state,
            reg_covar=self.reg_covar,
            n_init=self.n_init,
            max_iter=self.max_iter,
        )
        try:
            gmm.fit(model_input)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"Could not fit Gaussian mixture: {exc}") from exc

        self.input_dim_ = n_features
        self._pca = pca
        self._gmm = gmm
        return self

    def _require_fitted(self) -> None:
        if self._gmm is None or self.input_dim_ is None:
            raise RuntimeError("GMMDetector must be fitted or loaded before scoring")

    def _transform_for_scoring(self, X, *, name: str, allow_vector: bool = False) -> np.ndarray:
        self._require_fitted()
        values = self._as_matrix(X, name=name, allow_vector=allow_vector)
        if values.shape[1] != self.input_dim_:
            raise ValueError(f"{name} has {values.shape[1]} features; expected {self.input_dim_}")
        return self._pca.transform(values) if self._pca is not None else values

    def score_one(self, X) -> float:
        """Return negative log-likelihood; larger scores mean more unusual."""
        values = self._transform_for_scoring(X, name="X", allow_vector=True)
        if values.shape[0] != 1:
            raise ValueError("score_one expects exactly one feature vector")
        return float(-self._gmm.score_samples(values)[0])

    def score_batch(self, X) -> np.ndarray:
        """Return one negative log-likelihood per row, without retraining."""
        values = self._transform_for_scoring(X, name="X")
        if values.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        return -self._gmm.score_samples(values)

    def save(self, path: Union[str, Path]) -> None:
        """Save the full fitted detector, including optional PCA, with joblib."""
        self._require_fitted()
        joblib.dump({
            "format_version": self.FORMAT_VERSION,
            "n_components": self.n_components,
            "pca_components": self.pca_components,
            "random_state": self.random_state,
            "reg_covar": self.reg_covar,
            "n_init": self.n_init,
            "max_iter": self.max_iter,
            "input_dim": self.input_dim_,
            "pca": self._pca,
            "gmm": self._gmm,
        }, Path(path))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "GMMDetector":
        """Restore a fitted detector without running fit again."""
        state = joblib.load(Path(path))
        if not isinstance(state, dict) or state.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("Unsupported or invalid GMM model file")
        detector = cls(
            n_components=state["n_components"],
            pca_components=state["pca_components"],
            random_state=state["random_state"],
            reg_covar=state["reg_covar"],
            n_init=state["n_init"],
            max_iter=state["max_iter"],
        )
        detector.input_dim_ = state["input_dim"]
        detector._pca = state["pca"]
        detector._gmm = state["gmm"]
        if detector.input_dim_ is None or detector._gmm is None:
            raise ValueError("Saved GMM model is missing fitted state")
        return detector
