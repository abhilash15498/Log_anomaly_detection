import numpy as np
import pytest

from src.detection.gmm import GMMDetector


def make_normal_data(seed=7, n=300):
    rng = np.random.default_rng(seed)
    left = rng.normal(loc=(-2.0, 0.0), scale=(0.45, 0.6), size=(n // 2, 2))
    right = rng.normal(loc=(2.0, 0.0), scale=(0.45, 0.6), size=(n - n // 2, 2))
    return np.vstack((left, right))


def test_normal_observations_score_lower_than_unusual_observations():
    normal = make_normal_data()
    detector = GMMDetector(n_components=2).fit(normal)
    ordinary = detector.score_one(np.array([-2.0, 0.0]))
    unusual = detector.score_one(np.array([12.0, 12.0]))
    assert np.isfinite(ordinary)
    assert np.isfinite(unusual)
    assert unusual > ordinary


def test_score_batch_matches_individual_scores():
    detector = GMMDetector(n_components=2).fit(make_normal_data())
    batch = np.array([[-2.0, 0.0], [2.0, 0.0]])
    scores = detector.score_batch(batch)
    assert scores.shape == (2,)
    np.testing.assert_allclose(scores, [detector.score_one(row) for row in batch])


def test_invalid_dimensions_and_sample_counts_are_rejected():
    with pytest.raises(ValueError, match="2D matrix"):
        GMMDetector(n_components=2).fit([1.0, 2.0])
    detector = GMMDetector(n_components=2).fit(make_normal_data())
    with pytest.raises(ValueError, match="expected 2"):
        detector.score_one([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="At least 3"):
        GMMDetector(n_components=3).fit([[0.0], [1.0]])


def test_unfitted_model_rejects_scoring_and_saving(tmp_path):
    detector = GMMDetector(n_components=2)
    with pytest.raises(RuntimeError, match="fitted or loaded"):
        detector.score_one([0.0, 1.0])
    with pytest.raises(RuntimeError, match="fitted or loaded"):
        detector.save(tmp_path / "not-fitted.joblib")


def test_save_load_preserves_pca_pipeline_scores(tmp_path):
    rng = np.random.default_rng(12)
    normal = rng.normal(size=(100, 32))
    detector = GMMDetector(n_components=3, pca_components=16).fit(normal)
    sample = normal[:5]
    expected = detector.score_batch(sample)
    path = tmp_path / "gmm.joblib"
    detector.save(path)
    restored = GMMDetector.load(path)
    np.testing.assert_allclose(restored.score_batch(sample), expected)
    assert restored.pca_components == 16


def test_inference_does_not_retrain(monkeypatch):
    detector = GMMDetector(n_components=2).fit(make_normal_data())

    def fail_if_fit_is_called(*args, **kwargs):
        raise AssertionError("GMM fit must not run during inference")

    monkeypatch.setattr(detector._gmm, "fit", fail_if_fit_is_called)
    scores = detector.score_batch(make_normal_data(n=10))
    assert scores.shape == (10,)
