import numpy as np
import pytest

from src.detection.hybrid_evaluation import (
    _empirical_percentile,
    _event_novelty,
    _score_oov_counts,
    fuse_calibrated_scores,
    split_block_ids,
)
from src.detection.oov import OOVDetector


def test_score_fusion_uses_equal_weight_calibrated_percentiles():
    gmm_percentiles = np.array([0.2, 0.8, 1.0])
    oov_percentiles = np.array([0.6, 0.4, 1.0])
    np.testing.assert_allclose(
        fuse_calibrated_scores(gmm_percentiles, oov_percentiles),
        [0.4, 0.6, 1.0],
    )


def test_score_fusion_rejects_mismatched_or_out_of_range_scores():
    with pytest.raises(ValueError, match="matching shapes"):
        fuse_calibrated_scores(np.array([0.2]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fuse_calibrated_scores(np.array([1.2]), np.array([0.4]))


def test_empirical_percentiles_use_midrank_for_ties():
    np.testing.assert_allclose(
        _empirical_percentile(np.array([0.0, 1.0, 2.0]), np.array([1.0, 1.0, 1.0])),
        [0.5, 0.5, 0.5],
    )


def test_empirical_percentiles_constant_calibration_returns_half():
    np.testing.assert_allclose(
        _empirical_percentile(np.array([-5.0, 0.0, 5.0]), np.array([0.0])),
        [0.5, 0.5, 0.5],
    )


def test_empirical_percentiles_tied_non_constant_calibration_uses_midrank():
    # Sorted reference: [1.0, 1.0, 2.0, 3.0] (size 4)
    # Query 0.5 -> left=0, right=0 -> 0.0
    # Query 1.0 -> left=0, right=2 -> 2/8 = 0.25
    # Query 2.0 -> left=2, right=3 -> 5/8 = 0.625
    # Query 3.0 -> left=3, right=4 -> 7/8 = 0.875
    # Query 4.0 -> left=4, right=4 -> 1.0
    np.testing.assert_allclose(
        _empirical_percentile(
            np.array([0.5, 1.0, 2.0, 3.0, 4.0]),
            np.array([2.0, 1.0, 3.0, 1.0]),
        ),
        [0.0, 0.25, 0.625, 0.875, 1.0],
    )


def test_empirical_percentiles_handle_empty_and_invalid_inputs():
    empty = _empirical_percentile(np.array([]), np.array([1.0, 2.0]))
    assert empty.shape == (0,)

    with pytest.raises(ValueError, match="non-empty one-dimensional"):
        _empirical_percentile(np.array([1.0]), np.array([]))
    with pytest.raises(ValueError, match="non-empty one-dimensional"):
        _empirical_percentile(np.array([1.0]), np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="finite"):
        _empirical_percentile(np.array([np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="finite"):
        _empirical_percentile(np.array([1.0]), np.array([1.0, np.inf]))


def test_unseen_events_receive_higher_oov_block_score():
    normal_template = "Receiving block from data node"
    unseen_template = "Quantum failure during shuffle"
    detector = OOVDetector().fit([normal_template])
    novelty = np.array([
        _event_novelty(detector, normal_template),
        _event_novelty(detector, unseen_template),
    ])
    assert novelty[1] > novelty[0]

    block_scores = _score_oov_counts(np.array([[2, 3], [5, 0]]), novelty)
    assert block_scores[0] > block_scores[1]


def test_oov_count_scoring_handles_empty_blocks_and_invalid_inputs():
    scores = _score_oov_counts(np.array([[0, 0], [1, 0]]), np.array([0.2, 1.0]))
    np.testing.assert_allclose(scores, [0.0, 0.2])
    with pytest.raises(ValueError, match="2D"):
        _score_oov_counts(np.array([1, 2]), np.array([0.1, 0.2]))


def test_block_split_is_deterministic_and_label_independent():
    block_ids = [f"blk_{i}" for i in range(100)]
    split = split_block_ids(block_ids, seed=9)
    assert split == split_block_ids(block_ids, seed=9)
    fit_ids, calibration_ids, test_ids = map(set, split)
    assert not (fit_ids & calibration_ids or fit_ids & test_ids or calibration_ids & test_ids)
    assert fit_ids | calibration_ids | test_ids == set(block_ids)
