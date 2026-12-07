"""Unit tests for ImprovedOOVDetector, ImprovedGMMDetector, fusion, and multi-dataset preprocessing."""

import numpy as np
import pytest

from src.detection.fusion import calibrate_and_fuse_all
from src.detection.gmm_improved import ImprovedGMMDetector
from src.detection.oov_improved import ImprovedOOVDetector, zero_variance_safe_percentile
from src.preprocessing.multi_dataset import build_count_matrix_from_fit_vocab, sanitize_message_to_template


def test_improved_oov_handles_zero_variance_ties_empty_and_novelty():
    fit_seqs = [
        ["svc:INFO Request <NUM> completed", "svc:INFO Request <NUM> completed", "svc:INFO Cache hit"],
        ["svc:INFO Request <NUM> completed", "svc:INFO Cache hit", "svc:INFO Request <NUM> completed"],
    ]
    oov = ImprovedOOVDetector().fit(fit_seqs)

    # Empty sequence is safe
    empty_res = oov.score_sequence([])
    assert empty_res["score"] == 0.0

    # Unseen template & unseen token score higher than known sequence
    known_res = oov.score_sequence(["svc:INFO Request <NUM> completed", "svc:INFO Cache hit"])
    unseen_res = oov.score_sequence(["svc:ERROR QuantumPanic <HEX>", "svc:ERROR UnknownFault"])
    assert unseen_res["unseen_template_ratio"] == 1.0
    assert unseen_res["unseen_token_ratio"] > 0.0
    assert unseen_res["unseen_bigram_ratio"] == 1.0
    assert unseen_res["score"] > known_res["score"]

    # Rare template (seen once) has higher rarity than frequent template (seen 3 times)
    rare_res = oov.score_sequence(["svc:INFO Cache hit"])
    freq_res = oov.score_sequence(["svc:INFO Request <NUM> completed"])
    assert rare_res["rare_template_score"] >= freq_res["rare_template_score"]


def test_zero_variance_safe_percentile_preserves_signal():
    ref_const = np.array([0.0, 0.0, 0.0, 0.0])
    vals = np.array([0.0, 0.05, 0.2, 0.8])
    calibrated = zero_variance_safe_percentile(vals, ref_const)
    assert calibrated[0] == 0.0
    assert 0.0 < calibrated[1] < calibrated[2] < calibrated[3] < 1.0

    # Non-constant reference uses mid-rank empirical percentile with ties
    ref_var = np.array([0.1, 0.1, 0.5, 0.9])
    cal_var = zero_variance_safe_percentile(np.array([0.1, 0.9]), ref_var)
    np.testing.assert_allclose(cal_var, [0.25, 0.875])


def test_improved_gmm_and_fusion_methods():
    rng = np.random.default_rng(42)
    X_fit = rng.normal(loc=0.0, scale=0.4, size=(50, 6))
    X_cal = rng.normal(loc=0.0, scale=0.4, size=(20, 6))
    X_test = np.vstack([X_cal[:5], np.full((3, 6), 8.0)])

    gmm = ImprovedGMMDetector(n_components=2, covariance_type="diag", use_scaler=True).fit(X_fit)
    g_cal = gmm.score_batch(X_cal)
    g_test = gmm.score_batch(X_test)
    assert g_test[5] > g_test[0]

    o_cal = np.zeros(len(X_cal))
    o_test = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.8, 0.8])
    fused = calibrate_and_fuse_all(g_cal, o_cal, g_test, o_test)
    assert set(fused.keys()) == {
        "1_gmm_only",
        "2_oov_only",
        "3_existing_gmm_oov",
        "4_corrected_gmm_oov",
        "5_calibrated_weighted",
        "6_disagreement_aware",
    }
    for _, (cal_s, test_s) in fused.items():
        assert cal_s.shape == (len(X_cal),)
        assert test_s.shape == (len(X_test),)
        assert np.all((test_s >= 0.0) & (test_s <= 1.0))


def test_sanitize_and_isolated_vocab_matrix():
    tpl = sanitize_message_to_template("Node 10.0.0.1 failed on blk_12345 at 0x1a2b /var/log/a.log")
    assert "<IP>" in tpl
    assert "<BLOCK>" in tpl
    assert "<HEX>" in tpl
    assert "<PATH>" in tpl

    mat = build_count_matrix_from_fit_vocab([["t1", "t2", "unseen_t3"]], ["t1", "t2"])
    assert mat.shape == (1, 2)
    np.testing.assert_allclose(mat, np.log1p([[1.0, 1.0]]))


def test_combination_oov_detects_unseen_pairs_and_signatures():
    from src.detection.hdfs_hybrid_v2 import CombinationOOVDetector

    fit_counts = np.array([
        [1, 1, 0, 0],
        [2, 1, 0, 0],
        [1, 0, 1, 0],
    ])
    det = CombinationOOVDetector().fit(fit_counts)
    test_counts = np.array([
        [1, 1, 0, 0],  # exact known normal signature
        [0, 1, 1, 0],  # seen events, unseen pair & unseen signature
        [1, 0, 0, 1],  # unseen event E4 + unseen pair + unseen signature
    ])
    out = det.score_components(test_counts)
    assert out["unseen_sig"][0] == 0.0
    assert out["unseen_sig"][1] == 1.0
    assert out["unseen_pair"][1] == 1.0
    assert out["unseen_template"][2] > 0.0
    assert out["combined"][2] > out["combined"][1] > out["combined"][0]
