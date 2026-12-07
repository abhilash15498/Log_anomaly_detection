import pytest

from src.detection.oov import OOVDetector


NORMAL = "2026-10-06T08:50:00.123Z [INFO] [order-service]: Request completed successfully"


def test_known_event_has_no_oov():
    detector = OOVDetector().fit([NORMAL])
    assert detector.score_one(NORMAL) == {
        "unseen_token_ratio": 0.0,
        "unseen_template": False,
    }


def test_unseen_and_mixed_tokens_and_template():
    detector = OOVDetector().fit([NORMAL])
    unseen = "2026-10-06T08:50:00.123Z [ERROR] [order-service]: QuantumFailure detected"
    result = detector.score_one(unseen)
    assert result["unseen_token_ratio"] == 1.0
    assert result["unseen_template"] is True

    mixed = "2026-10-06T08:50:00.123Z [INFO] [order-service]: Request completed QuantumFailure"
    result = detector.score_one(mixed)
    assert 0.0 < result["unseen_token_ratio"] < 1.0
    assert result["unseen_template"] is True


def test_empty_inputs_are_safe():
    detector = OOVDetector().fit([NORMAL])
    assert detector.score_one("") == {"unseen_token_ratio": 0.0, "unseen_template": False}
    assert detector.score_one(None)["unseen_token_ratio"] == 0.0
    assert detector.score_sequence([])["score"] == 0.0
    assert detector.score_sequence(None)["event_scores"] == []


def test_sequence_aggregation():
    detector = OOVDetector().fit([NORMAL])
    result = detector.score_sequence([NORMAL, "UnexpectedCriticalFailure"])
    assert len(result["event_scores"]) == 2
    assert result["unseen_template_ratio"] == 0.5
    assert result["score"] > 0.0


def test_save_load_preserves_scores(tmp_path):
    detector = OOVDetector().fit([[NORMAL]])
    sample = "2026-10-06T08:50:00.123Z [ERROR] [order-service]: QuantumFailure detected"
    before = detector.score_sequence([NORMAL, sample])
    path = tmp_path / "oov.joblib"
    detector.save(path)
    restored = OOVDetector.load(path)
    assert restored.score_sequence([NORMAL, sample]) == before


def test_unfitted_detector_rejects_scoring():
    with pytest.raises(RuntimeError):
        OOVDetector().score_one(NORMAL)
