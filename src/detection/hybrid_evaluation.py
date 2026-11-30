"""Leakage-safe evaluation of GMM, OOV, and score-fused HDFS detectors.

The checked-in HDFS occurrence matrix has one row per block and 29 event-count
features (E1..E29). This experiment uses those counts as GMM inputs and the
corresponding event templates as OOV events. It deliberately ignores the
matrix's embedded Label/Type columns and reads the separate block label file.

Run from the repository root with::

    python -m src.detection.hybrid_evaluation

The test partition is assigned by a stable hash of block ID, before labels
are consulted. GMM/OOV fitting and threshold calibration use normal blocks
from the training partition only. Test labels are read only after all scores
and thresholds have been produced.
"""

import argparse
import hashlib
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from src.detection.gmm import GMMDetector
from src.detection.oov import OOVDetector


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MATRIX_PATH = PROJECT_ROOT / "HDFS_v1" / "preprocessed" / "Event_occurrence_matrix.csv"
DEFAULT_LABELS_PATH = PROJECT_ROOT / "HDFS_v1" / "preprocessed" / "anomaly_label.csv"
DEFAULT_TEMPLATES_PATH = PROJECT_ROOT / "HDFS_v1" / "preprocessed" / "HDFS.log_templates.csv"
EVENT_COLUMN_RE = re.compile(r"^E(\d+)$")


@dataclass(frozen=True)
class HDFSEventData:
    """Block-indexed event counts, labels, and EventId-to-template mapping."""

    counts: pd.DataFrame
    labels: pd.Series
    event_columns: Tuple[str, ...]
    event_templates: Mapping[str, str]


def load_hdfs_event_data(
    matrix_path: Path = DEFAULT_MATRIX_PATH,
    labels_path: Path = DEFAULT_LABELS_PATH,
    templates_path: Path = DEFAULT_TEMPLATES_PATH,
) -> HDFSEventData:
    """Load HDFS counts and separate labels, aligning by BlockId.

    Only E-number columns are used as model features. The matrix's own label
    and Type columns are excluded so that target fields cannot enter training.
    """
    matrix_path = Path(matrix_path)
    labels_path = Path(labels_path)
    templates_path = Path(templates_path)
    for path in (matrix_path, labels_path, templates_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required HDFS experiment input not found: {path}")

    header = pd.read_csv(matrix_path, nrows=0, encoding="utf-8-sig").columns.tolist()
    if "BlockId" not in header:
        raise ValueError("Event occurrence matrix must contain a BlockId column")
    event_columns = tuple(sorted(
        (column for column in header if EVENT_COLUMN_RE.fullmatch(str(column))),
        key=lambda column: int(EVENT_COLUMN_RE.fullmatch(str(column)).group(1)),
    ))
    if not event_columns:
        raise ValueError("Event occurrence matrix has no E<number> event-count columns")

    counts_frame = pd.read_csv(
        matrix_path,
        usecols=["BlockId", *event_columns],
        dtype={"BlockId": "string", **{column: np.float32 for column in event_columns}},
        encoding="utf-8-sig",
    )
    if counts_frame["BlockId"].isna().any() or counts_frame["BlockId"].duplicated().any():
        raise ValueError("Event occurrence matrix BlockId values must be present and unique")
    counts_frame = counts_frame.set_index("BlockId")
    counts = counts_frame.loc[:, event_columns]
    count_values = counts.to_numpy(dtype=np.float32, copy=False)
    if not np.isfinite(count_values).all() or (count_values < 0).any():
        raise ValueError("Event counts must be finite, non-negative numbers")

    label_frame = pd.read_csv(
        labels_path,
        usecols=["BlockId", "Label"],
        dtype={"BlockId": "string", "Label": "string"},
        encoding="utf-8-sig",
    )
    if label_frame["BlockId"].isna().any() or label_frame["BlockId"].duplicated().any():
        raise ValueError("Label file BlockId values must be present and unique")
    labels = label_frame.set_index("BlockId")["Label"]
    missing_labels = counts.index.difference(labels.index)
    if len(missing_labels):
        raise ValueError(f"No ground-truth label found for {len(missing_labels)} event-matrix blocks")

    template_frame = pd.read_csv(templates_path, dtype="string", encoding="utf-8-sig")
    if not {"EventId", "EventTemplate"}.issubset(template_frame.columns):
        raise ValueError("Template file must contain EventId and EventTemplate columns")
    if template_frame["EventId"].isna().any() or template_frame["EventId"].duplicated().any():
        raise ValueError("Event template IDs must be present and unique")
    event_templates = {
        str(event_id): str(template)
        for event_id, template in zip(template_frame["EventId"], template_frame["EventTemplate"])
        if pd.notna(template)
    }
    missing_templates = set(event_columns) - set(event_templates)
    if missing_templates:
        raise ValueError(f"No event templates found for columns: {sorted(missing_templates)}")

    return HDFSEventData(
        counts=counts,
        labels=labels,
        event_columns=event_columns,
        event_templates=event_templates,
    )


def split_block_ids(
    block_ids: Iterable[str],
    seed: int = 42,
    train_fraction: float = 0.60,
    calibration_fraction: float = 0.20,
) -> Tuple[List[str], List[str], List[str]]:
    """Create reproducible fit/calibration/test partitions without labels."""
    ids = [str(value) for value in block_ids]
    if len(ids) < 5 or len(set(ids)) != len(ids):
        raise ValueError("At least five unique block IDs are required for splitting")
    if not (0 < train_fraction < 1 and 0 < calibration_fraction < 1):
        raise ValueError("Split fractions must be between 0 and 1")
    if train_fraction + calibration_fraction >= 1:
        raise ValueError("Train and calibration fractions must sum to less than 1")

    seed_text = str(seed)
    ordered = sorted(
        ids,
        key=lambda block_id: hashlib.blake2b(
            f"{seed_text}:{block_id}".encode("utf-8"), digest_size=8
        ).digest(),
    )
    fit_end = max(1, int(len(ordered) * train_fraction))
    calibration_end = max(fit_end + 1, int(len(ordered) * (train_fraction + calibration_fraction)))
    calibration_end = min(calibration_end, len(ordered) - 1)
    return ordered[:fit_end], ordered[fit_end:calibration_end], ordered[calibration_end:]


def _binary_labels(labels: Sequence[object], *, partition_name: str) -> np.ndarray:
    """Convert selected labels only; callers avoid invoking on test until scoring."""
    result = []
    for label in labels:
        normalized = str(label).strip().casefold()
        if normalized in {"normal", "0"}:
            result.append(0)
        elif normalized in {"anomaly", "1"}:
            result.append(1)
        else:
            raise ValueError(f"Unexpected label {label!r} in {partition_name} partition")
    return np.asarray(result, dtype=np.int8)


def _event_novelty(oov: OOVDetector, template: str) -> float:
    """Use the existing OOV token and template outputs as a single event score."""
    result = oov.score_one(template)
    return 0.5 * (result["unseen_token_ratio"] + float(result["unseen_template"]))


def _score_oov_counts(counts: np.ndarray, event_novelty: np.ndarray) -> np.ndarray:
    """Compute count-weighted OOV novelty per block from event-count rows."""
    values = np.asarray(counts, dtype=np.float64)
    novelty = np.asarray(event_novelty, dtype=np.float64)
    if values.ndim != 2 or novelty.ndim != 1 or values.shape[1] != novelty.size:
        raise ValueError("counts must be 2D and event_novelty must match its feature columns")
    if not np.isfinite(values).all() or not np.isfinite(novelty).all() or (values < 0).any():
        raise ValueError("counts and event novelty values must be finite; counts cannot be negative")
    total = values.sum(axis=1)
    result = np.zeros(values.shape[0], dtype=np.float64)
    nonempty = total > 0
    result[nonempty] = values[nonempty] @ novelty / total[nonempty]
    return result


def fuse_calibrated_scores(gmm_percentiles: np.ndarray, oov_percentiles: np.ndarray) -> np.ndarray:
    """Fuse training-calibrated detector percentiles with no tunable weights."""
    gmm_values = np.asarray(gmm_percentiles, dtype=np.float64)
    oov_values = np.asarray(oov_percentiles, dtype=np.float64)
    if gmm_values.shape != oov_values.shape:
        raise ValueError("GMM and OOV calibrated score arrays must have matching shapes")
    if not np.isfinite(gmm_values).all() or not np.isfinite(oov_values).all():
        raise ValueError("Calibrated scores must be finite")
    if ((gmm_values < 0) | (gmm_values > 1)).any() or ((oov_values < 0) | (oov_values > 1)).any():
        raise ValueError("Calibrated scores must be within [0, 1]")
    return (gmm_values + oov_values) / 2.0


def _empirical_percentile(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Map raw anomaly scores to empirical upper-tail percentiles."""
    values = np.asarray(values, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if reference.ndim != 1 or reference.size == 0:
        raise ValueError("A non-empty one-dimensional training calibration reference is required")
    if not np.isfinite(values).all() or not np.isfinite(reference).all():
        raise ValueError("Scores and calibration reference must be finite")
    if values.size == 0:
        return np.empty(values.shape, dtype=np.float64)
    sorted_reference = np.sort(reference)
    # Zero-spread calibration distributions cannot establish a meaningful ranking.
    if sorted_reference[0] == sorted_reference[-1]:
        return np.full(values.shape, 0.5, dtype=np.float64)
    # Mid-ranks keep tied calibration scores (common for sparse OOV values)
    # from being mislabeled as maximally unusual.
    left = np.searchsorted(sorted_reference, values, side="left")
    right = np.searchsorted(sorted_reference, values, side="right")
    return (left + right) / (2.0 * sorted_reference.size)


def _calibrate_upper_threshold(scores: np.ndarray, percentile: float) -> float:
    """Choose a conservative empirical cutoff from normal calibration scores."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("Threshold calibration requires finite, non-empty normal scores")
    if not 0 < percentile < 100:
        raise ValueError("calibration_percentile must be strictly between 0 and 100")
    ordered = np.sort(scores)
    index = min(int(math.ceil((percentile / 100.0) * len(ordered))) - 1, len(ordered) - 1)
    return float(ordered[max(index, 0)])


def _metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float, elapsed_seconds: float) -> Dict[str, float]:
    predictions = np.asarray(scores) > threshold
    y_true = np.asarray(y_true, dtype=np.int8)
    tp = int(np.sum((y_true == 1) & predictions))
    fp = int(np.sum((y_true == 0) & predictions))
    fn = int(np.sum((y_true == 1) & ~predictions))
    return {
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "false_positives": fp,
        "false_negatives": fn,
        "threshold": float(threshold),
        "inference_seconds": float(elapsed_seconds),
        "inference_ms_per_block": float(1000.0 * elapsed_seconds / max(len(y_true), 1)),
    }


def _normal_rows(
    feature_frame: pd.DataFrame,
    labels: pd.Series,
    block_ids: Sequence[str],
    partition_name: str,
) -> Tuple[List[str], np.ndarray]:
    """Select normal rows from a non-test partition using only its labels."""
    local_labels = _binary_labels(labels.loc[block_ids].tolist(), partition_name=partition_name)
    normal_ids = [block_id for block_id, label in zip(block_ids, local_labels) if label == 0]
    if not normal_ids:
        raise ValueError(f"No normal blocks found in the {partition_name} partition")
    return normal_ids, feature_frame.loc[normal_ids].to_numpy(dtype=np.float32, copy=True)


def run_experiment(
    matrix_path: Path = DEFAULT_MATRIX_PATH,
    labels_path: Path = DEFAULT_LABELS_PATH,
    templates_path: Path = DEFAULT_TEMPLATES_PATH,
    *,
    n_components: int = 3,
    calibration_percentile: float = 99.0,
    seed: int = 42,
    save_gmm_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Train on normal fit blocks, calibrate on normal calibration blocks, evaluate once."""
    if not 0 < calibration_percentile < 100:
        raise ValueError("calibration_percentile must be strictly between 0 and 100")
    data = load_hdfs_event_data(matrix_path, labels_path, templates_path)
    fit_ids, calibration_ids, test_ids = split_block_ids(data.counts.index, seed=seed)

    # Labels from fit/calibration partitions are used only to select normal
    # examples. Test labels are deliberately not accessed in this section.
    fit_normal_ids, X_fit_counts = _normal_rows(data.counts, data.labels, fit_ids, "fit")
    calibration_normal_ids, X_cal_counts = _normal_rows(
        data.counts, data.labels, calibration_ids, "calibration"
    )
    if len(fit_normal_ids) < n_components:
        raise ValueError(f"Need at least {n_components} normal fit blocks for the GMM")

    # Event-count features are highly skewed. log1p is a fixed, label-free
    # transform; all E-columns are retained, with no test-based selection.
    X_fit = np.log1p(X_fit_counts.astype(np.float64, copy=False))
    X_cal = np.log1p(X_cal_counts.astype(np.float64, copy=False))
    X_test_counts = data.counts.loc[test_ids].to_numpy(dtype=np.float32, copy=True)
    X_test = np.log1p(X_test_counts.astype(np.float64, copy=False))

    # Train the existing GMMDetector only on normal fit-partition counts.
    # The 29 event-count columns are already small, so PCA is left disabled.
    gmm = GMMDetector(n_components=n_components, pca_components=None, random_state=seed)
    gmm.fit(X_fit)
    if save_gmm_path is not None:
        gmm.save(save_gmm_path)

    # Learn OOV vocabulary/templates only from event types present in normal
    # fit blocks. No holdout labels or holdout-derived feature selection enters.
    seen_in_fit = (X_fit_counts.sum(axis=0) > 0)
    normal_event_templates = [
        data.event_templates[event_id]
        for event_id, seen in zip(data.event_columns, seen_in_fit)
        if seen
    ]
    if not normal_event_templates:
        raise ValueError("Normal fit blocks contain no observed event types")
    oov = OOVDetector().fit(normal_event_templates)
    event_novelty = np.asarray([
        _event_novelty(oov, data.event_templates[event_id])
        for event_id in data.event_columns
    ], dtype=np.float64)

    # Score calibration and test blocks without fitting either model again.
    gmm_cal = gmm.score_batch(X_cal)
    oov_cal = _score_oov_counts(X_cal_counts, event_novelty)
    gmm_calibration_reference = np.sort(gmm_cal)
    oov_calibration_reference = np.sort(oov_cal)
    gmm_cal_rank = _empirical_percentile(gmm_cal, gmm_calibration_reference)
    oov_cal_rank = _empirical_percentile(oov_cal, oov_calibration_reference)
    hybrid_cal = fuse_calibrated_scores(gmm_cal_rank, oov_cal_rank)

    gmm_threshold = _calibrate_upper_threshold(gmm_cal, calibration_percentile)
    oov_threshold = _calibrate_upper_threshold(oov_cal, calibration_percentile)
    hybrid_threshold = _calibrate_upper_threshold(hybrid_cal, calibration_percentile)

    start = time.perf_counter()
    gmm_test = gmm.score_batch(X_test)
    gmm_seconds = time.perf_counter() - start

    start = time.perf_counter()
    oov_test = _score_oov_counts(X_test_counts, event_novelty)
    oov_seconds = time.perf_counter() - start

    start = time.perf_counter()
    gmm_test_rank = _empirical_percentile(gmm_test, gmm_calibration_reference)
    oov_test_rank = _empirical_percentile(oov_test, oov_calibration_reference)
    hybrid_test = fuse_calibrated_scores(gmm_test_rank, oov_test_rank)
    fusion_seconds = time.perf_counter() - start
    hybrid_seconds = gmm_seconds + oov_seconds + fusion_seconds

    # First access to test labels occurs only after fitted models, reference
    # distributions, thresholds, and holdout scores have all been finalized.
    y_test = _binary_labels(data.labels.loc[test_ids].tolist(), partition_name="test")
    if np.unique(y_test).size != 2:
        raise ValueError("The held-out partition must contain both normal and anomalous blocks")

    results = []
    for name, scores, threshold, elapsed in (
        ("GMM only", gmm_test, gmm_threshold, gmm_seconds),
        ("OOV only", oov_test, oov_threshold, oov_seconds),
        ("GMM + OOV", hybrid_test, hybrid_threshold, hybrid_seconds),
    ):
        row = _metrics(y_test, scores, threshold, elapsed)
        row["detector"] = name
        results.append(row)
    return pd.DataFrame(results).set_index("detector")


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage-safe GMM/OOV HDFS comparison")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX_PATH)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)
    parser.add_argument("--templates", type=Path, default=DEFAULT_TEMPLATES_PATH)
    parser.add_argument("--components", type=int, choices=(2, 3, 5), default=3)
    parser.add_argument(
        "--calibration-percentile", type=float, default=99.0,
        help="Upper cutoff percentile from normal calibration blocks (default: 99; 1%% nominal tail)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-gmm", type=Path, default=None,
                        help="Optional path to save this run's normal-only GMM model")
    args = parser.parse_args()

    report = run_experiment(
        matrix_path=args.matrix,
        labels_path=args.labels,
        templates_path=args.templates,
        n_components=args.components,
        calibration_percentile=args.calibration_percentile,
        seed=args.seed,
        save_gmm_path=args.save_gmm,
    )
    print("Thresholds were calibrated from normal calibration blocks only.")
    print(report.to_string(float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
