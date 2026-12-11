"""Inference pipeline using ONLY GMM and OOV anomaly detectors."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..preprocessing.parser import parse_log_line
from ..schemas import DetectionResult
from .data_loader import load_preprocessed
from .gmm import GMMDetector
from .hybrid_evaluation import _empirical_percentile, fuse_calibrated_scores
from .oov import OOVDetector

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
CONFIG_PATH = MODEL_DIR / "config.json"
GMM_MODEL_PATH = MODEL_DIR / "gmm.joblib"
OOV_MODEL_PATH = MODEL_DIR / "oov.joblib"

SUPPORTED_MODELS = ("hybrid", "gmm", "oov")


@dataclass(frozen=True)
class EventDetectionDetail:
    """Detailed per-event GMM, OOV, and combined GMM + OOV scoring output."""

    result: DetectionResult
    gmm_raw_score: float
    gmm_calibrated_score: float
    gmm_threshold: float
    oov_raw_score: float
    oov_calibrated_score: float
    oov_threshold: float
    unseen_token_ratio: float
    unseen_template: bool
    template: str
    hybrid_score: float
    hybrid_threshold: float


def _load_config(config_path: Optional[Path] = None) -> dict:
    path = Path(config_path) if config_path is not None else CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Detection config not found at {path}. Run `python -m src.detection.train` first."
        )
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in detection config at {path}: {exc}") from exc

    if not isinstance(cfg, dict) or "thresholds" not in cfg:
        raise ValueError(f"Detection config at {path} is missing required 'thresholds' key")
    thresholds = cfg["thresholds"]
    for key in ("gmm", "oov", "hybrid"):
        if key not in thresholds:
            raise ValueError(f"Detection config at {path} is missing threshold '{key}'")
    return cfg


def load_models(
    model_dir: Optional[Path] = None,
    config_path: Optional[Path] = None,
):
    """Load trained GMMDetector, OOVDetector, and config.json."""
    base_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
    gmm_path = base_dir / "gmm.joblib"
    oov_path = base_dir / "oov.joblib"
    cfg_path = Path(config_path) if config_path is not None else (base_dir / "config.json")

    if not gmm_path.is_file():
        raise FileNotFoundError(
            f"Trained GMM model not found at {gmm_path}. Run `python -m src.detection.train` first."
        )
    if not oov_path.is_file():
        raise FileNotFoundError(
            f"Trained OOV model not found at {oov_path}. Run `python -m src.detection.train` first."
        )

    cfg = _load_config(cfg_path)
    gmm = GMMDetector.load(gmm_path)
    oov = OOVDetector.load(oov_path)
    return gmm, oov, cfg


def _extract_context(df: pd.DataFrame, idx: int, window: int = 2) -> List[str]:
    """Return a list of raw log texts surrounding the record at idx."""
    start = max(0, idx - window)
    end = min(len(df), idx + window + 1)
    return df.iloc[start:end]["raw_text"].tolist()


def _calibration_reference(cfg: dict, key: str, fallback_scores: np.ndarray) -> np.ndarray:
    refs = cfg.get("calibration_references", {})
    values = refs.get(key)
    if isinstance(values, list) and len(values) > 0:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim == 1 and np.isfinite(arr).all():
            return arr
    return np.asarray(fallback_scores, dtype=np.float64)


def tail_preserving_percentile(
    scores: np.ndarray,
    reference: np.ndarray,
    *,
    in_dist_cap: float = 0.95,
    bounded_upper: Optional[float] = None,
) -> np.ndarray:
    """Calibrate scores to [0, 1] via empirical percentile while preserving upper-tail ordering.

    Values <= max(reference) map monotonically to [0, in_dist_cap].
    Values > max(reference) map smoothly into (in_dist_cap, 1.0] instead of collapsing to 1.0.
    """
    s = np.asarray(scores, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if s.size == 0:
        return s.copy()
    if ref.size == 0:
        return np.zeros_like(s, dtype=np.float64)

    base = _empirical_percentile(s, ref) * float(in_dist_cap)
    ref_max = float(np.max(ref))
    above = s > ref_max
    if not np.any(above):
        return np.clip(base, 0.0, 1.0)

    out = base.copy()
    excess = s[above] - ref_max
    if bounded_upper is not None and bounded_upper > ref_max:
        span = float(bounded_upper - ref_max)
        tail_frac = np.clip(excess / span, 0.0, 1.0)
    else:
        spread = float(np.max(ref) - np.min(ref))
        std_val = float(np.std(ref))
        scale = max(spread * 3.0, std_val * 10.0, 100.0)
        tail_frac = excess / (excess + scale)

    out[above] = float(in_dist_cap) + (1.0 - float(in_dist_cap)) * tail_frac
    return np.clip(out, 0.0, 1.0)


def score_batch_gmm_oov(
    embeddings: np.ndarray,
    raw_texts: Sequence[str],
    *,
    gmm: GMMDetector,
    oov: OOVDetector,
    cfg: dict,
    log_ids: Optional[Sequence[str]] = None,
    context_windows: Optional[Sequence[List[str]]] = None,
    model_name: str = "hybrid",
) -> List[EventDetectionDetail]:
    """Score a batch of embeddings and raw log texts using GMM + OOV."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model_name {model_name!r}; expected one of {SUPPORTED_MODELS}"
        )

    emb_arr = np.asarray(embeddings, dtype=np.float64)
    if emb_arr.ndim == 1:
        emb_arr = emb_arr.reshape(1, -1)
    if emb_arr.ndim != 2 or emb_arr.shape[0] != len(raw_texts):
        raise ValueError("embeddings rows must match the number of raw_texts")
    if emb_arr.shape[0] == 0:
        return []

    thresholds = cfg["thresholds"]
    norm_thresholds = cfg.get("norm_thresholds", {})

    gmm_raw = gmm.score_batch(emb_arr)
    oov_events = [oov.score_one(text) for text in raw_texts]
    oov_raw = np.asarray(
        [0.5 * (row["unseen_token_ratio"] + float(row["unseen_template"])) for row in oov_events],
        dtype=np.float64,
    )

    gmm_ref = _calibration_reference(cfg, "gmm", gmm_raw)
    oov_ref = _calibration_reference(cfg, "oov", oov_raw)
    gmm_cal = tail_preserving_percentile(gmm_raw, gmm_ref, in_dist_cap=0.95, bounded_upper=None)
    oov_cal = tail_preserving_percentile(oov_raw, oov_ref, in_dist_cap=0.95, bounded_upper=1.0)
    fw = cfg.get("fusion_weights")
    if isinstance(fw, dict) and "gmm" in fw and "oov" in fw:
        w_g = float(fw["gmm"])
        w_o = float(fw["oov"])
        total_w = w_g + w_o
        if total_w > 0:
            hybrid_scores = (w_g * gmm_cal + w_o * oov_cal) / total_w
        else:
            hybrid_scores = fuse_calibrated_scores(gmm_cal, oov_cal)
    else:
        hybrid_scores = fuse_calibrated_scores(gmm_cal, oov_cal)

    gmm_raw_thr = float(thresholds["gmm"])
    oov_raw_thr = float(thresholds["oov"])
    gmm_norm_thr = float(norm_thresholds.get("gmm", 0.95))
    oov_norm_thr = float(norm_thresholds.get("oov", 0.95))
    hybrid_thr = float(cfg.get("consensus_cutoff", thresholds["hybrid"]))

    details: List[EventDetectionDetail] = []
    for i, text in enumerate(raw_texts):
        parsed = parse_log_line(text)
        log_id = str(log_ids[i]) if log_ids is not None else f"log_{i:07d}"
        ctx = list(context_windows[i]) if context_windows is not None else [str(text)]

        if model_name == "gmm":
            score = float(gmm_cal[i])
            thr = gmm_norm_thr
            is_anom = bool(gmm_raw[i] > gmm_raw_thr)
        elif model_name == "oov":
            score = float(oov_cal[i])
            thr = oov_norm_thr
            is_anom = bool(oov_raw[i] > oov_raw_thr or oov_events[i]["unseen_template"])
        else:
            score = float(hybrid_scores[i])
            thr = hybrid_thr
            is_anom = bool(score >= thr)

        result = DetectionResult(
            log_id=log_id,
            anomaly_score=round(score, 4),
            is_anomaly=is_anom,
            threshold_used=round(thr, 4),
            context_window=ctx,
        )
        details.append(
            EventDetectionDetail(
                result=result,
                gmm_raw_score=float(gmm_raw[i]),
                gmm_calibrated_score=float(gmm_cal[i]),
                gmm_threshold=gmm_raw_thr,
                oov_raw_score=float(oov_raw[i]),
                oov_calibrated_score=float(oov_cal[i]),
                oov_threshold=oov_raw_thr,
                unseen_token_ratio=float(oov_events[i]["unseen_token_ratio"]),
                unseen_template=bool(oov_events[i]["unseen_template"]),
                template=str(parsed.get("template", "")),
                hybrid_score=float(hybrid_scores[i]),
                hybrid_threshold=hybrid_thr,
            )
        )
    return details


def detect_detailed(
    limit: Optional[int] = None,
    model_name: str = "hybrid",
    *,
    model_dir: Optional[Path] = None,
    config_path: Optional[Path] = None,
) -> List[EventDetectionDetail]:
    """Run GMM + OOV detection on preprocessed logs and return full details."""
    df = load_preprocessed(limit=limit)
    if df.empty:
        return []
    if "embedding" not in df.columns or "raw_text" not in df.columns or "log_id" not in df.columns:
        raise ValueError("Preprocessed dataset must contain 'log_id', 'raw_text', and 'embedding' columns")

    embeddings = np.stack(df["embedding"].values)
    raw_texts = df["raw_text"].astype(str).tolist()
    log_ids = df["log_id"].astype(str).tolist()
    contexts = [_extract_context(df, i, window=2) for i in range(len(df))]

    gmm, oov, cfg = load_models(model_dir=model_dir, config_path=config_path)
    return score_batch_gmm_oov(
        embeddings,
        raw_texts,
        gmm=gmm,
        oov=oov,
        cfg=cfg,
        log_ids=log_ids,
        context_windows=contexts,
        model_name=model_name,
    )


def detect(
    limit: Optional[int] = None,
    model_name: str = "hybrid",
    *,
    model_dir: Optional[Path] = None,
    config_path: Optional[Path] = None,
) -> List[DetectionResult]:
    """Run GMM + OOV detection on preprocessed data and return DetectionResult objects."""
    return [
        detail.result
        for detail in detect_detailed(
            limit=limit,
            model_name=model_name,
            model_dir=model_dir,
            config_path=config_path,
        )
    ]
