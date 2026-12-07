"""Improved multi-signal OOV detector with zero-variance-safe calibration."""

import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import joblib
import numpy as np

_TOKEN_RE = re.compile(r"<[^>]+>|[\w.$:/-]+", flags=re.UNICODE)


class ImprovedOOVDetector:
    """Multi-signal OOV novelty detector learned strictly from normal training sequences.

    Signals computed per session/sequence:
    1. unseen_template_ratio: fraction of events with unseen templates.
    2. unseen_token_ratio: fraction of tokens never seen in normal training.
    3. rare_template_score: normalized rarity (-log p_fit(t)) for seen/unseen templates.
    4. unseen_bigram_ratio: fraction of consecutive template pairs never seen in normal training.
    5. freq_l1_shift: L1 distance between session template distribution and normal fit distribution.
    """

    FORMAT_VERSION = 1

    def __init__(self, lowercase: bool = True):
        self.lowercase = bool(lowercase)
        self.vocabulary: Set[str] = set()
        self.known_templates: Set[str] = set()
        self.template_counts: Counter = Counter()
        self.known_bigrams: Set[Tuple[str, str]] = set()
        self.total_events: int = 0
        self.fit_probs: Dict[str, float] = {}
        self.max_rarity_: float = 1.0
        self.is_fitted: bool = False
        self._tok_cache: Dict[str, List[str]] = {}

    def _norm_tpl(self, tpl: str) -> str:
        return tpl.lower().strip() if self.lowercase else tpl.strip()

    def _tokens(self, text: str) -> List[str]:
        cached = self._tok_cache.get(text)
        if cached is not None:
            return cached
        toks = _TOKEN_RE.findall(text)
        res = [t.lower() for t in toks] if self.lowercase else toks
        if len(self._tok_cache) < 50000:
            self._tok_cache[text] = res
        return res

    def fit(self, normal_sequences: Iterable[Sequence[str]]) -> "ImprovedOOVDetector":
        vocab: Set[str] = set()
        tpl_counts: Counter = Counter()
        bigrams: Set[Tuple[str, str]] = set()
        total = 0

        for seq in normal_sequences:
            prev: Optional[str] = None
            for raw_tpl in seq:
                if not raw_tpl or not str(raw_tpl).strip():
                    continue
                tpl = self._norm_tpl(str(raw_tpl))
                tpl_counts[tpl] += 1
                total += 1
                vocab.update(self._tokens(tpl))
                if prev is not None:
                    bigrams.add((prev, tpl))
                prev = tpl

        self.vocabulary = vocab
        self.template_counts = tpl_counts
        self.known_templates = set(tpl_counts.keys())
        self.known_bigrams = bigrams
        self.total_events = max(total, 1)
        self.fit_probs = {k: v / self.total_events for k, v in tpl_counts.items()}
        # Smooth rarity upper bound for unseen templates
        self.max_rarity_ = math.log(self.total_events + 2.0)
        self.is_fitted = True
        return self

    def score_sequence(self, seq: Sequence[str]) -> Dict[str, float]:
        if not self.is_fitted:
            raise RuntimeError("ImprovedOOVDetector must be fitted before scoring")

        clean = [self._norm_tpl(str(t)) for t in seq if t and str(t).strip()]
        if not clean:
            return {
                "unseen_template_ratio": 0.0,
                "unseen_token_ratio": 0.0,
                "rare_template_score": 0.0,
                "unseen_bigram_ratio": 0.0,
                "freq_l1_shift": 0.0,
                "score": 0.0,
            }

        unseen_tpl = 0
        total_toks = 0
        unseen_toks = 0
        rarity_sum = 0.0
        unseen_bigrams = 0
        seq_counts: Counter = Counter(clean)

        prev: Optional[str] = None
        for tpl in clean:
            if tpl not in self.known_templates:
                unseen_tpl += 1
                rarity_sum += 1.0
            else:
                cnt = self.template_counts[tpl]
                rarity = math.log((self.total_events + 1.0) / (cnt + 1.0)) / max(self.max_rarity_, 1e-8)
                rarity_sum += min(max(rarity, 0.0), 1.0)

            toks = self._tokens(tpl)
            total_toks += len(toks)
            unseen_toks += sum(1 for tk in toks if tk not in self.vocabulary)

            if prev is not None and (prev, tpl) not in self.known_bigrams:
                unseen_bigrams += 1
            prev = tpl

        n_ev = len(clean)
        unseen_tpl_ratio = unseen_tpl / n_ev
        unseen_tok_ratio = (unseen_toks / total_toks) if total_toks > 0 else 0.0
        rare_score = rarity_sum / n_ev
        bigram_ratio = (unseen_bigrams / max(n_ev - 1, 1)) if n_ev > 1 else 0.0

        # L1 distribution shift (normalized to [0, 1] by dividing by 2.0)
        l1 = 0.0
        for tpl, c in seq_counts.items():
            p_seq = c / n_ev
            p_fit = self.fit_probs.get(tpl, 0.0)
            l1 += abs(p_seq - p_fit)
        # Add missing mass from fit templates not in seq
        seen_fit_mass = sum(self.fit_probs.get(tpl, 0.0) for tpl in seq_counts)
        l1 += max(0.0, 1.0 - seen_fit_mass)
        freq_shift = min(1.0, 0.5 * l1)

        # Clean 4-signal average (excluding freq_l1_shift which hurt ranking on BGL)
        combined = (unseen_tpl_ratio + unseen_tok_ratio + rare_score + bigram_ratio) / 4.0
        return {
            "unseen_template_ratio": float(unseen_tpl_ratio),
            "unseen_token_ratio": float(unseen_tok_ratio),
            "rare_template_score": float(rare_score),
            "unseen_bigram_ratio": float(bigram_ratio),
            "freq_l1_shift": float(freq_shift),
            "score": float(combined),
        }

    def score_batch(self, sequences: Iterable[Sequence[str]]) -> np.ndarray:
        return np.asarray([self.score_sequence(s)["score"] for s in sequences], dtype=np.float64)

    def save(self, path: Path) -> int:
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted ImprovedOOVDetector")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, Path(path))
        return Path(path).stat().st_size

    @classmethod
    def load(cls, path: Path) -> "ImprovedOOVDetector":
        return joblib.load(Path(path))


def zero_variance_safe_percentile(values: np.ndarray, reference: np.ndarray, *, zero_scale: float = 0.1) -> np.ndarray:
    """Calibrate raw scores to [0, 1] while preserving signal under zero-variance calibration.

    If the calibration reference has non-zero spread, uses mid-rank empirical
    percentiles. If the calibration reference is constant (e.g. all 0.0), values
    equal to the constant map to 0.0 (normal) while strictly larger values map
    smoothly into (0, 1) via delta / (delta + zero_scale), avoiding constant-0.5
    collapse without artificially inflating scores.
    """
    vals = np.asarray(values, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if ref.ndim != 1 or ref.size == 0:
        raise ValueError("reference must be a non-empty 1D array")
    if not np.isfinite(vals).all() or not np.isfinite(ref).all():
        raise ValueError("values and reference must be finite")
    if vals.size == 0:
        return np.empty(0, dtype=np.float64)

    sorted_ref = np.sort(ref)
    if sorted_ref[0] == sorted_ref[-1]:
        const_val = sorted_ref[0]
        out = np.zeros_like(vals, dtype=np.float64)
        above = vals > const_val
        delta = vals[above] - const_val
        out[above] = delta / (delta + float(zero_scale))
        return out

    left = np.searchsorted(sorted_ref, vals, side="left")
    right = np.searchsorted(sorted_ref, vals, side="right")
    return (left + right) / (2.0 * sorted_ref.size)
