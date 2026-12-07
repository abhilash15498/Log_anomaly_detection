"""Hard alert-budget controller for expensive downstream diagnosis (e.g., LLM calls)."""

import math
from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np


DEFAULT_BUDGETS = (0.005, 0.01, 0.02, 0.05)


@dataclass(frozen=True)
class BudgetSelection:
    """Result of applying a hard diagnosis budget to a window of events."""

    budget_fraction: float
    max_calls: int
    strategy: str
    ranked_indices: np.ndarray
    selected_indices: np.ndarray
    deferred_indices: np.ndarray
    scores: np.ndarray


def select_under_budget(
    scores: Sequence[float],
    *,
    budget_fraction: float,
    strategy: str = "budget_aware",
) -> BudgetSelection:
    """Enforce a strict maximum number of diagnosis requests per window.

    ``scores`` should be the pre-computed ranking score (e.g., fused score for
    ``top_score`` or disagreement-aware priority score for ``budget_aware``).
    Preserves the complete ranking and records selected vs deferred incidents.
    """
    if not np.isfinite(budget_fraction) or not (0.0 <= budget_fraction <= 1.0):
        raise ValueError("budget_fraction must be in [0.0, 1.0]")

    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise ValueError("scores must be a finite 1D array")

    n_events = arr.size
    max_calls = int(math.floor(float(budget_fraction) * n_events))
    # Stable descending sort so ties are deterministic
    ranked = np.argsort(-arr, kind="mergesort")
    selected = ranked[:max_calls]
    deferred = ranked[max_calls:]

    return BudgetSelection(
        budget_fraction=float(budget_fraction),
        max_calls=max_calls,
        strategy=strategy,
        ranked_indices=ranked,
        selected_indices=selected,
        deferred_indices=deferred,
        scores=arr,
    )


def evaluate_budget_selection(
    y_true: Sequence[int],
    selection: BudgetSelection,
) -> Dict[str, float]:
    """Measure recall at budget and false positives among selected alerts."""
    y = np.asarray(y_true, dtype=np.int8)
    if y.shape != selection.scores.shape:
        raise ValueError("y_true must match selection.scores shape")

    total_pos = int(np.sum(y == 1))
    sel_y = y[selection.selected_indices]
    tp = int(np.sum(sel_y == 1))
    fp = int(np.sum(sel_y == 0))
    n_selected = int(selection.selected_indices.size)

    return {
        "budget_fraction": selection.budget_fraction,
        "max_calls": selection.max_calls,
        "llm_calls": n_selected,
        "deferred_count": int(selection.deferred_indices.size),
        "selected_tp": tp,
        "selected_fp": fp,
        "recall_at_budget": float(tp / total_pos) if total_pos > 0 else 0.0,
        "precision_at_budget": float(tp / n_selected) if n_selected > 0 else 0.0,
    }
