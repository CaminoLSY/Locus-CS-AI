"""Metrics for in-context retention (Panel A) and weight-level continual learning (Panel B)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Cross-entropy over sequence positions, ignoring ``ignore_index`` targets."""
    if logits.ndim != 3:
        raise ValueError(f"logits must have shape (B, T, V), got {tuple(logits.shape)}")
    if targets.shape != logits.shape[:2]:
        raise ValueError(f"targets must have shape {tuple(logits.shape[:2])}, got {tuple(targets.shape)}")
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=ignore_index,
    )


def ratio_or_nan(numerator: int | float, denominator: int | float) -> float:
    """Divide and return NaN when the denominator is zero."""
    return float(numerator) / float(denominator) if float(denominator) > 0 else float("nan")


def _as_int_array(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.int64)


def _as_bool_array(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=bool)


def panel_a_counts(
    pred,
    targets,
    is_query,
    untouched,
    multiwrite,
    prev_class,
) -> dict[str, int]:
    """Raw pooled counts backing the Panel A overlap metrics.

    ``pred`` and ``targets`` are integer arrays of identical shape (any shape, e.g.
    ``(B, T)`` or flattened).  ``is_query`` marks query positions.  A stale-read
    candidate is a query on a multi-write key whose previous value class differs
    from the current target (``prev_class >= 0`` and ``prev_class != target``);
    queries where the overwrite kept the same class are excluded from the
    stale-read denominator.
    """
    pred = _as_int_array(pred)
    targets = _as_int_array(targets)
    qmask = _as_bool_array(is_query)
    untouched_mask = _as_bool_array(untouched)
    multiwrite_mask = _as_bool_array(multiwrite)
    prev = _as_int_array(prev_class)
    if not (pred.shape == targets.shape == qmask.shape == untouched_mask.shape == multiwrite_mask.shape == prev.shape):
        raise ValueError("All Panel A metric inputs must share the same shape")
    correct = qmask & (pred == targets)
    non_overwritten = qmask & untouched_mask
    stale_mask = qmask & multiwrite_mask & (prev >= 0) & (prev != targets)
    return {
        "n_queries": int(qmask.sum()),
        "n_correct": int(correct.sum()),
        "n_non_overwritten": int(non_overwritten.sum()),
        "n_non_overwritten_correct": int((correct & non_overwritten).sum()),
        "n_multiwrite_candidates": int(stale_mask.sum()),
        "n_stale_hits": int(((pred == prev) & stale_mask).sum()),
    }


def panel_a_metrics(
    pred,
    targets,
    is_query,
    untouched,
    multiwrite,
    prev_class,
) -> dict[str, int | float]:
    """Panel A metrics from raw positions.

    Returns ``latest_value_accuracy``, ``accuracy_on_non_overwritten_keys``
    (keys written exactly once so far), ``stale_read_rate_on_multiwrite_keys``
    (NaN when there are no multi-write candidates with a different previous
    class), and their supporting counts.
    """
    counts = panel_a_counts(pred, targets, is_query, untouched, multiwrite, prev_class)
    return {
        "n_queries": counts["n_queries"],
        "latest_value_accuracy": ratio_or_nan(counts["n_correct"], counts["n_queries"]),
        "n_non_overwritten": counts["n_non_overwritten"],
        "accuracy_on_non_overwritten_keys": ratio_or_nan(
            counts["n_non_overwritten_correct"], counts["n_non_overwritten"]
        ),
        "n_multiwrite_candidates": counts["n_multiwrite_candidates"],
        "stale_read_rate_on_multiwrite_keys": ratio_or_nan(
            counts["n_stale_hits"], counts["n_multiwrite_candidates"]
        ),
    }


def retention_by_age_counts(
    pred,
    targets,
    is_query,
    untouched,
    age,
    n_ages: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(hits, totals)`` per binding age for untouched (never-overwritten) keys."""
    if int(n_ages) < 1:
        raise ValueError(f"n_ages must be >= 1, got {n_ages}")
    pred = _as_int_array(pred)
    targets = _as_int_array(targets)
    qmask = _as_bool_array(is_query)
    untouched_mask = _as_bool_array(untouched)
    age_arr = _as_int_array(age)
    if not (pred.shape == targets.shape == qmask.shape == untouched_mask.shape == age_arr.shape):
        raise ValueError("All Panel A age inputs must share the same shape")
    valid = qmask & untouched_mask & (age_arr >= 0) & (age_arr < int(n_ages))
    correct = valid & (pred == targets)
    totals = np.bincount(age_arr[valid], minlength=int(n_ages)).astype(np.int64)
    hits = np.bincount(age_arr[correct], minlength=int(n_ages)).astype(np.int64)
    return hits, totals


def continual_metrics(R) -> dict[str, float]:
    """Sequential-learning metrics from the lower-triangular accuracy matrix ``R``.

    ``R[i, j]`` is the evaluation accuracy on task ``i`` after training up to task
    ``j`` (defined for ``j >= i``).  With ``C`` tasks:

    * Learning accuracy ``L = (1/C) sum_i R[i, i]`` (accuracy immediately after
      learning each task).
    * Final average accuracy ``ACC = (1/C) sum_i R[i, C - 1]`` (accuracy on all
      tasks after the final task; Lopez-Paz & Ranzato, 2017).
    * Forgetting ``F = (1/(C-1)) sum_{i=0}^{C-2} (max_{j in {i..C-1}} R[i, j] - R[i, C-1])``
      (Lopez-Paz & Ranzato, 2017), using each task's best accuracy ever observed
      from the moment it was learned onward.  For ``C = 1``, ``F = 0``.

    A model that learns nothing has ``L = ACC = 0`` and therefore also ``F = 0``;
    reporting ``L`` and ``ACC`` alongside ``F`` is required to distinguish
    "remembers everything it learned" from "never learned anything".
    """
    matrix = np.asarray(R, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 1:
        raise ValueError(f"R must be a non-empty square matrix, got shape {matrix.shape}")
    n_tasks = matrix.shape[0]
    diagonal = np.array([matrix[i, i] for i in range(n_tasks)], dtype=float)
    final_column = matrix[:, n_tasks - 1].astype(float)
    if not (np.all(np.isfinite(diagonal)) and np.all(np.isfinite(final_column))):
        raise ValueError("Diagonal and final column of R must be finite")
    learning_accuracy = float(np.mean(diagonal))
    final_average_accuracy = float(np.mean(final_column))
    if n_tasks == 1:
        forgetting = 0.0
    else:
        terms = []
        for i in range(n_tasks - 1):
            segment = matrix[i, i:n_tasks]
            if not np.all(np.isfinite(segment)):
                raise ValueError(f"Row {i} from diagonal to final column must be finite")
            terms.append(float(np.max(segment) - matrix[i, n_tasks - 1]))
        forgetting = float(np.mean(terms))
    return {
        "learning_accuracy": learning_accuracy,
        "final_average_accuracy": final_average_accuracy,
        "forgetting": forgetting,
    }
