from __future__ import annotations

import numpy as np
import pytest
import torch
from continual_memory_retention.metrics import (
    continual_metrics,
    masked_cross_entropy,
    panel_a_metrics,
    retention_by_age_counts,
)


def test_panel_a_metrics_pooled_counts_and_stale_exclusion() -> None:
    pred = np.array([1, 0, 1, 3, 2, 3, 0, 4])
    targets = np.array([1, 2, 3, 3, 2, 0, -100, 1])
    is_query = np.array([True, True, True, True, True, True, False, True])
    untouched = np.array([True, True, False, False, False, False, False, False])
    multiwrite = np.array([False, False, True, True, True, True, False, True])
    prev_class = np.array([-1, -1, 1, 1, 2, 3, -1, 2])
    metrics = panel_a_metrics(pred, targets, is_query, untouched, multiwrite, prev_class)
    assert metrics["n_queries"] == 7
    assert metrics["latest_value_accuracy"] == pytest.approx(3 / 7)
    assert metrics["n_non_overwritten"] == 2
    assert metrics["accuracy_on_non_overwritten_keys"] == pytest.approx(0.5)
    # Position 4 is multi-write but prev == target (2 == 2), so it is excluded.
    assert metrics["n_multiwrite_candidates"] == 4
    assert metrics["stale_read_rate_on_multiwrite_keys"] == pytest.approx(0.5)


def test_retention_by_age_counts_only_untouched_queries() -> None:
    pred = np.array([1, 2, 2, 1, 3, 0])
    targets = np.array([1, 2, 3, 1, 3, 3])
    is_query = np.array([True, True, True, True, True, True])
    untouched = np.array([True, True, True, False, True, True])
    age = np.array([0, 0, 1, 0, 2, 2])
    hits, totals = retention_by_age_counts(pred, targets, is_query, untouched, age, n_ages=3)
    assert totals.tolist() == [2, 1, 2]
    assert hits.tolist() == [2, 0, 1]


def test_continual_metrics_hand_computed_with_non_monotonic_peak() -> None:
    # Task 0 peaks at the intermediate checkpoint j=1 (0.9) before falling to 0.6;
    # a naive (diag - final) definition would underestimate forgetting (0.1 vs 0.3).
    R = np.array(
        [
            [0.5, 0.9, 0.6],
            [np.nan, 0.8, 0.7],
            [np.nan, np.nan, 0.9],
        ]
    )
    metrics = continual_metrics(R)
    assert metrics["learning_accuracy"] == pytest.approx((0.5 + 0.8 + 0.9) / 3)
    assert metrics["final_average_accuracy"] == pytest.approx((0.6 + 0.7 + 0.9) / 3)
    assert metrics["forgetting"] == pytest.approx(((0.9 - 0.6) + (0.8 - 0.7)) / 2)

    R2 = np.array(
        [
            [0.8, 0.6, 0.7],
            [np.nan, 0.9, 0.5],
            [np.nan, np.nan, 0.4],
        ]
    )
    metrics2 = continual_metrics(R2)
    assert metrics2["learning_accuracy"] == pytest.approx((0.8 + 0.9 + 0.4) / 3)
    assert metrics2["final_average_accuracy"] == pytest.approx((0.7 + 0.5 + 0.4) / 3)
    assert metrics2["forgetting"] == pytest.approx(((0.8 - 0.7) + (0.9 - 0.5)) / 2)


def test_zero_learning_has_zero_forgetting_and_shows_why_L_ACC_matter() -> None:
    zero = np.zeros((4, 4))
    metrics = continual_metrics(zero)
    assert metrics["learning_accuracy"] == 0.0
    assert metrics["final_average_accuracy"] == 0.0
    assert metrics["forgetting"] == 0.0
    perfect = np.ones((4, 4))
    perfect_metrics = continual_metrics(perfect)
    assert perfect_metrics == {
        "learning_accuracy": 1.0,
        "final_average_accuracy": 1.0,
        "forgetting": 0.0,
    }
    single = continual_metrics(np.array([[0.7]]))
    assert single["forgetting"] == 0.0
    with pytest.raises(ValueError):
        continual_metrics(np.zeros((2, 3)))
    bad = np.array([[0.5, 0.4], [np.nan, np.nan]])
    with pytest.raises(ValueError):
        continual_metrics(bad)


def test_masked_cross_entropy_ignores_non_query_positions() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 4, requires_grad=True)
    targets = torch.tensor([[-100, -100, 1, 3, -100], [-100, 2, 0, -100, -100]])
    loss = masked_cross_entropy(logits, targets)
    query_logits = torch.stack([logits[0, 2], logits[0, 3], logits[1, 1], logits[1, 2]])
    query_targets = torch.tensor([1, 3, 2, 0])
    expected = torch.nn.functional.cross_entropy(query_logits, query_targets)
    assert torch.allclose(loss, expected, atol=1e-6)
    loss.backward()
    assert logits.grad[0, 0].abs().sum() == 0
    assert logits.grad[0, 1].abs().sum() == 0
    assert logits.grad[1, 4].abs().sum() == 0
    assert logits.grad[0, 2].abs().sum() > 0
    with pytest.raises(ValueError):
        masked_cross_entropy(logits[0], targets)
    with pytest.raises(ValueError):
        masked_cross_entropy(logits, targets[:, :4])
