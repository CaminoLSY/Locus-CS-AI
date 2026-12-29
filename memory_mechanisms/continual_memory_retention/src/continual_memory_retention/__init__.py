"""Continual memory retention and weight-level sequential learning study."""
from __future__ import annotations

from .metrics import continual_metrics, masked_cross_entropy, panel_a_metrics, retention_by_age_counts
from .models import MODEL_KINDS, MemoryModel, build_model, count_parameters, state_step
from .tasks import (
    Basis,
    PanelABatch,
    PanelAGenerator,
    PanelBBatch,
    PanelBGenerator,
    build_panel_a_sequence,
    build_token_inputs,
    make_basis,
)

__all__ = [
    "MODEL_KINDS",
    "Basis",
    "MemoryModel",
    "PanelABatch",
    "PanelAGenerator",
    "PanelBBatch",
    "PanelBGenerator",
    "build_model",
    "build_panel_a_sequence",
    "build_token_inputs",
    "continual_metrics",
    "count_parameters",
    "make_basis",
    "masked_cross_entropy",
    "panel_a_metrics",
    "retention_by_age_counts",
    "state_step",
]
