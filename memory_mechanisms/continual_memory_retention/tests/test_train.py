from __future__ import annotations

import numpy as np
import torch
from continual_memory_retention.metrics import continual_metrics
from continual_memory_retention.tasks import PanelBGenerator, make_basis
from continual_memory_retention.train import (
    make_panel_b_eval_batches,
    make_panel_b_train_batches,
    resolve_device,
    train_panel_b_model,
)


def test_resolve_device_falls_back_or_cpu() -> None:
    assert resolve_device("cpu").type == "cpu"
    resolved = resolve_device("cuda")
    if torch.cuda.is_available():
        assert resolved.type == "cuda"
    else:
        assert resolved.type == "cpu"
    try:
        resolve_device("mps")
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported device should raise ValueError")


def test_panel_b_training_records_are_lower_triangular_and_consistent() -> None:
    generator = PanelBGenerator(C_w=3, K_task=2, M_b=1, n_qb=2, V_val=2)
    basis = make_basis(d=12, n_keys=generator.n_keys, n_values=generator.V_val, seed=12345)
    mappings = generator.make_mappings(seed=7)
    train_batches = make_panel_b_train_batches(generator, mappings, steps_per_task=2, batch_size=4, seed=8)
    eval_batches = make_panel_b_eval_batches(generator, mappings, n_eval_seq=4, seed=9)
    device = resolve_device("cpu")
    model, metrics, records = train_panel_b_model(
        kind="delta_rule",
        d=12,
        n_values=generator.V_val,
        n_layers=1,
        generator=generator,
        train_batches=train_batches,
        eval_batches=eval_batches,
        basis=basis,
        lr=0.003,
        device=device,
        seed=0,
        clip_grad_norm=1.0,
    )
    assert len(records) == 3 * 4 // 2
    assert sum(p.numel() for p in model.parameters()) > 0
    matrix = np.full((3, 3), np.nan)
    for record in records:
        i = int(record["task_eval"])
        j = int(record["task_trained_up_to"])
        assert j >= i
        matrix[i, j] = float(record["accuracy"])
        assert 0.0 <= record["accuracy"] <= 1.0
        assert record["n_queries"] == 4 * 2
    expected = continual_metrics(matrix)
    for key, value in expected.items():
        assert abs(metrics[key] - value) < 1e-12
