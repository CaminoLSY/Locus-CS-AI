"""Training and evaluation loops for Panel A and Panel B."""
from __future__ import annotations

import random

import numpy as np
import torch

from .metrics import (
    continual_metrics,
    masked_cross_entropy,
    panel_a_counts,
    ratio_or_nan,
    retention_by_age_counts,
)
from .models import MemoryModel
from .tasks import (
    Basis,
    PanelABatch,
    PanelAGenerator,
    PanelBBatch,
    PanelBGenerator,
    build_token_inputs,
)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CUDA included when available)."""
    random.seed(seed)
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(requested: str) -> torch.device:
    """Resolve ``cuda`` (with automatic CPU fallback) or ``cpu``."""
    req = str(requested).strip().lower()
    if req == "cpu":
        return torch.device("cpu")
    if req == "cuda" or req.startswith("cuda:"):
        if torch.cuda.is_available():
            return torch.device(req)
        return torch.device("cpu")
    raise ValueError(f"Unsupported device {requested!r}; expected 'cuda' or 'cpu'")


def panel_a_inputs(batch: PanelABatch, basis: Basis, device: torch.device) -> torch.Tensor:
    key_ids = torch.from_numpy(batch.key_ids).to(device=device, dtype=torch.long)
    value_ids = torch.from_numpy(batch.value_ids).to(device=device, dtype=torch.long)
    is_query = torch.from_numpy(batch.is_query).to(device=device, dtype=torch.bool)
    return build_token_inputs(basis, key_ids, value_ids, is_query)


def panel_b_inputs(batch: PanelBBatch, basis: Basis, device: torch.device) -> torch.Tensor:
    key_ids = torch.from_numpy(batch.key_ids).to(device=device, dtype=torch.long)
    value_ids = torch.from_numpy(batch.value_ids).to(device=device, dtype=torch.long)
    is_query = torch.from_numpy(batch.is_query).to(device=device, dtype=torch.bool)
    return build_token_inputs(basis, key_ids, value_ids, is_query)


def make_panel_a_train_batches(
    generator: PanelAGenerator,
    steps: int,
    batch_size: int,
    train_overlaps: list[float],
    seed: int,
) -> list[PanelABatch]:
    """Pre-generate training batches; the overlap is drawn uniformly per batch."""
    if int(steps) < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if len(train_overlaps) < 1:
        raise ValueError("train_overlaps must contain at least one value")
    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(int(steps)):
        overlap = float(train_overlaps[int(rng.integers(0, len(train_overlaps)))])
        batches.append(generator.sample_batch(batch_size, overlap, rng))
    return batches


def make_panel_a_eval_batches(
    generator: PanelAGenerator,
    overlaps: list[float],
    n_batches: int,
    batch_size: int,
    seed: int,
) -> dict[float, list[PanelABatch]]:
    """Held-out evaluation batches keyed by overlap; one RNG stream seeded by ``seed``."""
    if int(n_batches) < 1:
        raise ValueError(f"eval_batches must be >= 1, got {n_batches}")
    rng = np.random.default_rng(seed)
    out: dict[float, list[PanelABatch]] = {}
    for overlap in overlaps:
        key = round(float(overlap), 6)
        if key in out:
            raise ValueError(f"Duplicate evaluation overlap {overlap}")
        generator.m_shared(float(overlap))  # validate range
        out[key] = [generator.sample_batch(batch_size, float(overlap), rng) for _ in range(int(n_batches))]
    return out


def make_panel_b_train_batches(
    generator: PanelBGenerator,
    mappings: np.ndarray,
    steps_per_task: int,
    batch_size: int,
    seed: int,
) -> list[list[PanelBBatch]]:
    """Pre-generate per-task training batches shared across models for a seed."""
    if int(steps_per_task) < 1:
        raise ValueError(f"steps_per_task must be >= 1, got {steps_per_task}")
    rng = np.random.default_rng(seed)
    return [
        [generator.sample_batch(task, batch_size, mappings[task], rng) for _ in range(int(steps_per_task))]
        for task in range(generator.C_w)
    ]


def make_panel_b_eval_batches(
    generator: PanelBGenerator,
    mappings: np.ndarray,
    n_eval_seq: int,
    seed: int,
) -> list[PanelBBatch]:
    """Fixed held-out evaluation sequences for every task, shared across models."""
    if int(n_eval_seq) < 1:
        raise ValueError(f"n_eval_seq must be >= 1, got {n_eval_seq}")
    rng = np.random.default_rng(seed)
    return [
        generator.sample_batch(task, n_eval_seq, mappings[task], rng)
        for task in range(generator.C_w)
    ]


def train_panel_a_model(
    kind: str,
    d: int,
    n_values: int,
    n_layers: int,
    train_batches: list[PanelABatch],
    basis: Basis,
    lr: float,
    device: torch.device,
    seed: int,
    clip_grad_norm: float | None = 1.0,
    log_every: int = 0,
    verbose: bool = False,
) -> MemoryModel:
    """Train one mechanism on a fixed list of Panel A batches with Adam."""
    if not train_batches:
        raise ValueError("train_batches must not be empty")
    set_seed(seed)
    model = MemoryModel(kind, d, n_values, n_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))
    model.train()
    n_steps = len(train_batches)
    for step, batch in enumerate(train_batches):
        inputs = panel_a_inputs(batch, basis, device)
        targets = torch.from_numpy(batch.targets).to(device=device, dtype=torch.long)
        logits = model(inputs)
        loss = masked_cross_entropy(logits, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if clip_grad_norm is not None and float(clip_grad_norm) > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip_grad_norm))
        optimizer.step()
        if verbose and log_every > 0 and ((step + 1) % log_every == 0 or step == 0 or step + 1 == n_steps):
            print(f"    panel_a {kind} step {step + 1}/{n_steps} loss={float(loss.detach().cpu()):.4f}")
    return model


def evaluate_panel_a(
    model: MemoryModel,
    eval_batches_by_overlap: dict[float, list[PanelABatch]],
    basis: Basis,
    device: torch.device,
    age_overlaps: list[float],
    n_ages: int,
) -> tuple[list[dict], list[dict]]:
    """Evaluate a trained model on every overlap and accumulate age-curve counts."""
    model.eval()
    age_keys = {round(float(value), 6) for value in age_overlaps}
    overlap_rows: list[dict] = []
    age_rows: list[dict] = []
    total_fields = (
        "n_queries",
        "n_correct",
        "n_non_overwritten",
        "n_non_overwritten_correct",
        "n_multiwrite_candidates",
        "n_stale_hits",
    )
    with torch.no_grad():
        for overlap, batches in eval_batches_by_overlap.items():
            totals = {field: 0 for field in total_fields}
            age_hits = np.zeros(int(n_ages), dtype=np.int64)
            age_totals = np.zeros(int(n_ages), dtype=np.int64)
            for batch in batches:
                inputs = panel_a_inputs(batch, basis, device)
                pred = model(inputs).argmax(dim=-1).cpu().numpy()
                counts = panel_a_counts(
                    pred,
                    batch.targets,
                    batch.is_query,
                    batch.untouched,
                    batch.multiwrite,
                    batch.prev_class,
                )
                for field in total_fields:
                    totals[field] += counts[field]
                hits, totals_by_age = retention_by_age_counts(
                    pred,
                    batch.targets,
                    batch.is_query,
                    batch.untouched,
                    batch.age,
                    n_ages,
                )
                age_hits += hits
                age_totals += totals_by_age
            overlap_rows.append(
                {
                    "overlap": float(overlap),
                    "latest_value_accuracy": ratio_or_nan(totals["n_correct"], totals["n_queries"]),
                    "accuracy_on_non_overwritten_keys": ratio_or_nan(
                        totals["n_non_overwritten_correct"], totals["n_non_overwritten"]
                    ),
                    "stale_read_rate_on_multiwrite_keys": ratio_or_nan(
                        totals["n_stale_hits"], totals["n_multiwrite_candidates"]
                    ),
                    "n_queries": totals["n_queries"],
                    "n_non_overwritten": totals["n_non_overwritten"],
                    "n_multiwrite_candidates": totals["n_multiwrite_candidates"],
                }
            )
            if overlap in age_keys:
                for age in range(int(n_ages)):
                    age_rows.append(
                        {
                            "overlap": float(overlap),
                            "age": age,
                            "accuracy": ratio_or_nan(int(age_hits[age]), int(age_totals[age])),
                            "n_queries": int(age_totals[age]),
                        }
                    )
    return overlap_rows, age_rows


def evaluate_panel_b_task(
    model: MemoryModel,
    batch: PanelBBatch,
    basis: Basis,
    device: torch.device,
) -> tuple[float, int]:
    """Pooled query accuracy on one task's held-out batch."""
    model.eval()
    with torch.no_grad():
        inputs = panel_b_inputs(batch, basis, device)
        pred = model(inputs).argmax(dim=-1).cpu().numpy()
    mask = batch.targets != -100
    n_queries = int(mask.sum())
    if n_queries == 0:
        raise ValueError("Evaluation batch contains no query positions")
    correct = int((mask & (pred == batch.targets)).sum())
    return float(correct) / float(n_queries), n_queries


def train_panel_b_model(
    kind: str,
    d: int,
    n_values: int,
    n_layers: int,
    generator: PanelBGenerator,
    train_batches: list[list[PanelBBatch]],
    eval_batches: list[PanelBBatch],
    basis: Basis,
    lr: float,
    device: torch.device,
    seed: int,
    clip_grad_norm: float | None = 1.0,
    log_every: int = 0,
    verbose: bool = False,
) -> tuple[MemoryModel, dict[str, float], list[dict]]:
    """Sequentially fine-tune one model on tasks ``0..C_w-1`` without replay.

    A fresh Adam optimizer is created at the start of each task (weights carry over,
    optimizer moments do not).  After finishing task ``j`` the model is evaluated on
    every task ``i <= j`` on the fixed held-out batches.  The returned matrix rows
    are the lower-triangular ``(task_eval, task_trained_up_to)`` accuracy records.
    """
    n_tasks = generator.C_w
    if len(train_batches) != n_tasks or len(eval_batches) != n_tasks:
        raise ValueError("train_batches and eval_batches must provide one entry per task")
    set_seed(seed)
    model = MemoryModel(kind, d, n_values, n_layers).to(device)
    matrix = np.full((n_tasks, n_tasks), np.nan, dtype=float)
    records: list[dict] = []
    for task in range(n_tasks):
        optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))
        model.train()
        batches = train_batches[task]
        n_steps = len(batches)
        for step, batch in enumerate(batches):
            inputs = panel_b_inputs(batch, basis, device)
            targets = torch.from_numpy(batch.targets).to(device=device, dtype=torch.long)
            logits = model(inputs)
            loss = masked_cross_entropy(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if clip_grad_norm is not None and float(clip_grad_norm) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip_grad_norm))
            optimizer.step()
            if verbose and log_every > 0 and ((step + 1) % log_every == 0 or step + 1 == n_steps):
                print(
                    f"    panel_b {kind} task {task} step {step + 1}/{n_steps} "
                    f"loss={float(loss.detach().cpu()):.4f}"
                )
        model.eval()
        for eval_task in range(task + 1):
            accuracy, n_queries = evaluate_panel_b_task(model, eval_batches[eval_task], basis, device)
            matrix[eval_task, task] = accuracy
            records.append(
                {
                    "task_eval": eval_task,
                    "task_trained_up_to": task,
                    "accuracy": accuracy,
                    "n_queries": n_queries,
                }
            )
    metrics = continual_metrics(matrix)
    return model, metrics, records
