"""Command-line entry point for the continual memory retention study."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from .models import MODEL_KINDS, MemoryModel, count_parameters
from .tasks import PanelAGenerator, PanelBGenerator, make_basis
from .train import (
    evaluate_panel_a,
    make_panel_a_eval_batches,
    make_panel_a_train_batches,
    make_panel_b_eval_batches,
    make_panel_b_train_batches,
    resolve_device,
    train_panel_a_model,
    train_panel_b_model,
)

NAVY = "#1B365D"
TEAL = "#2A7B6F"
TERRA = "#C85A32"
AMBER = "#D49A2A"
SLATE = "#64748B"
INK = "#0F172A"
MUTED = "#64748B"
SPINE = "#475569"
GRID = "#E2E8F0"

MODEL_STYLE = {
    "linear_additive": ("Linear additive", AMBER, "--", "o"),
    "gla_decay": ("GLA (decay)", TERRA, "-.", "s"),
    "delta_rule": ("Delta rule", NAVY, "-", "^"),
    "gated_delta": ("Gated delta", TEAL, ":", "D"),
}
MODEL_SHORT = {
    "linear_additive": "Additive",
    "gla_decay": "GLA",
    "delta_rule": "Delta",
    "gated_delta": "Gated delta",
}

PANEL_A_TRAIN_SEED_OFFSET = 4000
PANEL_A_EVAL_SEED_OFFSET = 1000
PANEL_B_MAP_SEED_OFFSET = 3000
PANEL_B_TRAIN_SEED_OFFSET = 5000
PANEL_B_EVAL_SEED_OFFSET = 2000


def _package_dir() -> Path:
    return Path(__file__).resolve().parent


def _study_dir() -> Path:
    return _package_dir().parents[1]


def _repo_root() -> Path:
    return _package_dir().parents[3]


def _code_pin_files() -> list[Path]:
    package_dir = _package_dir()
    study_dir = _study_dir()
    files: list[Path] = []
    files.extend(sorted(package_dir.glob("*.py")))
    files.extend(sorted((study_dir / "configs").glob("*.yaml")))
    files.append(study_dir / "pyproject.toml")
    files.extend(sorted((study_dir / "tests").glob("*.py")))
    return [path for path in files if path.is_file()]


def compute_code_pin() -> dict[str, str]:
    """SHA-256 of source, config, project, and test files with repo-relative POSIX keys."""
    repo_root = _repo_root().resolve()
    pin: dict[str, str] = {}
    for path in _code_pin_files():
        relative = path.resolve().relative_to(repo_root).as_posix()
        pin[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(sorted(pin.items()))


def verify_manifest_code_pin(manifest_path: str | Path) -> bool:
    """Recompute every code_pin hash from disk and verify repo-relative POSIX keys."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    pin = manifest.get("code_pin")
    if not isinstance(pin, dict) or not pin:
        raise ValueError("manifest has no code_pin mapping")
    repo_root = _repo_root().resolve()
    for relative, digest in pin.items():
        if "\\" in relative or relative.startswith("/") or ":" in relative or ".." in relative.split("/"):
            raise ValueError(f"code_pin key is not a clean repo-relative POSIX path: {relative!r}")
        path = (repo_root / relative).resolve()
        path.relative_to(repo_root)
        if not path.is_file():
            raise ValueError(f"code_pin file missing on disk: {relative}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f"code_pin mismatch for {relative}: manifest {digest} != disk {actual}")
    return True


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=str(_repo_root()),
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def _validate_config(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("Config root must be a mapping")
    required = ("device", "seeds", "d", "n_layers", "models")
    for key in required:
        if key not in config:
            raise ValueError(f"Missing top-level config key: {key}")
    models = list(config["models"])
    if not models:
        raise ValueError("models must not be empty")
    for kind in models:
        if kind not in MODEL_KINDS:
            raise ValueError(f"Unknown model kind in config: {kind!r}; expected one of {MODEL_KINDS}")
    seeds = list(config["seeds"])
    if not seeds:
        raise ValueError("seeds must not be empty")
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"Seeds must be integers, got {seed!r}")
    device_requested = str(config["device"]).strip().lower()
    if not (device_requested in ("cpu", "cuda") or device_requested.startswith("cuda:")):
        raise ValueError(f"Unsupported device in config: {config['device']!r}; expected 'cuda' or 'cpu'")
    d = int(config["d"])
    n_layers = int(config["n_layers"])
    if d < 4:
        raise ValueError(f"d must be >= 4, got {d}")
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if "clip_grad_norm" in config and config["clip_grad_norm"] is not None:
        if float(config["clip_grad_norm"]) <= 0:
            raise ValueError("clip_grad_norm must be positive or null")

    panel_a = config.get("panel_a", {})
    if not isinstance(panel_a, dict):
        raise ValueError("panel_a must be a mapping")
    if panel_a.get("enabled", True):
        keys = ("C", "M", "n_q", "K_shared", "K_priv", "V_val", "train_overlaps", "overlaps_eval", "steps",
                "batch_size", "lr", "eval_batches")
        for key in keys:
            if key not in panel_a:
                raise ValueError(f"Missing panel_a config key: {key}")
        gen = PanelAGenerator(
            int(panel_a["C"]), int(panel_a["M"]), int(panel_a["n_q"]),
            int(panel_a["K_shared"]), int(panel_a["K_priv"]), int(panel_a["V_val"]),
        )
        make_basis(d, gen.n_keys, int(panel_a["V_val"]), seed=int(panel_a.get("basis_seed", 12345)))
        if int(panel_a["steps"]) < 1 or int(panel_a["batch_size"]) < 1 or int(panel_a["eval_batches"]) < 1:
            raise ValueError("panel_a steps, batch_size, and eval_batches must be >= 1")
        if float(panel_a["lr"]) <= 0:
            raise ValueError("panel_a lr must be positive")
        train_overlaps = [float(x) for x in panel_a["train_overlaps"]]
        eval_overlaps = [float(x) for x in panel_a["overlaps_eval"]]
        age_overlaps = [float(x) for x in panel_a.get("age_overlaps", [0.0])]
        if not train_overlaps or not eval_overlaps:
            raise ValueError("panel_a train_overlaps and overlaps_eval must not be empty")
        for value in train_overlaps + eval_overlaps + age_overlaps:
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"overlap values must lie in [0, 1], got {value}")
        eval_keys = {round(x, 6) for x in eval_overlaps}
        for value in age_overlaps:
            if round(value, 6) not in eval_keys:
                raise ValueError(f"panel_a age overlap {value} is not in overlaps_eval")

    panel_b = config.get("panel_b", {})
    if not isinstance(panel_b, dict):
        raise ValueError("panel_b must be a mapping")
    if panel_b.get("enabled", True):
        keys = ("C_w", "K_task", "M_b", "n_qb", "V_val", "steps_per_task", "batch_size", "lr", "n_eval_seq")
        for key in keys:
            if key not in panel_b:
                raise ValueError(f"Missing panel_b config key: {key}")
        gen_b = PanelBGenerator(
            int(panel_b["C_w"]), int(panel_b["K_task"]), int(panel_b["M_b"]),
            int(panel_b["n_qb"]), int(panel_b["V_val"]),
        )
        make_basis(d, gen_b.n_keys, int(panel_b["V_val"]), seed=int(panel_b.get("basis_seed", 12345)))
        if int(panel_b["steps_per_task"]) < 1 or int(panel_b["batch_size"]) < 1 or int(panel_b["n_eval_seq"]) < 1:
            raise ValueError("panel_b steps_per_task, batch_size, and n_eval_seq must be >= 1")
        if float(panel_b["lr"]) <= 0:
            raise ValueError("panel_b lr must be positive")


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    _validate_config(config)
    return config


def _ordered_frame(frame: pd.DataFrame, models: list[str], sort_by: list[str]) -> pd.DataFrame:
    out = frame.copy()
    out["model"] = pd.Categorical(out["model"], categories=models, ordered=True)
    out = out.sort_values(["model", *sort_by]).reset_index(drop=True)
    out["model"] = out["model"].astype(str)
    return out


def _mean_std(values: pd.Series) -> tuple[float, float]:
    clean = values.astype(float)
    count = int(clean.notna().sum())
    if count == 0:
        return float("nan"), float("nan")
    mean = float(clean.mean())
    std = float(clean.std(ddof=1)) if count > 1 else 0.0
    return mean, std


def _summarize_panel_a(per_seed: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for (model, overlap), group in per_seed.groupby(["model", "overlap"], sort=False):
        row: dict[str, object] = {
            "model": model,
            "overlap": float(overlap),
            "chance": float(group["chance"].iloc[0]),
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in (
            "latest_value_accuracy",
            "accuracy_on_non_overwritten_keys",
            "stale_read_rate_on_multiwrite_keys",
        ):
            mean, std = _mean_std(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        row["n_queries_total"] = int(group["n_queries"].sum())
        row["n_non_overwritten_total"] = int(group["n_non_overwritten"].sum())
        row["n_multiwrite_candidates_total"] = int(group["n_multiwrite_candidates"].sum())
        rows.append(row)
    summary = pd.DataFrame(rows)
    return _ordered_frame(summary, models, ["overlap"])


def _summarize_age(age_per_seed: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for (model, overlap, age), group in age_per_seed.groupby(["model", "overlap", "age"], sort=False):
        mean, std = _mean_std(group["accuracy"])
        rows.append(
            {
                "model": model,
                "overlap": float(overlap),
                "age": int(age),
                "accuracy_mean": mean,
                "accuracy_std": std,
                "n_seeds": int(group["seed"].nunique()),
                "n_queries_mean": float(group["n_queries"].mean()),
                "n_queries_total": int(group["n_queries"].sum()),
            }
        )
    summary = pd.DataFrame(rows)
    return _ordered_frame(summary, models, ["overlap", "age"])


def _summarize_panel_b(per_seed: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for model, group in per_seed.groupby("model", sort=False):
        row: dict[str, object] = {
            "model": model,
            "params": int(group["params"].iloc[0]),
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in ("learning_accuracy", "final_average_accuracy", "forgetting"):
            mean, std = _mean_std(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        rows.append(row)
    summary = pd.DataFrame(rows)
    return _ordered_frame(summary, models, [])


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": SPINE,
            "axes.linewidth": 0.85,
            "xtick.color": SPINE,
            "ytick.color": SPINE,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
        }
    )


def _style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def _legend_label(model: str) -> str:
    return MODEL_STYLE.get(model, (model, NAVY, "-", "o"))[0]


def _seed_phrase(n_seeds: int) -> str:
    return "1 seed" if int(n_seeds) == 1 else f"{int(n_seeds)} seeds"


def _save_retention_figure(
    age_summary: pd.DataFrame, out_dir: Path, overlap: float = 0.0, chance: float = 1.0 / 16.0
) -> None:
    _apply_style()
    subset = age_summary[np.isclose(age_summary["overlap"].astype(float), float(overlap), atol=1e-6)]
    if subset.empty:
        return
    models_present = [m for m in MODEL_STYLE if m in set(subset["model"])]
    for model in set(subset["model"]):
        if model not in models_present:
            models_present.append(model)
    n_seeds = int(subset["n_seeds"].max())
    fig, ax = plt.subplots(figsize=(8.4, 4.6), facecolor="#FFFFFF")
    _style_axis(ax, grid_axis="y")
    ages_all = sorted(subset["age"].astype(int).unique())
    for model in models_present:
        group = subset[subset["model"] == model].sort_values("age")
        label, color, linestyle, marker = MODEL_STYLE.get(model, (model, NAVY, "-", "o"))
        x = group["age"].astype(float).to_numpy()
        y = group["accuracy_mean"].astype(float).to_numpy()
        sd = group["accuracy_std"].fillna(0.0).astype(float).to_numpy()
        ax.plot(
            x, y, label=label, color=color, linestyle=linestyle, linewidth=2.0,
            marker=marker, markersize=5.6, markeredgecolor="#FFFFFF", markeredgewidth=0.7, zorder=3,
        )
        ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.13, linewidth=0, zorder=2)
    chance_handle = ax.axhline(chance, color=SLATE, linestyle="--", linewidth=1.0, zorder=1)
    ax.set_xticks(ages_all)
    ax.set_xlim(min(ages_all) - 0.25, max(ages_all) + 0.25)
    ax.set_ylim(-0.02, 1.06)
    ax.set_xlabel("Binding age (blocks since the single write)", fontsize=9.5, labelpad=6)
    ax.set_ylabel("Accuracy on untouched keys", fontsize=9.5, labelpad=6)
    ax.set_title("In-context retention by binding age", loc="left", fontsize=11.0, fontweight="bold", pad=10)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(chance_handle)
    labels.append(f"Chance ({chance:.4f})")
    fig.text(
        0.012, 0.955,
        f"Panel A · overlap = {overlap:.1f} · never-overwritten keys · mean ± SD over {_seed_phrase(n_seeds)}",
        ha="left", fontsize=8.8, color=MUTED,
    )
    fig.suptitle(
        "Retention of single-write bindings across mechanisms",
        x=0.012, ha="left", y=1.005, fontsize=11.8, fontweight="bold", color=INK,
    )
    fig.subplots_adjust(left=0.095, right=0.985, top=0.865, bottom=0.215)
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=5, frameon=False,
        fontsize=8.2, columnspacing=0.9, handlelength=2.0,
    )
    fig.savefig(out_dir / "panel_a_retention_by_age.png", dpi=240, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def _save_overlap_figure(overlap_summary: pd.DataFrame, out_dir: Path, chance: float) -> None:
    _apply_style()
    if overlap_summary.empty:
        return
    models_present = [m for m in MODEL_STYLE if m in set(overlap_summary["model"])]
    for model in set(overlap_summary["model"]):
        if model not in models_present:
            models_present.append(model)
    n_seeds = int(overlap_summary["n_seeds"].max())
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), facecolor="#FFFFFF")
    for ax in axes:
        _style_axis(ax, grid_axis="y")
    ticks = sorted(overlap_summary["overlap"].astype(float).unique())

    for model in models_present:
        group = overlap_summary[overlap_summary["model"] == model].sort_values("overlap")
        label, color, linestyle, marker = MODEL_STYLE.get(model, (model, NAVY, "-", "o"))
        x = group["overlap"].astype(float).to_numpy()
        for ax, metric in (
            (axes[0], "latest_value_accuracy"),
            (axes[1], "stale_read_rate_on_multiwrite_keys"),
        ):
            y = group[f"{metric}_mean"].astype(float).to_numpy()
            sd = group[f"{metric}_std"].fillna(0.0).astype(float).to_numpy()
            valid = np.isfinite(y)
            if not np.any(valid):
                continue
            ax.plot(
                x[valid], y[valid], label=label, color=color, linestyle=linestyle, linewidth=2.0,
                marker=marker, markersize=5.6, markeredgecolor="#FFFFFF", markeredgewidth=0.7, zorder=3,
            )
            ax.fill_between(
                x[valid], y[valid] - sd[valid], y[valid] + sd[valid], color=color, alpha=0.13, linewidth=0, zorder=2
            )

    axes[0].axhline(chance, color=SLATE, linestyle="--", linewidth=1.0, zorder=1)
    axes[0].text(
        float(ticks[-1]), chance + 0.025, f"chance = {chance:.4f}", ha="right", va="bottom",
        fontsize=8.2, color=MUTED,
    )
    axes[0].set_ylim(-0.02, 1.06)
    axes[1].set_ylim(-0.03, 1.06)
    axes[1].text(
        0.02, 0.965, "no multi-write keys at overlap = 0", transform=axes[1].transAxes,
        ha="left", va="top", fontsize=8.2, color=MUTED,
    )
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_xlim(min(ticks) - 0.04, max(ticks) + 0.04)
        ax.set_xlabel("Overlap (fraction of writes from shared key pool)", fontsize=9.2, labelpad=6)
    axes[0].set_ylabel("Latest-value accuracy", fontsize=9.5, labelpad=6)
    axes[1].set_ylabel("Stale-read rate on multi-write keys", fontsize=9.5, labelpad=6)
    axes[0].set_title("Latest-value accuracy", loc="left", fontsize=10.8, fontweight="bold", pad=9)
    axes[1].set_title("Stale-read rate on overwritten keys", loc="left", fontsize=10.8, fontweight="bold", pad=9)
    fig.suptitle(
        "Selective overwrite across shared/private key mixtures",
        x=0.012, ha="left", y=1.005, fontsize=11.8, fontweight="bold", color=INK,
    )
    fig.text(
        0.012, 0.955,
        f"Panel A · held-out evaluation · mean ± SD over {_seed_phrase(n_seeds)}"
        " · overlap 0.25/0.75 are held-out mixtures",
        ha="left", fontsize=8.8, color=MUTED,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.075, right=0.985, top=0.835, bottom=0.235, wspace=0.26)
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=4, frameon=False,
        fontsize=8.8, columnspacing=1.4, handlelength=2.4,
    )
    fig.savefig(out_dir / "panel_a_overlap_tradeoff.png", dpi=240, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def _save_panel_b_figure(panel_b_summary: pd.DataFrame, out_dir: Path, n_tasks: int = 6) -> None:
    _apply_style()
    if panel_b_summary.empty:
        return
    n_seeds = int(panel_b_summary["n_seeds"].max())
    models_present = [m for m in MODEL_STYLE if m in set(panel_b_summary["model"])]
    for model in set(panel_b_summary["model"]):
        if model not in models_present:
            models_present.append(model)
    ordered = panel_b_summary.set_index("model").loc[models_present].reset_index()
    labels = [_legend_label(m) for m in ordered["model"]]
    x = np.arange(len(ordered))
    width = 0.36

    fig, axes = plt.subplots(
        1, 2, figsize=(10.8, 4.5), facecolor="#FFFFFF", gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    for ax in axes:
        _style_axis(ax, grid_axis="y")

    ax = axes[0]
    learn_mean = ordered["learning_accuracy_mean"].astype(float).to_numpy()
    learn_std = ordered["learning_accuracy_std"].fillna(0.0).astype(float).to_numpy()
    acc_mean = ordered["final_average_accuracy_mean"].astype(float).to_numpy()
    acc_std = ordered["final_average_accuracy_std"].fillna(0.0).astype(float).to_numpy()
    b1 = ax.bar(
        x - width / 2, learn_mean, width, yerr=learn_std, color=NAVY, alpha=0.92,
        error_kw={"ecolor": INK, "elinewidth": 1.1, "capsize": 3}, zorder=3, label="Learning accuracy L",
    )
    b2 = ax.bar(
        x + width / 2, acc_mean, width, yerr=acc_std, color=TEAL, alpha=0.92,
        error_kw={"ecolor": INK, "elinewidth": 1.1, "capsize": 3}, zorder=3, label="Final average accuracy ACC",
    )
    for bars, means, stds in ((b1, learn_mean, learn_std), (b2, acc_mean, acc_std)):
        for rect, mean, std in zip(bars, means, stds):
            ax.text(
                rect.get_x() + rect.get_width() / 2, min(1.0, mean + std) + 0.025, f"{mean:.3f}",
                ha="center", va="bottom", fontsize=8.4, color=INK, fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.0)
    ax.set_ylim(0.0, 1.16)
    ax.set_ylabel("Accuracy", fontsize=9.5, labelpad=6)
    ax.set_title("Learning accuracy L and final accuracy ACC", loc="left", fontsize=10.8, fontweight="bold", pad=9)

    ax = axes[1]
    forget_mean = ordered["forgetting_mean"].astype(float).to_numpy()
    forget_std = ordered["forgetting_std"].fillna(0.0).astype(float).to_numpy()
    bars = ax.bar(
        x, forget_mean, 0.56, yerr=forget_std, color=TERRA, alpha=0.92,
        error_kw={"ecolor": INK, "elinewidth": 1.1, "capsize": 3}, zorder=3,
    )
    f_max = float(np.nanmax(forget_mean + forget_std)) if len(forget_mean) else 0.0
    f_ylim = max(1.05, f_max * 1.32, 0.2)
    for rect, mean, std in zip(bars, forget_mean, forget_std):
        ax.text(
            rect.get_x() + rect.get_width() / 2, mean + std + f_ylim * 0.025, f"{mean:.3f}",
            ha="center", va="bottom", fontsize=8.4, color=INK, fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_SHORT.get(m, _legend_label(m)) for m in ordered["model"]], fontsize=8.8)
    ax.set_ylim(0.0, f_ylim)
    ax.set_ylabel("Forgetting F (lower is better)", fontsize=9.5, labelpad=6)
    ax.set_title("Forgetting F after the final task", loc="left", fontsize=10.8, fontweight="bold", pad=9)

    fig.suptitle(
        "Weight-level sequential learning without replay",
        x=0.012, ha="left", y=1.005, fontsize=11.8, fontweight="bold", color=INK,
    )
    fig.text(
        0.012, 0.955,
        f"Panel B · {n_tasks} disjoint-key tasks learned sequentially · mean ± SD over {_seed_phrase(n_seeds)}"
        " · compare F only together with L and ACC",
        ha="left", fontsize=8.8, color=MUTED,
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.835, bottom=0.275, wspace=0.24)
    fig.legend(
        handles=[b1, b2], labels=["Learning accuracy L", "Final average accuracy ACC"],
        loc="lower center", bbox_to_anchor=(0.36, 0.012), ncol=2, frameon=False,
        fontsize=8.8, columnspacing=1.6, handlelength=1.6,
    )
    fig.savefig(out_dir / "panel_b_continual_learning.png", dpi=240, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def _run_panel_a(
    config: dict,
    seeds: list[int],
    models: list[str],
    device: torch.device,
    out_dir: Path,
    verbose: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = config["panel_a"]
    d = int(config["d"])
    n_layers = int(config["n_layers"])
    clip = config.get("clip_grad_norm", 1.0)
    generator = PanelAGenerator(
        int(cfg["C"]), int(cfg["M"]), int(cfg["n_q"]), int(cfg["K_shared"]), int(cfg["K_priv"]), int(cfg["V_val"])
    )
    v_val = int(cfg["V_val"])
    basis = make_basis(d, generator.n_keys, v_val, seed=int(cfg.get("basis_seed", 12345))).to(device)
    steps = int(cfg["steps"])
    batch_size = int(cfg["batch_size"])
    lr = float(cfg["lr"])
    n_eval_batches = int(cfg["eval_batches"])
    train_overlaps = [float(x) for x in cfg["train_overlaps"]]
    eval_overlaps = [float(x) for x in cfg["overlaps_eval"]]
    age_overlaps = [float(x) for x in cfg.get("age_overlaps", [0.0])]
    params = {kind: count_parameters(MemoryModel(kind, d, v_val, n_layers)) for kind in models}
    chance = 1.0 / float(v_val)
    per_seed_rows: list[dict] = []
    age_per_seed_rows: list[dict] = []
    for seed in seeds:
        train_batches = make_panel_a_train_batches(
            generator, steps, batch_size, train_overlaps, seed=PANEL_A_TRAIN_SEED_OFFSET + seed
        )
        eval_batches = make_panel_a_eval_batches(
            generator, eval_overlaps, n_eval_batches, batch_size, seed=PANEL_A_EVAL_SEED_OFFSET + seed
        )
        for kind in models:
            model = train_panel_a_model(
                kind, d, v_val, n_layers, train_batches, basis, lr, device, seed,
                clip_grad_norm=clip,
            )
            overlap_rows, age_rows = evaluate_panel_a(
                model, eval_batches, basis, device, age_overlaps, n_ages=generator.C
            )
            for row in overlap_rows:
                per_seed_rows.append(
                    {"model": kind, "seed": seed, "params": params[kind], "chance": chance, **row}
                )
            for row in age_rows:
                age_per_seed_rows.append({"model": kind, "seed": seed, **row})
            if verbose:
                brief = " ".join(f"{r['overlap']:.2f}:{r['latest_value_accuracy']:.3f}" for r in overlap_rows)
                print(f"  [panel_a] seed={seed} model={kind} latest_acc[{brief}]")
    per_seed = _ordered_frame(pd.DataFrame(per_seed_rows), models, ["seed", "overlap"])
    age_per_seed = pd.DataFrame(age_per_seed_rows)
    summary = _summarize_panel_a(per_seed, models)
    age_summary = _summarize_age(age_per_seed, models)
    per_seed.to_csv(out_dir / "panel_a_overlap_per_seed.csv", index=False)
    summary.to_csv(out_dir / "panel_a_overlap_summary.csv", index=False)
    age_summary.to_csv(out_dir / "panel_a_retention_by_age.csv", index=False)
    if config.get("save_figures", True) and cfg.get("save_figures", True):
        _save_retention_figure(age_summary, out_dir, overlap=0.0, chance=chance)
        _save_overlap_figure(summary, out_dir, chance=chance)
    return per_seed, summary, age_summary


def _run_panel_b(
    config: dict,
    seeds: list[int],
    models: list[str],
    device: torch.device,
    out_dir: Path,
    verbose: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = config["panel_b"]
    d = int(config["d"])
    n_layers = int(config["n_layers"])
    clip = config.get("clip_grad_norm", 1.0)
    generator = PanelBGenerator(
        int(cfg["C_w"]), int(cfg["K_task"]), int(cfg["M_b"]), int(cfg["n_qb"]), int(cfg["V_val"])
    )
    v_val = int(cfg["V_val"])
    basis = make_basis(d, generator.n_keys, v_val, seed=int(cfg.get("basis_seed", 12345))).to(device)
    steps_per_task = int(cfg["steps_per_task"])
    batch_size = int(cfg["batch_size"])
    lr = float(cfg["lr"])
    n_eval_seq = int(cfg["n_eval_seq"])
    params = {kind: count_parameters(MemoryModel(kind, d, v_val, n_layers)) for kind in models}
    matrix_rows: list[dict] = []
    per_seed_rows: list[dict] = []
    for seed in seeds:
        mappings = generator.make_mappings(seed=PANEL_B_MAP_SEED_OFFSET + seed)
        train_batches = make_panel_b_train_batches(
            generator, mappings, steps_per_task, batch_size, seed=PANEL_B_TRAIN_SEED_OFFSET + seed
        )
        eval_batches = make_panel_b_eval_batches(
            generator, mappings, n_eval_seq, seed=PANEL_B_EVAL_SEED_OFFSET + seed
        )
        for kind in models:
            _, metrics, records = train_panel_b_model(
                kind, d, v_val, n_layers, generator, train_batches, eval_batches, basis, lr, device, seed,
                clip_grad_norm=clip,
            )
            for record in records:
                matrix_rows.append(
                    {
                        "model": kind,
                        "seed": seed,
                        "task_eval": int(record["task_eval"]),
                        "task_trained_up_to": int(record["task_trained_up_to"]),
                        "accuracy": float(record["accuracy"]),
                    }
                )
            per_seed_rows.append({"model": kind, "seed": seed, "params": params[kind], **metrics})
            if verbose:
                print(
                    f"  [panel_b] seed={seed} model={kind} L={metrics['learning_accuracy']:.3f} "
                    f"ACC={metrics['final_average_accuracy']:.3f} F={metrics['forgetting']:.3f}"
                )
    per_seed = _ordered_frame(pd.DataFrame(per_seed_rows), models, ["seed"])
    matrix = _ordered_frame(pd.DataFrame(matrix_rows), models, ["seed", "task_trained_up_to", "task_eval"])
    summary = _summarize_panel_b(per_seed, models)
    per_seed.to_csv(out_dir / "panel_b_per_seed.csv", index=False)
    matrix.to_csv(out_dir / "panel_b_accuracy_matrix.csv", index=False)
    summary.to_csv(out_dir / "panel_b_summary.csv", index=False)
    if config.get("save_figures", True) and cfg.get("save_figures", True):
        _save_panel_b_figure(summary, out_dir, n_tasks=generator.C_w)
    return per_seed, summary, matrix


def run(
    config: dict,
    output_dir: str | None = None,
    config_path: str | None = None,
    verbose: bool = True,
) -> dict:
    """Run enabled panels, write CSV/PNG outputs and a hash-pinned manifest."""
    _validate_config(config)
    out_dir = Path(output_dir or config.get("output_dir", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in config["seeds"]]
    models = list(config["models"])
    d = int(config["d"])
    n_layers = int(config["n_layers"])
    device_requested = str(config.get("device", "cpu"))
    device = resolve_device(device_requested)

    t_start = time.perf_counter()
    runtime_a = 0.0
    runtime_b = 0.0
    panel_a_outputs: dict[str, pd.DataFrame] = {}
    panel_b_outputs: dict[str, pd.DataFrame] = {}
    parameter_counts: dict[str, dict[str, int]] = {}

    if config.get("panel_a", {}).get("enabled", True):
        if verbose:
            print(f"Panel A: models={models} seeds={seeds} d={d} device={device}")
        t0 = time.perf_counter()
        per_seed_a, summary_a, age_a = _run_panel_a(config, seeds, models, device, out_dir, verbose)
        runtime_a = time.perf_counter() - t0
        if verbose:
            print(f"Panel A done in {runtime_a:.1f}s (indicative)")
        panel_a_outputs = {
            "panel_a_overlap_per_seed": per_seed_a,
            "panel_a_overlap_summary": summary_a,
            "panel_a_retention_by_age": age_a,
        }
        parameter_counts["panel_a"] = {
            kind: count_parameters(MemoryModel(kind, d, int(config["panel_a"]["V_val"]), n_layers))
            for kind in models
        }
    if config.get("panel_b", {}).get("enabled", True):
        if verbose:
            print(f"Panel B: models={models} seeds={seeds} d={d} device={device}")
        t0 = time.perf_counter()
        per_seed_b, summary_b, matrix_b = _run_panel_b(config, seeds, models, device, out_dir, verbose)
        runtime_b = time.perf_counter() - t0
        if verbose:
            print(f"Panel B done in {runtime_b:.1f}s (indicative)")
        panel_b_outputs = {
            "panel_b_per_seed": per_seed_b,
            "panel_b_summary": summary_b,
            "panel_b_accuracy_matrix": matrix_b,
        }
        parameter_counts["panel_b"] = {
            kind: count_parameters(MemoryModel(kind, d, int(config["panel_b"]["V_val"]), n_layers))
            for kind in models
        }
    total_runtime = time.perf_counter() - t_start

    config_name = Path(config_path).name if config_path else "config"
    if config_path and not Path(config_path).is_absolute():
        config_label = Path(config_path).as_posix()
    else:
        config_label = config_name
    device_actual = device.type
    device_name = "cpu"
    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(device.index if device.index is not None else 0)
    manifest = {
        "study": "continual_memory_retention",
        "config_name": config_name,
        "command": f"python -m continual_memory_retention.cli --config {config_label} --output {out_dir.name}",
        "date_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device_requested": device_requested,
        "device_actual": device_actual,
        "device_name": device_name,
        "seeds": seeds,
        "models": models,
        "d": d,
        "n_layers": n_layers,
        "parameter_counts": parameter_counts,
        "runtimes_seconds_indicative": {
            "panel_a": round(float(runtime_a), 3),
            "panel_b": round(float(runtime_b), 3),
            "total": round(float(total_runtime), 3),
        },
        "timing_note": "Indicative wall-clock seconds recorded during this accuracy run; not a timing benchmark.",
        "config": config,
        "code_pin": compute_code_pin(),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verify_manifest_code_pin(manifest_path)
    return {
        "manifest_path": manifest_path,
        "manifest": manifest,
        "panel_a_outputs": panel_a_outputs,
        "panel_b_outputs": panel_b_outputs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    run(config, output_dir=args.output, config_path=args.config, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
