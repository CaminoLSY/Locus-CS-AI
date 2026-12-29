from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from continual_memory_retention import cli
from continual_memory_retention.cli import compute_code_pin, load_config, main, run, verify_manifest_code_pin

EXPECTED_OUTPUTS = (
    "panel_a_overlap_summary.csv",
    "panel_a_overlap_per_seed.csv",
    "panel_a_retention_by_age.csv",
    "panel_b_summary.csv",
    "panel_b_per_seed.csv",
    "panel_b_accuracy_matrix.csv",
    "panel_a_retention_by_age.png",
    "panel_a_overlap_tradeoff.png",
    "panel_b_continual_learning.png",
    "manifest.json",
)


def test_smoke_cli_end_to_end(tmp_path, study_dir, monkeypatch) -> None:
    monkeypatch.chdir(study_dir)
    out_dir = tmp_path / "smoke_out"
    start = time.perf_counter()
    rc = main(["--config", "configs/smoke.yaml", "--output", str(out_dir), "--quiet"])
    elapsed = time.perf_counter() - start
    assert rc == 0
    assert elapsed < 10.0
    for name in EXPECTED_OUTPUTS:
        assert (out_dir / name).is_file(), f"missing output {name}"
    pngs = sorted(out_dir.glob("*.png"))
    assert [p.name for p in pngs] == [
        "panel_a_overlap_tradeoff.png",
        "panel_a_retention_by_age.png",
        "panel_b_continual_learning.png",
    ]
    for png in pngs:
        data = png.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(data) > 5000

    a_seed = pd.read_csv(out_dir / "panel_a_overlap_per_seed.csv")
    assert list(a_seed.columns) == [
        "model", "seed", "params", "chance", "overlap", "latest_value_accuracy",
        "accuracy_on_non_overwritten_keys", "stale_read_rate_on_multiwrite_keys",
        "n_queries", "n_non_overwritten", "n_multiwrite_candidates",
    ]
    assert len(a_seed) == 4 * 1 * 3
    assert set(a_seed["model"]) == {"linear_additive", "gla_decay", "delta_rule", "gated_delta"}
    assert np.allclose(a_seed["chance"].to_numpy(), 0.25)
    assert int(a_seed.loc[a_seed["overlap"] == 0.0, "n_multiwrite_candidates"].sum()) == 0
    assert a_seed.loc[a_seed["overlap"] == 0.0, "stale_read_rate_on_multiwrite_keys"].isna().all()

    a_summary = pd.read_csv(out_dir / "panel_a_overlap_summary.csv")
    assert len(a_summary) == 4 * 3
    assert (a_summary["n_seeds"] == 1).all()
    assert (a_summary["n_queries_total"] > 0).all()
    for column in ("latest_value_accuracy_std", "accuracy_on_non_overwritten_keys_std"):
        assert a_summary[column].notna().all()

    age = pd.read_csv(out_dir / "panel_a_retention_by_age.csv")
    assert set(age["overlap"]) == {0.0, 0.5}
    assert set(age["age"]) == {0, 1}
    assert len(age) == 4 * 2 * 2
    assert {"accuracy_mean", "accuracy_std", "n_queries_total"}.issubset(age.columns)

    b_seed = pd.read_csv(out_dir / "panel_b_per_seed.csv")
    assert list(b_seed.columns) == [
        "model", "seed", "params", "learning_accuracy", "final_average_accuracy", "forgetting",
    ]
    assert len(b_seed) == 4
    assert b_seed[["learning_accuracy", "final_average_accuracy", "forgetting"]].notna().all().all()
    b_summary = pd.read_csv(out_dir / "panel_b_summary.csv")
    assert len(b_summary) == 4
    b_matrix = pd.read_csv(out_dir / "panel_b_accuracy_matrix.csv")
    assert list(b_matrix.columns) == ["model", "seed", "task_eval", "task_trained_up_to", "accuracy"]
    assert len(b_matrix) == 4 * 3  # 4 models x 1 seed x C(C+1)/2 with C=2
    assert (b_matrix["task_eval"] <= b_matrix["task_trained_up_to"]).all()

    manifest_text = (out_dir / "manifest.json").read_text(encoding="utf-8")
    assert not manifest_text.startswith("\ufeff")
    assert re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", manifest_text) is None
    assert "/Users/" not in manifest_text and "/home/" not in manifest_text
    assert str(tmp_path) not in manifest_text
    manifest = json.loads(manifest_text)
    assert manifest["study"] == "continual_memory_retention"
    assert manifest["device_requested"] == "cpu" and manifest["device_actual"] == "cpu"
    assert manifest["seeds"] == [0]
    assert manifest["torch"] and manifest["python"] and manifest["platform"]
    assert manifest["config"]["panel_a"]["steps"] == 4
    panel_a_counts = manifest["parameter_counts"]["panel_a"]
    panel_b_counts = manifest["parameter_counts"]["panel_b"]
    assert len(panel_a_counts) == 4 and len(set(panel_a_counts.values())) == 1
    assert len(panel_b_counts) == 4 and len(set(panel_b_counts.values())) == 1
    assert panel_a_counts["delta_rule"] == 2 * (2 * 16 + 3 * 16 * 16 + 2 * 17) + 2 * 16 + 16 * 4 + 4
    assert manifest["code_pin"]
    assert verify_manifest_code_pin(out_dir / "manifest.json") is True


def test_smoke_metrics_deterministic_same_seed(tmp_path, study_dir, monkeypatch) -> None:
    monkeypatch.chdir(study_dir)
    config = copy.deepcopy(load_config("configs/smoke.yaml"))
    config["models"] = ["linear_additive", "delta_rule"]
    config["save_figures"] = False
    config["panel_a"]["steps"] = 3
    config["panel_a"]["eval_batches"] = 1
    config["panel_b"]["steps_per_task"] = 3
    config["panel_b"]["n_eval_seq"] = 8
    run(config, output_dir=str(tmp_path / "run_a"), config_path="configs/smoke.yaml", verbose=False)
    run(config, output_dir=str(tmp_path / "run_b"), config_path="configs/smoke.yaml", verbose=False)
    for name in (
        "panel_a_overlap_per_seed.csv",
        "panel_a_overlap_summary.csv",
        "panel_a_retention_by_age.csv",
        "panel_b_per_seed.csv",
        "panel_b_summary.csv",
        "panel_b_accuracy_matrix.csv",
    ):
        first = pd.read_csv(tmp_path / "run_a" / name)
        second = pd.read_csv(tmp_path / "run_b" / name)
        assert len(first) == len(second)
        for column in first.columns:
            if pd.api.types.is_numeric_dtype(first[column]):
                assert np.allclose(
                    first[column].to_numpy(dtype=float),
                    second[column].to_numpy(dtype=float),
                    atol=1e-10,
                    rtol=0,
                    equal_nan=True,
                ), f"non-deterministic column {column} in {name}"
            else:
                assert first[column].tolist() == second[column].tolist()


def test_config_validation_rejects_invalid_inputs(study_dir) -> None:
    base = load_config(study_dir / "configs" / "smoke.yaml")
    cases = []
    bad = copy.deepcopy(base)
    bad["panel_a"]["train_overlaps"] = [0.0, 1.2]
    cases.append(bad)
    bad = copy.deepcopy(base)
    bad["panel_a"]["V_val"] = 1
    cases.append(bad)
    bad = copy.deepcopy(base)
    bad["models"] = ["delta_rule", "mystery_rule"]
    cases.append(bad)
    bad = copy.deepcopy(base)
    bad["panel_a"]["K_shared"] = 99  # M > K_shared and basis oversubscribed
    cases.append(bad)
    bad = copy.deepcopy(base)
    del bad["seeds"]
    cases.append(bad)
    bad = copy.deepcopy(base)
    bad["device"] = "tpu"
    cases.append(bad)
    bad = copy.deepcopy(base)
    bad["panel_a"]["age_overlaps"] = [0.25]
    cases.append(bad)
    for case in cases:
        with pytest.raises(ValueError):
            cli._validate_config(case)
    with pytest.raises(ValueError):
        run(copy.deepcopy(cases[0]), output_dir=str(study_dir / "results_unused"), verbose=False)


def test_code_pin_relative_posix_and_tamper_detection(tmp_path) -> None:
    pin = compute_code_pin()
    assert pin
    for relative, digest in pin.items():
        assert "\\" not in relative and ":" not in relative
        assert not relative.startswith("/") and ".." not in relative.split("/")
        assert relative.startswith("memory_mechanisms/continual_memory_retention/")
        assert len(digest) == 64
        int(digest, 16)
    repo_root = Path(__file__).resolve().parents[3]
    expected = {
        "memory_mechanisms/continual_memory_retention/src/continual_memory_retention/cli.py",
        "memory_mechanisms/continual_memory_retention/src/continual_memory_retention/models.py",
        "memory_mechanisms/continual_memory_retention/src/continual_memory_retention/tasks.py",
        "memory_mechanisms/continual_memory_retention/src/continual_memory_retention/metrics.py",
        "memory_mechanisms/continual_memory_retention/src/continual_memory_retention/train.py",
        "memory_mechanisms/continual_memory_retention/configs/full.yaml",
        "memory_mechanisms/continual_memory_retention/configs/smoke.yaml",
        "memory_mechanisms/continual_memory_retention/pyproject.toml",
    }
    assert expected.issubset(set(pin))
    for relative in expected:
        assert pin[relative] == hashlib.sha256((repo_root / relative).read_bytes()).hexdigest()

    good_path = tmp_path / "good_manifest.json"
    good_path.write_text(json.dumps({"code_pin": pin}), encoding="utf-8")
    assert verify_manifest_code_pin(good_path) is True
    tampered = dict(pin)
    first_key = next(iter(tampered))
    tampered[first_key] = "0" * 64
    bad_path = tmp_path / "bad_manifest.json"
    bad_path.write_text(json.dumps({"code_pin": tampered}), encoding="utf-8")
    with pytest.raises(ValueError):
        verify_manifest_code_pin(bad_path)
    bad_key_path = tmp_path / "bad_key_manifest.json"
    bad_key_path.write_text(json.dumps({"code_pin": {"../outside.py": "0" * 64}}), encoding="utf-8")
    with pytest.raises(ValueError):
        verify_manifest_code_pin(bad_key_path)
