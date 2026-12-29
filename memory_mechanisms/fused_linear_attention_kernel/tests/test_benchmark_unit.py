"""CPU-safe unit tests for benchmark helpers, atomic result writes, and code pinning."""
import csv
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from fused_linear_attention_kernel import benchmark as bm
from fused_linear_attention_kernel._io import (
    atomic_write_bytes,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
)
from fused_linear_attention_kernel.benchmark import (
    analytic_state_hbm_bytes,
    collect_code_pin,
    load_config,
    speedup,
    summarize_trials,
)

STUDY_ROOT = Path(__file__).resolve().parents[1]


def test_atomic_write_text_and_json_replace_existing(tmp_path):
    target = tmp_path / "nested" / "summary.json"
    atomic_write_text(target, '{"old": true}\n')
    assert json.loads(target.read_text(encoding="utf-8")) == {"old": True}
    payload = {"name": "run", "values": [1, 2.5, None], "flag": True}
    atomic_write_json(target, payload)
    assert json.loads(target.read_text(encoding="utf-8")) == payload
    assert target.read_text(encoding="utf-8").endswith("\n")
    assert not list(target.parent.glob(".tmp-*"))
    binary = tmp_path / "nested" / "blob.bin"
    atomic_write_bytes(binary, b"first")
    atomic_write_bytes(binary, b"second")
    assert binary.read_bytes() == b"second"
    assert not list(target.parent.glob(".tmp-*"))


def test_atomic_write_csv_roundtrip(tmp_path):
    target = tmp_path / "table.csv"
    fields = ["method", "median_ms", "status"]
    rows = [
        {"method": "eager", "median_ms": 1.25, "status": "ok"},
        {"method": "cuda", "median_ms": 0.5, "status": "ok"},
    ]
    atomic_write_csv(target, fields, rows)
    with open(target, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == fields
        loaded = list(reader)
    assert loaded == [
        {"method": "eager", "median_ms": "1.25", "status": "ok"},
        {"method": "cuda", "median_ms": "0.5", "status": "ok"},
    ]
    assert "\r\n" not in target.read_text(encoding="utf-8")
    assert not list(tmp_path.glob(".tmp-*"))


def test_atomic_write_cleans_up_temp_file_on_failure(tmp_path):
    target = tmp_path / "manifest.json"
    atomic_write_text(target, '{"kept": 1}\n')
    with pytest.raises(TypeError):
        atomic_write_json(target, {"bad": object()})
    assert target.read_text(encoding="utf-8") == '{"kept": 1}\n'
    assert sorted(p.name for p in tmp_path.iterdir()) == ["manifest.json"]


def test_summarize_trials_and_speedup_definitions():
    stats = summarize_trials([5.0, 1.0, 2.0, 4.0, 3.0])
    assert stats["median_ms"] == pytest.approx(3.0)
    assert stats["q25_ms"] == pytest.approx(2.0)
    assert stats["q75_ms"] == pytest.approx(4.0)
    assert stats["iqr_ms"] == pytest.approx(2.0)
    assert stats["mean_ms"] == pytest.approx(3.0)
    with pytest.raises(ValueError):
        summarize_trials([])

    assert speedup(10.0, 2.0) == pytest.approx(5.0)
    assert math.isnan(speedup(float("nan"), 2.0))
    assert math.isnan(speedup(10.0, 0.0))
    assert math.isnan(speedup(10.0, float("inf")))


def test_analytic_state_hbm_bytes():
    b, h, t, dk, dv = 4, 8, 128, 64, 64
    expected = 2 * b * h * t * dk * dv * 4
    assert analytic_state_hbm_bytes("eager_torch", b, h, t, dk, dv) == expected
    assert analytic_state_hbm_bytes("torch_compile", b, h, t, dk, dv) == expected
    assert analytic_state_hbm_bytes("cuda_graph", b, h, t, dk, dv) == expected
    assert analytic_state_hbm_bytes("cuda_fused", b, h, t, dk, dv) == 0


def test_collect_code_pin_uses_relative_posix_paths():
    config = STUDY_ROOT / "configs" / "smoke.yaml"
    pin = collect_code_pin(config)
    assert pin
    for key, digest in pin.items():
        assert not key.startswith("/")
        assert ":" not in key
        assert "\\" not in key
        assert not re.match(r"^[A-Za-z]:", key)
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
    suffixes = [(key.split("/")[-1] if "/" in key else key) for key in pin]
    assert "benchmark.py" in suffixes
    assert "kernel.py" in suffixes
    assert "reference.py" in suffixes
    assert "_io.py" in suffixes
    assert any(key.endswith("cuda/gla.cu") for key in pin)
    assert any(key.endswith("configs/smoke.yaml") for key in pin)


def test_load_config_merges_defaults_and_rejects_unknown_methods(tmp_path):
    config = load_config(STUDY_ROOT / "configs" / "smoke.yaml")
    assert config["timing"]["warmup"] == 3
    assert config["timing"]["trials"] == 5
    assert config["methods"] == ["eager_torch", "torch_compile", "cuda_graph", "cuda_fused"]
    assert config["correctness"]["enabled"] is True

    bad = tmp_path / "bad.yaml"
    bad.write_text("methods: [eager_torch, does_not_exist]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown benchmark method"):
        load_config(bad)


def test_full_and_smoke_configs_define_expected_grids():
    full = load_config(STUDY_ROOT / "configs" / "full.yaml")
    assert 8 in full["grid"]["H"]
    assert {1, 4, 16} <= set(full["grid"]["B"])
    assert {128, 512, 2048} <= set(full["grid"]["T"])
    assert 64 in full["grid"]["DK"] and 64 in full["grid"]["DV"]
    assert full["timing"]["trials"] >= 30
    assert full["timing"]["warmup"] >= 5

    smoke = load_config(STUDY_ROOT / "configs" / "smoke.yaml")
    assert smoke["timing"]["trials"] >= 1
    assert smoke["timing"]["warmup"] >= 3
    assert {64, 256} <= set(smoke["grid"]["T"])


def test_cuda_graph_method_is_registered_in_order_and_labels():
    assert bm.KNOWN_METHODS == ("eager_torch", "torch_compile", "cuda_graph", "cuda_fused")
    assert bm.CUDA_GRAPH_WARMUP_RUNS >= 3
    for table in (bm.METHOD_COLORS, bm.METHOD_LABELS, bm.METHOD_MARKERS):
        assert "cuda_graph" in table
    assert bm.METHOD_COLORS["cuda_graph"] == "#D49A2A"
    assert len(set(bm.METHOD_COLORS.values())) == 4
    assert "speedup_vs_cuda_graph" in bm.SUMMARY_FIELDS
    assert bm.SUMMARY_FIELDS.index("speedup_vs_cuda_graph") == bm.SUMMARY_FIELDS.index("speedup_vs_eager") + 2

    for name in ("full.yaml", "smoke.yaml"):
        config = load_config(STUDY_ROOT / "configs" / name)
        assert config["methods"] == list(bm.KNOWN_METHODS)

    # Engine construction on CPU keeps the configured order and does not build a graph.
    engines = bm._make_engines(["eager_torch", "cuda_graph"], torch.device("cpu"))
    assert [engine["name"] for engine in engines] == ["eager_torch", "cuda_graph"]
    assert engines[0]["kind"] == "callable" and engines[0]["fn"] is bm.gla_loop
    assert engines[1]["kind"] == "cuda_graph"
    assert engines[1]["fn"] is None
    assert engines[1]["status"] == "ok"


def test_benchmark_cli_help_runs_without_gpu():
    env = {
        **os.environ,
        "PYTHONPATH": str(STUDY_ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "MPLBACKEND": "Agg",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "fused_linear_attention_kernel.benchmark", "--help"],
        cwd=STUDY_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--config" in proc.stdout and "--output" in proc.stdout
