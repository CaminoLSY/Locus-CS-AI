"""CPU-safe unit tests for benchmark helpers, atomic result writes, and code pinning."""
import csv
import hashlib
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
REPO_ROOT = Path(__file__).resolve().parents[3]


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
    assert analytic_state_hbm_bytes("eager_torch", b, h, t, dk, dv, element_size=2) == expected // 2
    assert analytic_state_hbm_bytes("cuda_fused", b, h, t, dk, dv, element_size=2) == 0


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


def test_dtype_aware_config_fields_and_trials_per_engine():
    full = load_config(STUDY_ROOT / "configs" / "full.yaml")
    assert full["dtypes"] == ["float32", "bfloat16"]
    assert full["timing"]["trials_per_engine"] == {
        "eager_torch": 15,
        "torch_compile": 15,
        "cuda_graph": 30,
        "cuda_fused": 50,
    }
    smoke = load_config(STUDY_ROOT / "configs" / "smoke.yaml")
    assert {"float32", "bfloat16"} <= set(smoke["dtypes"])
    assert "dtype" in bm.SUMMARY_FIELDS
    assert "dtype" in bm.TRIAL_FIELDS
    assert bm.DTYPE_NAMES == {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    assert bm.DTYPE_ELEMENT_SIZE["float32"] == 4
    assert bm.DTYPE_ELEMENT_SIZE["bfloat16"] == 2 and bm.DTYPE_ELEMENT_SIZE["float16"] == 2


def test_load_config_rejects_unknown_dtypes_and_bad_trial_overrides(tmp_path):
    bad_dtype = tmp_path / "bad_dtype.yaml"
    bad_dtype.write_text("dtypes: [float32, float64]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown benchmark dtype"):
        load_config(bad_dtype)
    empty_dtype = tmp_path / "empty_dtype.yaml"
    empty_dtype.write_text("dtypes: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty list"):
        load_config(empty_dtype)
    bad_engine = tmp_path / "bad_engine.yaml"
    bad_engine.write_text("timing:\n  trials_per_engine:\n    nope: 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown engine"):
        load_config(bad_engine)
    bad_trials = tmp_path / "bad_trials.yaml"
    bad_trials.write_text("timing:\n  trials_per_engine:\n    cuda_fused: 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be >= 1"):
        load_config(bad_trials)


def test_resolve_tolerances_per_dtype():
    correctness = load_config(STUDY_ROOT / "configs" / "full.yaml")["correctness"]
    assert bm.resolve_tolerances(correctness, "float32") == (1e-4, 1e-4)
    assert bm.resolve_tolerances(correctness, "bfloat16") == (1e-2, 1e-2)
    assert bm.resolve_tolerances(correctness, "float16") == (1e-3, 1e-3)
    # Fallback to top-level atol/rtol when no per-dtype table exists.
    assert bm.resolve_tolerances({"atol": 2e-3, "rtol": 3e-3}, "float16") == (2e-3, 3e-3)


def test_sanitize_text_and_engine_report_strip_local_paths():
    from fused_linear_attention_kernel._tooling import sanitize_text

    drive = chr(67) + ":" + chr(92)
    home_path = "/".join(["", "home", "bob", "x.py"])
    users_path = "/".join(["", "Users", "alice", "y.py"])
    text = f"boom at {drive}Users{chr(92)}alice{chr(92)}x.py and {home_path} and {users_path}"
    cleaned = sanitize_text(text)
    assert "boom" in cleaned and "<path>" in cleaned
    assert drive not in cleaned
    assert "/".join(["", "home", "bob"]) not in cleaned
    assert "/".join(["", "Users", "alice"]) not in cleaned
    engines = [{"name": "torch_compile", "status": "unavailable", "detail": text}]
    report = bm._engine_report(engines, "torch_compile")
    assert report["status"] == "unavailable"
    assert drive not in report["detail"] and "<path>" in report["detail"]


def test_regcheck_label_mapping_and_ptxas_parser():
    from fused_linear_attention_kernel.regcheck import label_from_symbol, parse_ptxas_output

    symbol = "_Z10gla_kernelI6__halfLi128ELi128EEvPKT_S3_S3_S3_PS1_i"
    assert label_from_symbol("_Z10gla_kernelIfLi64ELi128EEvPKT_S2_S2_S2_PS0_i") == "fp32_DK64_DV128"
    assert label_from_symbol("_Z10gla_kernelI13__nv_bfloat16Li128ELi64EEvPKT_S3_S3_S3_PS1_i") == "bf16_DK128_DV64"
    assert label_from_symbol(symbol) == "fp16_DK128_DV128"
    log = "\n".join(
        [
            f"ptxas info    : Compiling entry function '{symbol}' for 'sm_89'",
            f"ptxas info    : Function properties for {symbol}",
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
            "ptxas info    : Used 165 registers, used 1 barriers, 1536 bytes smem, 396 bytes cmem[0]",
        ]
    )
    parsed = parse_ptxas_output(log)
    assert parsed == [
        {
            "label": "fp16_DK128_DV128",
            "symbol": symbol,
            "registers_per_thread": 165,
            "spill_store_bytes": 0,
            "spill_load_bytes": 0,
            "stack_frame_bytes": 0,
            "smem_bytes_static": 1536,
        }
    ]
    assert parse_ptxas_output("no kernel statistics here") == []


def test_fatbin_check_parsers():
    from fused_linear_attention_kernel.fatbin_check import parse_elf_targets, parse_ptx_targets

    elf_text = "\n".join(
        [
            "ELF file    1: gla_kernel.1.sm_80.cubin",
            "ELF file    2: gla_kernel.2.sm_89.cubin",
            "ELF file    3: gla_kernel.3.sm_90.cubin",
        ]
    )
    assert parse_elf_targets(elf_text) == ["sm_80", "sm_89", "sm_90"]
    assert parse_ptx_targets("PTX file    1: gla_kernel.1.sm_90.ptx") == ["compute_90"]
    assert parse_elf_targets("") == []


def test_ncu_csv_parser_and_analytic_traffic_estimates():
    from fused_linear_attention_kernel.ncu_check import analytic_io_bytes, analytic_state_bytes, parse_ncu_csv

    header = (
        '"ID","Process ID","Process Name","Host Name","Kernel Name","Kernel Time","Context","Stream",'
        '"Block Size","Grid Size","Device","CC","Section Name","Metric Name","Metric Unit","Metric Value"'
    )
    rows = [
        '"0","1","python","host","gla_kernel","1","1","7","(64, 1, 1)","(8, 1, 1)","0","8.9","",'
        '"dram__bytes_read.sum","Mbyte","2.5"',
        '"0","1","python","host","gla_kernel","1","1","7","(64, 1, 1)","(8, 1, 1)","0","8.9","",'
        '"dram__bytes_write.sum","byte","1024"',
    ]
    metrics = parse_ncu_csv("\n".join([header, *rows]))
    assert metrics["dram__bytes_read.sum"] == [2_500_000.0]
    assert metrics["dram__bytes_write.sum"] == [1024.0]
    shape = {"B": 4, "H": 8, "T": 1024, "DK": 64, "DV": 64}
    assert analytic_io_bytes(shape, 4) == 4 * 8 * 1024 * (3 * 64 + 2 * 64) * 4
    assert analytic_state_bytes(shape, 4) == 2 * 4 * 8 * 1024 * 64 * 64 * 4


def test_committed_verification_reports_are_clean_and_consistent():
    results_dir = STUDY_ROOT / "results"
    expected = {
        "ptxas_register_report.json",
        "sanitizer_report.json",
        "nvcc_fatbin_report.json",
        "ncu_memory_traffic.json",
    }
    assert expected <= {path.name for path in results_dir.iterdir()}
    local_page = "/".join(["", "Users", ""])
    local_home = "/".join(["", "home", ""])
    for name in sorted(expected):
        text = (results_dir / name).read_text(encoding="utf-8")
        payload = json.loads(text)
        assert not re.search(r"[A-Za-z]:[\\/]", text), name
        assert local_page not in text and local_home not in text, name
        assert "\\\\" + "Users" not in text, name
        pin = payload.get("code_pin")
        assert isinstance(pin, dict) and pin, name
        for key, digest in pin.items():
            assert not key.startswith("/") and ":" not in key and "\\" not in key
            assert re.fullmatch(r"[0-9a-f]{64}", digest)
            pinned_file = (REPO_ROOT / key).resolve()
            assert pinned_file.is_file(), f"{name}: {key}"
            assert hashlib.sha256(pinned_file.read_bytes()).hexdigest() == digest, f"{name}: stale code_pin for {key}"

    ptxas = json.loads((results_dir / "ptxas_register_report.json").read_text(encoding="utf-8"))
    assert ptxas["arch"] == "sm_89"
    assert ptxas["all_zero_spill"] is True
    labels = {entry["label"] for entry in ptxas["kernels"]}
    expected_labels = {
        f"{dtype}_DK{dk}_DV{dv}"
        for dtype in ("fp32", "bf16", "fp16")
        for dk, dv in ((64, 64), (64, 128), (128, 64), (128, 128))
    }
    assert labels == expected_labels
    for entry in ptxas["kernels"]:
        assert entry["registers_per_thread"] > 0
        assert entry["spill_store_bytes"] == 0 and entry["spill_load_bytes"] == 0
        assert entry["smem_bytes_static"] == 3 * int(entry["label"].split("_DK")[1].split("_")[0]) * 4

    fatbin = json.loads((results_dir / "nvcc_fatbin_report.json").read_text(encoding="utf-8"))
    assert fatbin["cuobjdump_verified"] is True
    assert fatbin["ptx_embedded"] is True
    assert fatbin["target_arches_requested"] == ["sm_80", "sm_89", "sm_90"]
    assert {"sm_80", "sm_89", "sm_90"} <= set(fatbin["embedded_elf_targets"])
    assert "sm_89" in (fatbin["executed_and_benchmarked_on"] or "")

    sanitizer = json.loads((results_dir / "sanitizer_report.json").read_text(encoding="utf-8"))
    tools = {row["tool"]: row for row in sanitizer["tools"]}
    assert {"memcheck", "racecheck"} <= set(tools)
    for tool_name in ("memcheck", "racecheck", "initcheck"):
        assert tools[tool_name]["passed"] is True
        assert tools[tool_name]["errors_reported"] == 0
        assert tools[tool_name]["exit_code"] == 0
        assert tools[tool_name]["tested_shapes"]
        assert any("bf16" in shape for shape in tools[tool_name]["tested_shapes"])
        assert any("noncontiguous" in shape for shape in tools[tool_name]["tested_shapes"])

    ncu = json.loads((results_dir / "ncu_memory_traffic.json").read_text(encoding="utf-8"))
    assert ncu["status"] in ("ok", "unavailable")
    if ncu["status"] == "unavailable":
        assert ncu["reason_code"] in ("nvidia_counter_permission", "ncu_not_found", "ncu_profile_failed")
        assert "detail" in ncu and ncu["detail"]
    else:
        assert ncu["fused"]["dram_bytes_total"] > 0 and ncu["eager"]["dram_bytes_total"] > 0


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
