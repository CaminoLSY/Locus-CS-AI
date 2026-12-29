"""Measure DRAM traffic of the fused GLA kernel vs the eager loop with Nsight Compute.

A worker process warms up outside the profiler window and brackets exactly one
target call with ``torch.cuda.cudart().cudaProfilerStart()/cudaProfilerStop()``;
``ncu`` is invoked with ``--profile-from-start off`` so only that call's kernels
are counted. Metrics requested: ``dram__bytes_read.sum``,
``dram__bytes_write.sum``, and ``launch__registers_per_thread``.

If Nsight Compute is missing or the host denies GPU performance-counter access
(``ERR_NVGPUCTRPERM``), the report records ``status="unavailable"`` with a
generic reason code and no fabricated numbers.

Usage::

    python -m fused_linear_attention_kernel.ncu_check --output results/ncu_memory_traffic.json
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Sequence

from ._io import atomic_write_json
from ._tooling import code_pin, find_ncu, run_tool, version_line

DEFAULT_OUTPUT = "results/ncu_memory_traffic.json"
PROFILE_SHAPE = {"B": 4, "H": 8, "T": 1024, "DK": 64, "DV": 64, "dtype": "float32"}
METRICS = ("dram__bytes_read.sum", "dram__bytes_write.sum", "launch__registers_per_thread")
METRIC_CSV = ",".join(METRICS)

_UNIT_SCALE = {
    "byte": 1.0,
    "bytes": 1.0,
    "b": 1.0,
    "kbyte": 1e3,
    "mbyte": 1e6,
    "gbyte": 1e9,
    "tbyte": 1e12,
    "kib": 1024.0,
    "mib": 1024.0**2,
    "gib": 1024.0**3,
}


def worker_main(mode: str) -> int:
    """Warm up, profile exactly one fused or eager call, then stop profiling."""
    import torch

    from .kernel import gla_cuda
    from .reference import gla_loop, make_gla_inputs

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for the ncu worker")
    b = int(PROFILE_SHAPE["B"])
    h = int(PROFILE_SHAPE["H"])
    t = int(PROFILE_SHAPE["T"])
    dk = int(PROFILE_SHAPE["DK"])
    dv = int(PROFILE_SHAPE["DV"])
    q, k, g, v = make_gla_inputs(b, h, t, dk, dv, device="cuda", seed=0)
    if mode == "fused":
        target = gla_cuda
    elif mode == "eager":
        target = gla_loop
    else:
        raise ValueError(f"unknown worker mode: {mode!r}")
    for _ in range(2):
        warm = target(q, k, g, v)
        del warm
    torch.cuda.synchronize()
    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    out = target(q, k, g, v)
    torch.cuda.synchronize()
    cudart.cudaProfilerStop()
    del out
    return 0


def parse_ncu_csv(text: str) -> dict[str, list[float]]:
    """Parse ``ncu --csv`` output into metric name -> list of measured values."""
    metrics: dict[str, list[float]] = {}
    rows = [row for row in csv.reader(text.splitlines()) if row]
    header: list[str] | None = None
    indices: dict[str, int] = {}
    for row in rows:
        stripped = [cell.strip() for cell in row]
        if "Metric Name" in stripped and "Metric Value" in stripped:
            header = stripped
            indices = {name: index for index, name in enumerate(header)}
            continue
        if header is None:
            continue
        name_index = indices.get("Metric Name")
        value_index = indices.get("Metric Value")
        unit_index = indices.get("Metric Unit")
        if name_index is None or value_index is None or max(name_index, value_index) >= len(row):
            continue
        name = row[name_index].strip()
        raw_value = row[value_index].strip().replace(",", "")
        unit = row[unit_index].strip().lower() if unit_index is not None and unit_index < len(row) else ""
        if not name or not raw_value:
            continue
        try:
            value = float(raw_value)
        except ValueError:
            continue
        metrics.setdefault(name, []).append(value * _UNIT_SCALE.get(unit, 1.0))
    return metrics


def analytic_io_bytes(shape: dict[str, Any], element_size: int) -> int:
    """Analytic per-call input/output traffic: B*H*T*(3*DK + 2*DV) elements."""
    b, h, t = int(shape["B"]), int(shape["H"]), int(shape["T"])
    dk, dv = int(shape["DK"]), int(shape["DV"])
    return b * h * t * (3 * dk + 2 * dv) * element_size


def analytic_state_bytes(shape: dict[str, Any], element_size: int) -> int:
    """Analytic per-step global state read+write traffic: 2*B*H*T*DK*DV elements."""
    b, h, t = int(shape["B"]), int(shape["H"]), int(shape["T"])
    dk, dv = int(shape["DK"]), int(shape["DV"])
    return 2 * b * h * t * dk * dv * element_size


def _ncu_version(tool_path: str) -> str | None:
    try:
        proc = run_tool(tool_path, ["--version"], timeout=60)
    except Exception:  # noqa: BLE001 - version is metadata only
        return None
    return version_line((proc.stdout or "") + "\n" + (proc.stderr or ""))


def _run_profile(tool_path: str, mode: str, *, timeout: int = 900) -> tuple[int, str, dict[str, list[float]]]:
    args = [
        "--profile-from-start",
        "off",
        "--target-processes",
        "all",
        "--metrics",
        METRIC_CSV,
        "--csv",
        sys.executable,
        "-m",
        "fused_linear_attention_kernel.ncu_check",
        "--worker",
        mode,
    ]
    proc = run_tool(tool_path, args, timeout=timeout)
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return int(proc.returncode), output, parse_ncu_csv(output)


def _permission_denied(output: str) -> bool:
    lowered = output.lower()
    return "err_nvgpuctrperm" in lowered or ("permission" in lowered and "counter" in lowered)


def _summarize_metrics(metrics: dict[str, list[float]]) -> dict[str, Any] | None:
    read = metrics.get("dram__bytes_read.sum", [])
    write = metrics.get("dram__bytes_write.sum", [])
    registers = metrics.get("launch__registers_per_thread", [])
    if not read or not write:
        return None
    read_total = float(sum(read))
    write_total = float(sum(write))
    summary: dict[str, Any] = {
        "dram_bytes_read": read_total,
        "dram_bytes_write": write_total,
        "dram_bytes_total": read_total + write_total,
        "kernel_launches_profiled": len(read),
    }
    if registers:
        summary["launch_registers_per_thread_max"] = float(max(registers))
    return summary


def generate_report() -> dict[str, Any]:
    """Profile fused and eager calls with ncu; return measured traffic or an unavailable record."""
    package_dir = Path(__file__).resolve().parent
    pin = code_pin(
        [
            package_dir / "cuda" / "gla.cu",
            package_dir / "kernel.py",
            package_dir / "reference.py",
            Path(__file__),
        ]
    )
    tool_path = find_ncu()
    if tool_path is None:
        return {
            "status": "unavailable",
            "reason_code": "ncu_not_found",
            "detail": "Nsight Compute (ncu) was not found on this host.",
            "code_pin": pin,
        }
    version = _ncu_version(tool_path)
    fused_rc, fused_output, fused_metrics = _run_profile(tool_path, "fused")
    if _permission_denied(fused_output):
        return {
            "status": "unavailable",
            "reason_code": "nvidia_counter_permission",
            "detail": "Nsight Compute reported ERR_NVGPUCTRPERM: GPU performance counters are not accessible to this user on this host.",
            "ncu_version": version,
            "code_pin": pin,
        }
    eager_rc, eager_output, eager_metrics = _run_profile(tool_path, "eager")
    if _permission_denied(eager_output):
        return {
            "status": "unavailable",
            "reason_code": "nvidia_counter_permission",
            "detail": "Nsight Compute reported ERR_NVGPUCTRPERM: GPU performance counters are not accessible to this user on this host.",
            "ncu_version": version,
            "code_pin": pin,
        }
    fused_summary = _summarize_metrics(fused_metrics) if fused_rc == 0 else None
    eager_summary = _summarize_metrics(eager_metrics) if eager_rc == 0 else None
    if fused_summary is None or eager_summary is None:
        return {
            "status": "unavailable",
            "reason_code": "ncu_profile_failed",
            "detail": "Nsight Compute did not return the requested DRAM metrics for both fused and eager calls.",
            "ncu_version": version,
            "code_pin": pin,
        }
    element_size = 4
    io_bytes = analytic_io_bytes(PROFILE_SHAPE, element_size)
    state_bytes = analytic_state_bytes(PROFILE_SHAPE, element_size)
    eager_analytic = io_bytes + state_bytes
    fused_total = float(fused_summary["dram_bytes_total"])
    eager_total = float(eager_summary["dram_bytes_total"])
    return {
        "status": "ok",
        "ncu_version": version,
        "shape": PROFILE_SHAPE,
        "metrics": list(METRICS),
        "fused": fused_summary,
        "eager": eager_summary,
        "analytic_bytes": {
            "io_bytes_per_call": io_bytes,
            "state_bytes_per_call": state_bytes,
            "eager_io_plus_state_bytes_per_call": eager_analytic,
        },
        "ratios": {
            "fused_over_eager_dram_bytes": fused_total / eager_total if eager_total > 0 else None,
            "eager_over_fused_dram_bytes": eager_total / fused_total if fused_total > 0 else None,
            "fused_measured_over_analytic_io": fused_total / io_bytes if io_bytes > 0 else None,
            "eager_measured_over_analytic_io_plus_state": eager_total / eager_analytic if eager_analytic > 0 else None,
        },
        "code_pin": pin,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure GLA DRAM traffic with Nsight Compute.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="path for the JSON report")
    parser.add_argument("--worker", choices=("fused", "eager"), default=None, help="run the ncu worker (internal)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return worker_main(str(args.worker))
    report = generate_report()
    atomic_write_json(args.output, report)
    if report["status"] == "ok":
        print(
            f"ncu: fused={report['fused']['dram_bytes_total']:.0f} B "
            f"eager={report['eager']['dram_bytes_total']:.0f} B"
        )
        return 0
    print(f"ncu: unavailable reason_code={report['reason_code']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
