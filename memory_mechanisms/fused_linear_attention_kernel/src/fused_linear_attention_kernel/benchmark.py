"""GPU benchmark for the fused CUDA gated linear attention (GLA) kernel.

Engines compared on identical inputs:

* ``eager_torch``   - straightforward PyTorch timestep loop (``gla_loop``).
* ``torch_compile`` - the same loop with ``torch.compile`` applied to the
  per-step update/readout (the loop over ``T`` stays in Python: tracing the
  whole loop unrolls the graph once per ``T``). Default Inductor backend;
  requires Triton for CUDA code generation. If compilation is unavailable or
  raises, the engine is recorded as unavailable and the benchmark continues.
* ``cuda_graph``    - the eager loop captured once per shape as a CUDA Graph
  with static input/output buffers and replayed with ``graph.replay()``. Removes
  per-step Python and kernel-launch overhead without Triton, but keeps the
  eager loop's per-step global-memory state traffic; it is the launch-controlled
  baseline that isolates the benefit of the register-resident kernel. Capture
  failures are recorded as unavailable.
* ``cuda_fused``    - the register-resident CUDA kernel (``gla_cuda``).

Two timing modes are reported separately and never combined:

* ``device_resident``    - inputs already on the GPU; CUDA events around each
  call, stream synchronized after every trial.
* ``end_to_end_h2d_d2h`` - CPU inputs copied H2D, computed, output copied D2H
  (and synchronized) on every call; ``time.perf_counter`` wall clock. For
  ``cuda_graph`` the copies target the graph's static GPU buffers and a
  preallocated CPU output buffer.

Run from the study directory::

    python -m fused_linear_attention_kernel.benchmark --config configs/full.yaml --output results
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import math
import os
import platform
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import yaml

from ._io import atomic_write_csv, atomic_write_json
from .kernel import _cuda_arch, find_nvcc, gla_cuda, load_library
from .reference import gla_loop, make_gla_inputs

STUDY_NAME = "fused_linear_attention_kernel"
TIMING_MODES = ("device_resident", "end_to_end_h2d_d2h")
KNOWN_METHODS = ("eager_torch", "torch_compile", "cuda_graph", "cuda_fused")
CUDA_GRAPH_WARMUP_RUNS = 3

COLOR_NAVY = "#1B365D"
COLOR_TEAL = "#2A7B6F"
COLOR_TERRA = "#C85A32"
COLOR_AMBER = "#D49A2A"
COLOR_MUTED = "#64748B"
COLOR_GRID = "#E2E8F0"

METHOD_COLORS = {
    "eager_torch": COLOR_TERRA,
    "torch_compile": COLOR_TEAL,
    "cuda_graph": COLOR_AMBER,
    "cuda_fused": COLOR_NAVY,
}
METHOD_LABELS = {
    "eager_torch": "Eager PyTorch",
    "torch_compile": "torch.compile (per-step)",
    "cuda_graph": "CUDA Graph (eager loop)",
    "cuda_fused": "CUDA fused (register-resident)",
}
METHOD_MARKERS = {"eager_torch": "o", "torch_compile": "s", "cuda_graph": "^", "cuda_fused": "D"}
MODE_LABELS = {
    "device_resident": "Device-resident (CUDA events)",
    "end_to_end_h2d_d2h": "End-to-end H2D \u2192 compute \u2192 D2H (wall clock)",
}
MODE_AXIS_LABELS = {
    "device_resident": "Device-resident\nmedian latency (ms)",
    "end_to_end_h2d_d2h": "End-to-end\nmedian latency (ms)",
}
MODE_DESCRIPTIONS = {
    "device_resident": (
        "Inputs are created once on the GPU outside the timed region. Each trial records "
        "torch.cuda.Event(enable_timing=True) start/end events around one call and synchronizes the "
        "end event; latency_ms is start.elapsed_time(end)."
    ),
    "end_to_end_h2d_d2h": (
        "Each trial receives CPU input tensors, copies them H2D, runs the engine, copies the output "
        "D2H, and calls torch.cuda.synchronize(); latency_ms is perf_counter wall time for the whole "
        "round trip."
    ),
}

DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 0,
    "device": "cuda",
    "grid": {
        "B": [1, 4, 16],
        "H": [8],
        "T": [128, 512, 2048],
        "DK": [64],
        "DV": [64],
    },
    "timing": {"warmup": 5, "trials": 30},
    "methods": list(KNOWN_METHODS),
    "correctness": {"enabled": True, "atol": 1e-4, "rtol": 1e-4},
    "output_dir": "results",
    "save_figures": True,
}

SUMMARY_FIELDS = [
    "timing_mode",
    "method",
    "B",
    "H",
    "T",
    "DK",
    "DV",
    "warmup",
    "trials",
    "median_ms",
    "q25_ms",
    "q75_ms",
    "iqr_ms",
    "mean_ms",
    "tokens_per_s_median",
    "speedup_vs_eager",
    "speedup_vs_torch_compile",
    "speedup_vs_cuda_graph",
    "analytic_state_hbm_bytes",
    "new_pytorch_allocated_bytes",
    "max_abs_err",
    "allclose",
    "status",
]
TRIAL_FIELDS = ["timing_mode", "method", "B", "H", "T", "DK", "DV", "trial", "latency_ms"]


# ---------------------------------------------------------------------------
# Configuration


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a YAML benchmark config merged over ``DEFAULT_CONFIG``."""
    with open(path, encoding="utf-8") as handle:
        user = yaml.safe_load(handle) or {}
    if not isinstance(user, dict):
        raise ValueError(f"benchmark config root must be a mapping: {path}")
    config = _merge(DEFAULT_CONFIG, user)
    unknown = [m for m in config["methods"] if m not in KNOWN_METHODS]
    if unknown:
        raise ValueError(f"unknown benchmark method(s): {unknown}; known: {list(KNOWN_METHODS)}")
    return config


def analytic_state_hbm_bytes(method: str, b: int, h: int, t: int, dk: int, dv: int) -> int:
    """Analytic global-memory state read+write bytes per call.

    A per-step baseline that materializes ``S_t`` in global memory reads and
    writes ``B*H*T*DK*DV*4`` bytes each way: ``2 * B * H * T * DK * DV * 4``.
    The register-resident kernel keeps the state out of global memory: 0.
    This is an analytic traffic count, not a hardware counter.
    """
    if method == "cuda_fused":
        return 0
    return 2 * b * h * t * dk * dv * 4


def summarize_trials(times_ms: Sequence[float]) -> dict[str, float]:
    """Return median, quartiles, IQR, and mean (ms) for trial latencies."""
    if not times_ms:
        raise ValueError("summarize_trials requires at least one trial")
    values = np.asarray(times_ms, dtype=np.float64)
    q25, q50, q75 = np.percentile(values, [25.0, 50.0, 75.0])
    return {
        "median_ms": float(q50),
        "q25_ms": float(q25),
        "q75_ms": float(q75),
        "iqr_ms": float(q75 - q25),
        "mean_ms": float(values.mean()),
    }


def speedup(reference_ms: float, method_ms: float) -> float:
    """Speedup of ``method`` over ``reference``: reference median / method median."""
    if not (math.isfinite(reference_ms) and math.isfinite(method_ms)) or reference_ms <= 0 or method_ms <= 0:
        return float("nan")
    return float(reference_ms / method_ms)


def _finite_or_none(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# ---------------------------------------------------------------------------
# Engines


def gla_step(
    state: torch.Tensor,
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    g_t: torch.Tensor,
    v_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One GLA step: state update plus readout (same math as ``gla_loop``)."""
    state = g_t.unsqueeze(-1) * state + k_t.unsqueeze(-1) * v_t.unsqueeze(-2)
    out_t = torch.matmul(q_t.unsqueeze(-2), state).squeeze(-2)
    return state, out_t


def _compiled_loop_entry(step_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]]) -> Callable[..., torch.Tensor]:
    def run(q: torch.Tensor, k: torch.Tensor, g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        b, h, t, dk = q.shape
        dv = v.shape[-1]
        if t == 0:
            return torch.zeros((b, h, 0, dv), dtype=q.dtype, device=q.device)
        state = torch.zeros((b, h, dk, dv), dtype=q.dtype, device=q.device)
        outputs = []
        for step in range(t):
            state, out_t = step_fn(
                state,
                q[:, :, step, :],
                k[:, :, step, :],
                g[:, :, step, :],
                v[:, :, step, :],
            )
            outputs.append(out_t)
        return torch.stack(outputs, dim=2)

    return run


def gla_loop_into(q: torch.Tensor, k: torch.Tensor, g: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> None:
    """Eager GLA timestep loop writing into a preallocated output buffer in place.

    The eager loop is expressed with in-place writes into ``out`` so that CUDA
    Graph capture records kernels writing to fixed output addresses.
    """
    b, h, t, dk = q.shape
    dv = v.shape[-1]
    state = torch.zeros((b, h, dk, dv), dtype=q.dtype, device=q.device)
    for step in range(t):
        k_t = k[:, :, step, :].unsqueeze(-1)
        g_t = g[:, :, step, :].unsqueeze(-1)
        v_t = v[:, :, step, :].unsqueeze(-2)
        state = g_t * state + k_t * v_t
        q_t = q[:, :, step, :].unsqueeze(-2)
        out[:, :, step, :] = torch.matmul(q_t, state).squeeze(-2)


class CudaGraphGlaRunner:
    """CUDA Graph baseline: the eager GLA loop captured once and replayed with ``graph.replay()``.

    Static input buffers (``q_s, k_s, g_s, v_s``) and a static output buffer
    (``out_s``) are allocated once per shape. Warmup runs execute on a side
    stream, then the loop is captured into a ``torch.cuda.CUDAGraph``. Replay
    removes per-step Python and kernel-launch overhead without needing Triton,
    but the eager loop still reads and writes its state in global memory every
    step; comparing the fused kernel against this runner isolates the benefit of
    register-resident state.
    """

    def __init__(
        self,
        graph: torch.cuda.CUDAGraph,
        q_s: torch.Tensor,
        k_s: torch.Tensor,
        g_s: torch.Tensor,
        v_s: torch.Tensor,
        out_s: torch.Tensor,
        out_cpu: torch.Tensor,
        device: torch.device,
        warmup_runs: int,
    ) -> None:
        self.graph = graph
        self.q_s = q_s
        self.k_s = k_s
        self.g_s = g_s
        self.v_s = v_s
        self.out_s = out_s
        self.out_cpu = out_cpu
        self.device = device
        self.warmup_runs = warmup_runs

    @classmethod
    def capture(
        cls,
        gpu_tensors: Sequence[torch.Tensor],
        *,
        warmup_runs: int = CUDA_GRAPH_WARMUP_RUNS,
    ) -> "CudaGraphGlaRunner":
        """Allocate static buffers, warm up on a side stream, and capture the loop."""
        if len(gpu_tensors) != 4:
            raise ValueError("CUDA Graph capture expects four tensors (q, k, g, v)")
        q, k, g, v = gpu_tensors
        device = q.device
        if device.type != "cuda":
            raise ValueError(f"CUDA Graph capture requires CUDA tensors, got device {device}")
        b, h, t, dk = q.shape
        dv = v.shape[-1]
        runs = max(1, int(warmup_runs))
        q_s = torch.zeros((b, h, t, dk), dtype=q.dtype, device=device)
        k_s = torch.zeros_like(q_s)
        g_s = torch.zeros_like(q_s)
        v_s = torch.zeros((b, h, t, dv), dtype=v.dtype, device=device)
        out_s = torch.zeros((b, h, t, dv), dtype=v.dtype, device=device)
        out_cpu = torch.empty((b, h, t, dv), dtype=v.dtype, device="cpu")
        q_s.copy_(q)
        k_s.copy_(k)
        g_s.copy_(g)
        v_s.copy_(v)
        torch.cuda.synchronize(device)

        side_stream = torch.cuda.Stream(device=device)
        side_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side_stream):
            for _ in range(runs):
                gla_loop_into(q_s, k_s, g_s, v_s, out_s)
        torch.cuda.current_stream(device).wait_stream(side_stream)
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gla_loop_into(q_s, k_s, g_s, v_s, out_s)
        torch.cuda.synchronize(device)
        return cls(graph, q_s, k_s, g_s, v_s, out_s, out_cpu, device, runs)

    def copy_inputs_(self, cpu_tensors: Sequence[torch.Tensor]) -> None:
        """Copy CPU inputs into the static GPU input buffers (blocking copies)."""
        if len(cpu_tensors) != 4:
            raise ValueError("CUDA Graph end-to-end calls expect four CPU tensors (q, k, g, v)")
        q_cpu, k_cpu, g_cpu, v_cpu = cpu_tensors
        self.q_s.copy_(q_cpu, non_blocking=False)
        self.k_s.copy_(k_cpu, non_blocking=False)
        self.g_s.copy_(g_cpu, non_blocking=False)
        self.v_s.copy_(v_cpu, non_blocking=False)

    def replay(self) -> None:
        self.graph.replay()

    def run_device_resident(self) -> torch.Tensor:
        """Replay the graph on the current stream and return the static output buffer."""
        self.graph.replay()
        return self.out_s

    def run_end_to_end(self, cpu_tensors: Sequence[torch.Tensor]) -> torch.Tensor:
        """Copy CPU inputs H2D, replay, copy the static output D2H, and synchronize."""
        self.copy_inputs_(cpu_tensors)
        self.graph.replay()
        self.out_cpu.copy_(self.out_s, non_blocking=False)
        torch.cuda.synchronize(self.device)
        return self.out_cpu


def _triton_installed() -> bool:
    return importlib.util.find_spec("triton") is not None


def _make_torch_compile_engine(device: torch.device) -> dict[str, Any]:
    engine: dict[str, Any] = {
        "name": "torch_compile",
        "kind": "callable",
        "fn": None,
        "status": "unavailable",
        "detail": "",
        "backend": "inductor",
        "granularity": "per_step",
    }
    if torch.version.cuda is not None and not _triton_installed():
        engine["detail"] = (
            "torch.compile's default Inductor backend needs Triton for CUDA code generation, "
            "but triton is not installed in this environment"
        )
        return engine
    try:
        compiled_step = torch.compile(gla_step, dynamic=False)
        fn = _compiled_loop_entry(compiled_step)
        # Force compilation on a tiny shape so backend/import failures surface here.
        probe = make_gla_inputs(2, 1, 3, 64, 64, device=device, seed=0)
        out = fn(*probe)
        torch.cuda.synchronize(device)
        err = float((out - gla_loop(*probe)).abs().max().item())
        if not math.isfinite(err):
            raise RuntimeError("compiled probe produced non-finite output")
        engine["fn"] = fn
        engine["status"] = "ok"
        engine["detail"] = f"compiled probe ok (max_abs_err={err:.3e})"
    except Exception as exc:  # noqa: BLE001 - torch.compile can fail in many backend-specific ways
        engine["detail"] = f"{type(exc).__name__}: {exc}"[:500]
    return engine


def _make_cuda_graph_engine() -> dict[str, Any]:
    return {
        "name": "cuda_graph",
        "kind": "cuda_graph",
        "fn": None,
        "status": "ok",
        "detail": "",
        "backend": "torch.cuda.CUDAGraph",
        "granularity": "whole_call_replay",
        "warmup_runs": CUDA_GRAPH_WARMUP_RUNS,
    }


def _make_engines(methods: Sequence[str], device: torch.device) -> list[dict[str, Any]]:
    engines: list[dict[str, Any]] = []
    for method in methods:
        if method == "eager_torch":
            engines.append(
                {
                    "name": method,
                    "kind": "callable",
                    "fn": gla_loop,
                    "status": "ok",
                    "detail": "",
                    "backend": "",
                    "granularity": "",
                }
            )
        elif method == "cuda_graph":
            engines.append(_make_cuda_graph_engine())
        elif method == "cuda_fused":
            load_library()  # fail early with a clear build error if nvcc/toolkit is unusable
            engines.append(
                {
                    "name": method,
                    "kind": "callable",
                    "fn": gla_cuda,
                    "status": "ok",
                    "detail": "",
                    "backend": "nvcc",
                    "granularity": "",
                }
            )
        else:
            engines.append(_make_torch_compile_engine(device))
    return engines


# ---------------------------------------------------------------------------
# Timing, memory, and environment probes


def _time_device_resident(
    call_fn: Callable[[], torch.Tensor | None],
    *,
    warmup: int,
    trials: int,
    device: torch.device,
) -> list[float]:
    for _ in range(warmup):
        call_fn()
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times_ms: list[float] = []
    for _ in range(trials):
        start.record()
        out = call_fn()
        end.record()
        end.synchronize()
        times_ms.append(float(start.elapsed_time(end)))
        del out
    torch.cuda.synchronize(device)
    return times_ms


def _standard_end_to_end_call(
    fn: Callable[..., torch.Tensor],
    cpu_tensors: Sequence[torch.Tensor],
    device: torch.device,
) -> None:
    """One H2D copy -> engine call -> D2H copy -> synchronize round trip."""
    gpu_tensors = [tensor.to(device) for tensor in cpu_tensors]
    out = fn(*gpu_tensors)
    _ = out.to("cpu")
    torch.cuda.synchronize(device)


def _time_round_trip(
    call_fn: Callable[[], Any],
    *,
    warmup: int,
    trials: int,
) -> list[float]:
    for _ in range(warmup):
        call_fn()
    times_ms: list[float] = []
    for _ in range(trials):
        start = time.perf_counter()
        call_fn()
        times_ms.append((time.perf_counter() - start) * 1000.0)
    return times_ms


def _measure_new_allocated_bytes(
    call_fn: Callable[[], torch.Tensor | None],
    device: torch.device,
) -> int:
    """Peak delta of PyTorch's allocator statistics around one call (not physical VRAM)."""
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.max_memory_allocated(device)
    out = call_fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    del out
    torch.cuda.synchronize(device)
    return int(max(0, peak - baseline))


def _driver_version() -> str | None:
    try:
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=15,
            check=False,
            **kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if line.strip():
            return line.strip()
    return None


def _nvcc_info() -> dict[str, str | None]:
    nvcc = find_nvcc()
    if nvcc is None:
        return {"nvcc_version": None, "nvcc_release": None, "nvcc_build": None}
    try:
        proc = subprocess.run(
            [nvcc, "--version"], capture_output=True, text=True, errors="replace", timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return {"nvcc_version": None, "nvcc_release": None, "nvcc_build": None}
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    release_match = re.search(r"release\s+([\d.]+)", text)
    build_match = re.search(r"V([\d.]+)", text)
    release = release_match.group(1) if release_match else None
    build = build_match.group(1) if build_match else release
    return {"nvcc_version": build, "nvcc_release": release, "nvcc_build": build}


def _cpu_name() -> str:
    try:
        if os.name == "nt":
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001 - best-effort environment metadata
        pass
    return platform.processor() or platform.machine() or "unknown"


def _repo_root() -> Path | None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ".git").exists():
            return parent
    cwd = Path.cwd().resolve()
    for parent in (cwd, *cwd.parents):
        if (parent / ".git").exists():
            return parent
    return None


def _relative_posix(path: Path) -> str:
    root = _repo_root()
    resolved = path.resolve()
    if root is not None:
        try:
            return resolved.relative_to(root).as_posix()
        except ValueError:
            pass
    return resolved.name


def _git_metadata() -> tuple[str, bool | None]:
    root = _repo_root()
    if root is None:
        return "unknown", None
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=30, check=False
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown", None
    commit = head.stdout.strip() if head.returncode == 0 and head.stdout.strip() else "unknown"
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return commit, dirty


def _display_path(value: str) -> str:
    """Relative POSIX path when inside the cwd, otherwise only the basename (never an absolute path)."""
    path = Path(value)
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


_PINNED_FILES = ("benchmark.py", "kernel.py", "reference.py", "_io.py", "cuda/gla.cu")


def collect_code_pin(config_path: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """SHA-256 of the bytes of the benchmark code, CUDA source, and config file.

    Keys are repo-relative POSIX paths (or plain basenames for files outside
    the repository); absolute local paths are never recorded.
    """
    package_dir = Path(__file__).resolve().parent
    files = [package_dir / rel for rel in _PINNED_FILES]
    if config_path is not None:
        files.append(Path(config_path))
    pin: dict[str, str] = {}
    for path in files:
        pin[_relative_posix(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(sorted(pin.items()))


def _engine_report(engines: Sequence[Mapping[str, Any]], name: str) -> dict[str, str]:
    for engine in engines:
        if engine["name"] == name:
            return {"status": str(engine["status"]), "detail": str(engine.get("detail", ""))}
    return {"status": "not_requested", "detail": ""}


def build_manifest(
    config: Mapping[str, Any],
    *,
    config_path: str | os.PathLike[str] | None,
    command: str,
    engines: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble the run manifest (no local filesystem paths)."""
    git_commit, git_dirty = _git_metadata()
    nvcc_info = _nvcc_info()
    manifest: dict[str, Any] = {
        "study": STUDY_NAME,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": command,
        "config_file": _relative_posix(Path(config_path)) if config_path is not None else None,
        "config": dict(config),
        "code_pin": collect_code_pin(config_path),
        "environment": {
            "gpu_name": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "gpu_count": torch.cuda.device_count(),
            "driver_version": _driver_version(),
            "cuda_runtime": torch.version.cuda,
            "torch_version": torch.__version__,
            "cudnn_version": torch.backends.cudnn.version(),
            "nvcc_version": nvcc_info["nvcc_version"],
            "nvcc_release": nvcc_info["nvcc_release"],
            "nvcc_build": nvcc_info["nvcc_build"],
            "gla_cuda_arch": _cuda_arch(),
            "python_version": platform.python_version(),
            "os": platform.platform(),
            "cpu": _cpu_name(),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
        },
        "engines": {
            "torch_compile": {
                "backend": "inductor",
                "granularity": "per_step",
                **_engine_report(engines, "torch_compile"),
            },
            "cuda_graph": {
                "backend": "torch.cuda.CUDAGraph",
                "granularity": "whole_call_replay",
                "warmup_runs": CUDA_GRAPH_WARMUP_RUNS,
                **_engine_report(engines, "cuda_graph"),
            },
        },
    }
    return manifest


# ---------------------------------------------------------------------------
# Benchmark loop


def run_benchmark(
    config: Mapping[str, Any],
    *,
    config_path: str | os.PathLike[str] | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    command: str | None = None,
) -> dict[str, Any]:
    """Run the benchmark grid, write CSV/JSON/PNG outputs, and return the manifest."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required for the GLA benchmark; on CPU-only machines run the pytest suite instead."
        )
    device = torch.device(str(config.get("device", "cuda")))
    if device.type != "cuda":
        raise ValueError(f"benchmark device must be cuda, got {device}")
    out_dir = Path(output_dir if output_dir is not None else config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["seed"])
    warmup = int(config["timing"]["warmup"])
    trials = int(config["timing"]["trials"])
    if warmup < 3:
        raise ValueError("timing.warmup must be >= 3 so torch.compile compilation is absorbed before timing")
    if trials < 1:
        raise ValueError("timing.trials must be >= 1")
    grid = config["grid"]
    shapes = [
        (int(b), int(h), int(t), int(dk), int(dv))
        for b in grid["B"]
        for h in grid["H"]
        for t in grid["T"]
        for dk in grid["DK"]
        for dv in grid["DV"]
    ]
    methods = list(config["methods"])
    correctness = config.get("correctness", {})
    check_enabled = bool(correctness.get("enabled", True))
    atol = float(correctness.get("atol", 1e-4))
    rtol = float(correctness.get("rtol", 1e-4))

    engines = _make_engines(methods, device)
    summary_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []

    with torch.cuda.device(device):
        for shape_index, (b, h, t, dk, dv) in enumerate(shapes):
            shape_seed = seed + shape_index
            gpu_tensors = make_gla_inputs(b, h, t, dk, dv, device=device, seed=shape_seed)
            cpu_tensors = make_gla_inputs(b, h, t, dk, dv, device="cpu", seed=shape_seed)
            ref = gla_loop(*gpu_tensors) if check_enabled else None
            if ref is not None:
                torch.cuda.synchronize(device)

            shape_results: dict[str, dict[str, Any]] = {}
            for engine in engines:
                method = str(engine["name"])
                kind = str(engine.get("kind", "callable"))
                status = str(engine["status"])
                detail = str(engine["detail"])
                fn = engine["fn"]
                usable = status == "ok" and (kind == "cuda_graph" or fn is not None)
                times_by_mode: dict[str, list[float]] = {}
                max_abs_err = float("nan")
                allclose = False
                new_alloc = float("nan")
                if usable:
                    try:
                        if kind == "cuda_graph":
                            runner = CudaGraphGlaRunner.capture(
                                gpu_tensors,
                                warmup_runs=int(engine.get("warmup_runs", CUDA_GRAPH_WARMUP_RUNS)),
                            )
                            check_call = runner.run_device_resident
                            e2e_call = partial(runner.run_end_to_end, cpu_tensors)
                        else:
                            if fn is None:
                                raise RuntimeError(detail or "engine has no callable")
                            check_call = partial(fn, *gpu_tensors)
                            e2e_call = partial(_standard_end_to_end_call, fn, cpu_tensors, device)
                        out = check_call()
                        torch.cuda.synchronize(device)
                        if ref is not None:
                            max_abs_err = float((out - ref).abs().max().item())
                            allclose = bool(torch.allclose(out, ref, atol=atol, rtol=rtol))
                        del out
                        new_alloc = _measure_new_allocated_bytes(check_call, device)
                        times_by_mode["device_resident"] = _time_device_resident(
                            check_call, warmup=warmup, trials=trials, device=device
                        )
                        times_by_mode["end_to_end_h2d_d2h"] = _time_round_trip(
                            e2e_call, warmup=warmup, trials=trials
                        )
                    except Exception as exc:  # noqa: BLE001 - disable the engine and keep the run alive
                        usable = False
                        status = "unavailable"
                        detail = f"{type(exc).__name__}: {exc}"[:500]
                        engine["fn"] = None
                        engine["status"] = "unavailable"
                        engine["detail"] = detail
                shape_results[method] = {
                    "usable": usable,
                    "status": status,
                    "detail": detail,
                    "times": times_by_mode,
                    "max_abs_err": max_abs_err,
                    "allclose": allclose,
                    "new_alloc": new_alloc,
                }
                for mode in TIMING_MODES:
                    for trial_index, latency in enumerate(times_by_mode.get(mode, [])):
                        trial_rows.append(
                            {
                                "timing_mode": mode,
                                "method": method,
                                "B": b,
                                "H": h,
                                "T": t,
                                "DK": dk,
                                "DV": dv,
                                "trial": trial_index,
                                "latency_ms": latency,
                            }
                        )

            medians: dict[str, dict[str, float]] = {mode: {} for mode in TIMING_MODES}
            for method, result in shape_results.items():
                for mode in TIMING_MODES:
                    if result["usable"] and result["times"].get(mode):
                        medians[mode][method] = summarize_trials(result["times"][mode])["median_ms"]
                    else:
                        medians[mode][method] = float("nan")

            for method in methods:
                result = shape_results[method]
                stats_available = result["usable"]
                for mode in TIMING_MODES:
                    stats = (
                        summarize_trials(result["times"][mode])
                        if stats_available and result["times"].get(mode)
                        else {k: float("nan") for k in ("median_ms", "q25_ms", "q75_ms", "iqr_ms", "mean_ms")}
                    )
                    median_ms = stats["median_ms"]
                    tokens_per_s = (
                        float(b * t) / (median_ms * 1e-3)
                        if math.isfinite(median_ms) and median_ms > 0
                        else float("nan")
                    )
                    row = {
                        "timing_mode": mode,
                        "method": method,
                        "B": b,
                        "H": h,
                        "T": t,
                        "DK": dk,
                        "DV": dv,
                        "warmup": warmup,
                        "trials": trials,
                        "median_ms": median_ms,
                        "q25_ms": stats["q25_ms"],
                        "q75_ms": stats["q75_ms"],
                        "iqr_ms": stats["iqr_ms"],
                        "mean_ms": stats["mean_ms"],
                        "tokens_per_s_median": tokens_per_s,
                        "speedup_vs_eager": speedup(medians[mode].get("eager_torch", float("nan")), median_ms),
                        "speedup_vs_torch_compile": speedup(
                            medians[mode].get("torch_compile", float("nan")), median_ms
                        ),
                        "speedup_vs_cuda_graph": speedup(
                            medians[mode].get("cuda_graph", float("nan")), median_ms
                        ),
                        "analytic_state_hbm_bytes": analytic_state_hbm_bytes(method, b, h, t, dk, dv),
                        "new_pytorch_allocated_bytes": (
                            int(result["new_alloc"]) if stats_available else float("nan")
                        ),
                        "max_abs_err": result["max_abs_err"] if stats_available else float("nan"),
                        "allclose": result["allclose"] if stats_available else "",
                        "status": "ok" if stats_available else f"unavailable: {result['detail']}"[:300],
                    }
                    summary_rows.append(row)
            print(
                f"[{shape_index + 1}/{len(shapes)}] B={b} H={h} T={t} DK={dk} DV={dv} "
                + " ".join(
                    f"{m}={medians['device_resident'][m]:.4f}ms"
                    for m in methods
                    if math.isfinite(medians["device_resident"][m])
                ),
                flush=True,
            )

    summary_lookup = {
        (r["timing_mode"], r["method"], r["B"], r["H"], r["T"], r["DK"], r["DV"]): r for r in summary_rows
    }
    summary_payload = {
        "study": STUDY_NAME,
        "timing_modes": {
            mode: {
                "description": MODE_DESCRIPTIONS[mode],
                "rows": [
                    {key: _finite_or_none(value) for key, value in row.items()}
                    for row in summary_rows
                    if row["timing_mode"] == mode
                ],
            }
            for mode in TIMING_MODES
        },
        "notes": {
            "latency_units": "milliseconds per call",
            "summary_stats": "median_ms, q25_ms, q75_ms, iqr_ms = q75 - q25, mean_ms over raw trials",
            "speedups": (
                "Speedup = reference median_ms / method median_ms within the same timing_mode and shape; "
                "> 1 means the method is faster than the reference. speedup_vs_eager, "
                "speedup_vs_torch_compile, and speedup_vs_cuda_graph use eager_torch, torch_compile, and "
                "cuda_graph medians respectively as the reference. For the eager row those columns compare "
                "torch.compile and cuda_graph against eager in the same way (< 1 means the reference is faster)."
            ),
            "tokens_per_s_median": "B * T input tokens divided by median_ms (seconds), per timing mode",
            "analytic_state_hbm_bytes": (
                "Analytic global state read+write traffic per call, 2 * B * H * T * DK * DV * 4 bytes for "
                "per-step global-state baselines (eager_torch, torch_compile, cuda_graph) and 0 for "
                "cuda_fused (state lives in registers). Not a hardware counter."
            ),
            "new_pytorch_allocated_bytes": (
                "Measured delta of torch.cuda.max_memory_allocated() after reset_peak_memory_stats() "
                "around one call, above the pre-call allocated bytes. This is a PyTorch allocator "
                "statistic, not a physical peak VRAM measurement. For cuda_graph the static buffers and "
                "graph pool are allocated during capture, so the replay call itself adds 0 new bytes."
            ),
            "torch_compile": {
                "backend": "inductor",
                "granularity": "per_step",
                **_engine_report(engines, "torch_compile"),
            },
            "cuda_graph": {
                "backend": "torch.cuda.CUDAGraph",
                "granularity": "whole_call_replay",
                "warmup_runs": CUDA_GRAPH_WARMUP_RUNS,
                **_engine_report(engines, "cuda_graph"),
            },
        },
    }
    manifest = build_manifest(config, config_path=config_path, command=command or "", engines=engines)

    atomic_write_csv(out_dir / "benchmark_trials.csv", TRIAL_FIELDS, [_csv_row(r) for r in trial_rows])
    atomic_write_csv(out_dir / "benchmark_summary.csv", SUMMARY_FIELDS, [_csv_row(r) for r in summary_rows])
    atomic_write_json(out_dir / "benchmark_summary.json", summary_payload)
    atomic_write_json(out_dir / "manifest.json", manifest)
    if config.get("save_figures", True):
        _plot_latency_vs_t(summary_lookup, out_dir / "latency_vs_T.png")
        _plot_speedup_summary(summary_lookup, out_dir / "speedup_summary.png")
    return manifest


def _csv_row(row: Mapping[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, float):
            if not math.isfinite(value):
                clean[key] = ""
            else:
                clean[key] = value
        else:
            clean[key] = value
    return clean


# ---------------------------------------------------------------------------
# Figures


def _style_axes(ax: Any) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#CBD5E1")
    ax.tick_params(colors="#475569", labelsize=8.5)
    ax.grid(True, which="major", color=COLOR_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save_figure_atomic(fig: Any, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=".tmp-", suffix=dest.suffix)
    os.close(fd)
    try:
        fig.savefig(tmp_name, dpi=200, bbox_inches="tight", facecolor="white")
        os.replace(tmp_name, dest)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _fmt_compact(value: float) -> str:
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def _plot_latency_vs_t(lookup: Mapping[tuple[Any, ...], Mapping[str, Any]], dest: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    rows = list(lookup.values())
    groups = sorted({(int(r["B"]), int(r["H"]), int(r["DK"]), int(r["DV"])) for r in rows})
    if not groups:
        return
    methods_present = [m for m in KNOWN_METHODS if any(r["method"] == m and r["status"] == "ok" for r in rows)]
    n_rows, n_cols = len(TIMING_MODES), len(groups)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.9 * n_cols + 0.9, 3.35 * n_rows + 1.25),
        squeeze=False,
        sharex=False,
    )
    extra_info = len({(g[1], g[2], g[3]) for g in groups}) > 1
    legend_handles: dict[str, Any] = {}
    for row_index, mode in enumerate(TIMING_MODES):
        for col_index, (b, h, dk, dv) in enumerate(groups):
            ax = axes[row_index][col_index]
            _style_axes(ax)
            has_points = False
            for method in methods_present:
                points = []
                for t in sorted({int(r["T"]) for r in rows}):
                    row = lookup.get((mode, method, b, h, t, dk, dv))
                    if row is None or row["status"] != "ok" or not math.isfinite(row["median_ms"]):
                        continue
                    points.append((t, row))
                if not points:
                    continue
                ts = [p[0] for p in points]
                med = [p[1]["median_ms"] for p in points]
                lower = [max(0.0, p[1]["median_ms"] - p[1]["q25_ms"]) for p in points]
                upper = [max(0.0, p[1]["q75_ms"] - p[1]["median_ms"]) for p in points]
                handle = ax.errorbar(
                    ts,
                    med,
                    yerr=[lower, upper],
                    color=METHOD_COLORS[method],
                    marker=METHOD_MARKERS[method],
                    markersize=5,
                    linewidth=1.8,
                    elinewidth=1.1,
                    capsize=3,
                    label=METHOD_LABELS[method],
                )
                legend_handles.setdefault(method, handle)
                has_points = True
            if has_points:
                ax.set_xscale("log")
                ax.set_yscale("log")
                all_ticks = sorted({int(r["T"]) for r in rows})
                ax.set_xticks(all_ticks)
                ax.xaxis.set_major_formatter(ScalarFormatter())
                ax.xaxis.set_minor_formatter(NullFormatter())
                ax.yaxis.set_minor_formatter(NullFormatter())
            if row_index == 0:
                title = f"B = {b}"
                if extra_info:
                    title += f"\nH = {h}, DK = {dk}, DV = {dv}"
                ax.set_title(title, fontsize=10.5, color="#0F172A", pad=8)
            if col_index == 0:
                ax.set_ylabel(MODE_AXIS_LABELS[mode], fontsize=9, color="#1F2937")
            if row_index == n_rows - 1:
                ax.set_xlabel("Sequence length T (tokens)", fontsize=9, color="#1F2937")
    if legend_handles:
        labels = [METHOD_LABELS[m] for m in methods_present if m in legend_handles]
        handles = [legend_handles[m] for m in methods_present if m in legend_handles]
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=len(handles),
            frameon=False,
            fontsize=9,
            bbox_to_anchor=(0.5, 0.0),
        )
    fig.suptitle(
        "GLA latency vs. sequence length (line = median, bars = IQR)",
        fontsize=12,
        color="#0F172A",
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.055, 1.0, 0.965))
    _save_figure_atomic(fig, dest)
    plt.close(fig)


def _plot_speedup_summary(lookup: Mapping[tuple[Any, ...], Mapping[str, Any]], dest: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rows = list(lookup.values())
    configs = sorted(
        {(int(r["B"]), int(r["H"]), int(r["DK"]), int(r["DV"]), int(r["T"])) for r in rows},
        key=lambda c: (c[0], c[4], c[1], c[2], c[3]),
    )
    if not configs:
        return
    speedup_series = (
        ("eager_torch", "speedup_vs_eager", "vs eager PyTorch", COLOR_TERRA),
        ("cuda_graph", "speedup_vs_cuda_graph", "vs CUDA Graph", COLOR_AMBER),
        ("torch_compile", "speedup_vs_torch_compile", "vs torch.compile", COLOR_TEAL),
    )
    reference_names = {"cuda_graph": "CUDA Graph", "torch_compile": "torch.compile"}
    configured = {str(r["method"]) for r in rows}
    missing_by_mode: dict[str, list[str]] = {}
    for mode in TIMING_MODES:
        missing = []
        for method in ("cuda_graph", "torch_compile"):
            if method not in configured:
                continue
            has_ok = any(
                r["timing_mode"] == mode and r["method"] == method and r["status"] == "ok" for r in rows
            )
            if not has_ok:
                missing.append(reference_names[method])
        missing_by_mode[mode] = missing

    fig, axes = plt.subplots(1, len(TIMING_MODES), figsize=(6.4 * len(TIMING_MODES), 4.5), squeeze=False)
    positions = np.arange(len(configs), dtype=np.float64)
    bar_width = 0.25
    offsets = (-bar_width * 1.06, 0.0, bar_width * 1.06)
    multi_b = len({c[0] for c in configs}) > 1
    show_labels = len(configs) <= 4
    for axis_index, mode in enumerate(TIMING_MODES):
        ax = axes[0][axis_index]
        _style_axes(ax)
        series_values: dict[str, np.ndarray] = {}
        finite_masks: dict[str, np.ndarray] = {}
        for method, key, _label, _color in speedup_series:
            values = []
            for b, h, dk, dv, t in configs:
                row = lookup.get((mode, "cuda_fused", b, h, t, dk, dv))
                values.append(row[key] if row is not None and row["status"] == "ok" else float("nan"))
            arr = np.asarray(values, dtype=np.float64)
            series_values[method] = arr
            finite_masks[method] = np.isfinite(arr) & (arr > 0)
        if not any(finite_masks[m].any() for m in finite_masks):
            ax.text(0.5, 0.5, "CUDA fused results unavailable", ha="center", va="center", color=COLOR_MUTED)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(MODE_LABELS[mode], fontsize=10.5, color="#0F172A", pad=8)
            continue
        all_finite: list[np.ndarray] = []
        for (method, _key, label, color), offset in zip(speedup_series, offsets):
            mask = finite_masks[method]
            bars = np.where(mask, series_values[method], np.nan)
            ax.bar(
                positions + offset,
                bars,
                width=bar_width,
                color=color,
                label=label,
                zorder=3,
            )
            finite_bars = bars[mask]
            if finite_bars.size:
                all_finite.append(finite_bars)
                if show_labels:
                    for x, value in zip(positions + offset, bars):
                        if math.isfinite(value):
                            ax.text(
                                x,
                                value * 1.12,
                                f"\u00d7{_fmt_compact(float(value))}",
                                ha="center",
                                va="bottom",
                                fontsize=6.6,
                                color=color,
                                zorder=4,
                            )
        ax.set_yscale("log")
        finite_values = np.concatenate(all_finite)
        low = max(min(1.0, float(finite_values.min())) * 0.7, 0.05)
        high = float(finite_values.max()) * (3.8 if show_labels else 3.0)
        ax.set_ylim(low, high)
        ax.axhline(1.0, color=COLOR_MUTED, linestyle="--", linewidth=1.0, zorder=2)
        ax.set_xticks(positions)
        ax.set_xticklabels(
            [f"B={c[0]}\nT={c[4]}" for c in configs] if multi_b else [f"T={c[4]}" for c in configs],
            fontsize=8,
        )
        ax.set_ylabel("CUDA fused speedup\n(reference median / kernel median, log)", fontsize=9, color="#1F2937")
        title = MODE_LABELS[mode]
        if missing_by_mode[mode]:
            title += "\n" + ", ".join(missing_by_mode[mode]) + " unavailable in this run"
        ax.set_title(title, fontsize=10.5, color="#0F172A", pad=30)
        handles = [
            Patch(facecolor=color, label=label)
            for method, _key, label, color in speedup_series
            if method in configured
        ]
        ax.legend(
            handles=handles,
            frameon=False,
            fontsize=8,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=max(1, len(handles)),
            columnspacing=1.3,
            handlelength=1.2,
        )
    fig.suptitle(
        "CUDA fused GLA kernel speedup (reference median / kernel median; > 1 = faster)",
        fontsize=12,
        color="#0F172A",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    _save_figure_atomic(fig, dest)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark the fused CUDA gated linear attention kernel.")
    parser.add_argument("--config", default="configs/full.yaml", help="YAML benchmark config path")
    parser.add_argument("--output", default=None, help="output directory (overrides config output_dir)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    command_parts = ["python", "-m", "fused_linear_attention_kernel.benchmark", "--config", _display_path(args.config)]
    if args.output is not None:
        command_parts += ["--output", _display_path(args.output)]
    command = " ".join(command_parts)
    manifest = run_benchmark(config, config_path=args.config, output_dir=args.output, command=command)
    env = manifest["environment"]
    print(
        "done: "
        f"{env['gpu_name']}, torch {env['torch_version']}, CUDA {env['cuda_runtime']}, "
        f"nvcc {env['nvcc_version']}, outputs in {_display_path(args.output or config['output_dir'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
