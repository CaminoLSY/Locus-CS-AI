"""Compile the GLA CUDA kernel with ``ptxas -v`` and record register/spill usage.

Usage::

    python -m fused_linear_attention_kernel.regcheck --output results/ptxas_register_report.json

The kernel is compiled to a temporary cubin for a single architecture (default
``sm_89``) with ``-O3 --ptxas-options=-v`` (same optimization flags as the
benchmark build, no ``--use_fast_math``). ``ptxas`` statistics are parsed in
memory; only structured per-kernel fields are written to JSON.
"""
from __future__ import annotations

import argparse
import re
import tempfile
from pathlib import Path
from typing import Any, Sequence

from ._io import atomic_write_json
from ._tooling import code_pin
from .kernel import _CUDA_SOURCE, _run_nvcc, find_nvcc, nvcc_version_info

DEFAULT_ARCH = "89"
DEFAULT_OUTPUT = "results/ptxas_register_report.json"

_ENTRY_RE = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_LABEL_RE = re.compile(r"gla_kernelI(.+?)Li(\d+)ELi(\d+)EE")
_SPILL_RE = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
_REG_RE = re.compile(r"Used (\d+) registers")
_SMEM_RE = re.compile(r"(\d+) bytes smem")


def label_from_symbol(symbol: str) -> str:
    """Map a mangled ``gla_kernel<T, DK, DV>`` symbol to e.g. ``bf16_DK64_DV128``."""
    match = _LABEL_RE.search(symbol)
    if not match:
        return symbol
    type_token, dk, dv = match.groups()
    if type_token in ("f", "float"):
        dtype = "fp32"
    elif "__nv_bfloat16" in type_token:
        dtype = "bf16"
    elif "__half" in type_token:
        dtype = "fp16"
    else:
        dtype = type_token
    return f"{dtype}_DK{dk}_DV{dv}"


def parse_ptxas_output(text: str) -> list[dict[str, Any]]:
    """Parse ``ptxas -v`` output into per-entry register/spill/smem records."""
    raw_entries: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        entry = _ENTRY_RE.search(line)
        if entry:
            symbol = entry.group(1)
            current = {
                "label": label_from_symbol(symbol),
                "symbol": symbol,
                "registers_per_thread": None,
                "spill_store_bytes": 0,
                "spill_load_bytes": 0,
                "stack_frame_bytes": 0,
                "smem_bytes_static": 0,
            }
            raw_entries.append(current)
            continue
        if current is None:
            continue
        spill = _SPILL_RE.search(line)
        if spill:
            current["stack_frame_bytes"] = int(spill.group(1))
            current["spill_store_bytes"] = int(spill.group(2))
            current["spill_load_bytes"] = int(spill.group(3))
            continue
        regs = _REG_RE.search(line)
        if regs:
            current["registers_per_thread"] = int(regs.group(1))
            smem = _SMEM_RE.search(line)
            if smem:
                current["smem_bytes_static"] = int(smem.group(1))
    parsed = [entry for entry in raw_entries if entry["registers_per_thread"] is not None]
    return sorted(parsed, key=lambda item: str(item["label"]))


def compile_ptxas_log(arch: str = DEFAULT_ARCH) -> str:
    """Compile ``gla.cu`` to a temporary cubin and return the combined nvcc/ptxas text."""
    nvcc = find_nvcc()
    if nvcc is None:
        raise RuntimeError("nvcc was not found; cannot generate the ptxas register report")
    flags = ["-O3", "-std=c++17", "-cubin", f"-arch=sm_{arch}", "--ptxas-options=-v"]
    with tempfile.TemporaryDirectory(prefix="locus_gla_regcheck_") as tmp_dir:
        output = Path(tmp_dir) / "gla.cubin"
        returncode, stdout, stderr = _run_nvcc(nvcc, _CUDA_SOURCE, output, flags)
    if returncode != 0:
        raise RuntimeError(f"nvcc cubin compile for sm_{arch} failed with exit code {returncode}")
    return stdout + "\n" + stderr


def generate_report(arch: str = DEFAULT_ARCH) -> dict[str, Any]:
    """Compile with ``ptxas -v`` and return the structured register report."""
    log = compile_ptxas_log(arch)
    entries = parse_ptxas_output(log)
    if not entries:
        raise RuntimeError("ptxas output did not contain any kernel register statistics")
    info = nvcc_version_info()
    all_zero_spill = all(
        entry["spill_store_bytes"] == 0 and entry["spill_load_bytes"] == 0 for entry in entries
    )
    return {
        "nvcc_version": info["version"],
        "nvcc_release": info["release"],
        "arch": f"sm_{arch}",
        "compile_flags": f"-O3 -std=c++17 -cubin -arch=sm_{arch} --ptxas-options=-v",
        "kernel_count": len(entries),
        "kernels": entries,
        "all_zero_spill": bool(all_zero_spill),
        "code_pin": code_pin([_CUDA_SOURCE, Path(__file__).resolve().parent / "kernel.py", Path(__file__)]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record ptxas register/spill statistics for the GLA kernel.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="path for the JSON report")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help="CUDA architecture number (default 89)")
    args = parser.parse_args(argv)
    report = generate_report(arch=str(args.arch))
    atomic_write_json(args.output, report)
    total_spill = sum(entry["spill_store_bytes"] + entry["spill_load_bytes"] for entry in report["kernels"])
    print(
        f"ptxas: {report['kernel_count']} kernels on {report['arch']}, "
        f"all_zero_spill={report['all_zero_spill']}, total spill bytes={total_spill}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
