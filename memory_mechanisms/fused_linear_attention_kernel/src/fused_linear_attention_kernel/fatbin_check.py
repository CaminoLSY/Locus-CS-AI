"""Verify the multi-architecture fatbin embedded in the built GLA shared library.

Builds (or reuses the cached) shared library via ``kernel.build_kernel()`` and
inspects it with ``cuobjdump --list-elf`` / ``--list-ptx``. Only parsed
architecture names and versions are written to JSON; generated library paths
and raw tool logs never enter the report.

Usage::

    python -m fused_linear_attention_kernel.fatbin_check --output results/nvcc_fatbin_report.json
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Sequence

from ._io import atomic_write_json
from ._tooling import code_pin, find_cuobjdump, run_tool
from .kernel import _CUDA_SOURCE, build_kernel, cuda_arches, nvcc_version_info

DEFAULT_OUTPUT = "results/nvcc_fatbin_report.json"


def parse_elf_targets(text: str) -> list[str]:
    """Return sorted ``sm_XX`` targets listed by ``cuobjdump --list-elf``."""
    found = {f"sm_{match}" for match in re.findall(r"\.sm_(\d+)\.cubin", text)}
    return sorted(found, key=lambda token: int(token.split("_")[1]))


def parse_ptx_targets(text: str) -> list[str]:
    """Return sorted ``compute_XX`` targets listed by ``cuobjdump --list-ptx``."""
    found = {f"compute_{match}" for match in re.findall(r"\.(?:sm|compute)_(\d+)\.ptx", text)}
    return sorted(found, key=lambda token: int(token.split("_")[1]))


def _device_label() -> str | None:
    try:
        import torch
    except Exception:  # noqa: BLE001 - torch is a hard dependency, but stay defensive for reports
        return None
    try:
        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability(0)
        return f"sm_{major}{minor} ({torch.cuda.get_device_name(0)})"
    except Exception:  # noqa: BLE001 - best-effort environment label
        return None


def generate_report() -> dict[str, Any]:
    """Build the multi-arch library, inspect it with cuobjdump, and return the report."""
    library = build_kernel()
    cuobjdump = find_cuobjdump()
    if cuobjdump is None:
        raise RuntimeError("cuobjdump was not found next to nvcc or on PATH")
    elf_proc = run_tool(cuobjdump, ["--list-elf", str(library)], timeout=120)
    ptx_proc = run_tool(cuobjdump, ["--list-ptx", str(library)], timeout=120)
    if elf_proc.returncode != 0 or ptx_proc.returncode != 0:
        raise RuntimeError(
            f"cuobjdump inspection failed (elf exit {elf_proc.returncode}, ptx exit {ptx_proc.returncode})"
        )
    elf_targets = parse_elf_targets(elf_proc.stdout)
    ptx_targets = parse_ptx_targets(ptx_proc.stdout)
    requested = [f"sm_{arch}" for arch in cuda_arches()]
    info = nvcc_version_info()
    ptx_embedded = bool(ptx_targets)
    verified = bool(elf_targets) and all(target in elf_targets for target in requested) and ptx_embedded
    device = _device_label()
    package_dir = Path(__file__).resolve().parent
    return {
        "nvcc_version": info["version"],
        "nvcc_release": info["release"],
        "target_arches_requested": requested,
        "embedded_elf_targets": elf_targets,
        "elf_file_count": sum(
            1 for line in elf_proc.stdout.splitlines() if re.search(r"\.sm_\d+\.cubin", line)
        ),
        "ptx_targets": ptx_targets,
        "ptx_embedded": ptx_embedded,
        "cuobjdump_verified": bool(verified),
        "device_tested": device,
        "executed_and_benchmarked_on": device,
        "other_arches_structurally_verified_only": [
            target for target in requested if device is None or not device.startswith(target + " ")
        ],
        "code_pin": code_pin([_CUDA_SOURCE, package_dir / "kernel.py", Path(__file__)]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify embedded fatbin architectures with cuobjdump.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="path for the JSON report")
    args = parser.parse_args(argv)
    report = generate_report()
    atomic_write_json(args.output, report)
    print(
        f"fatbin: requested={report['target_arches_requested']} "
        f"embedded={report['embedded_elf_targets']} ptx={report['ptx_targets']} "
        f"verified={report['cuobjdump_verified']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
