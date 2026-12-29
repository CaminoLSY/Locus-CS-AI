"""Compile-on-demand ctypes wrapper for the standalone CUDA GLA kernel.

The CUDA source (``cuda/gla.cu``) is built with ``nvcc`` into a shared library
inside a content-addressed directory under the system temporary directory
(``<temp>/locus_gla_build/<sha256>/``). Nothing is written into the repository
and no PyTorch C++ extension is built, so the package imports cleanly on
CPU-only machines without ``nvcc``.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path

import torch

from .reference import validate_gla_inputs

SUPPORTED_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {(64, 64), (64, 128), (128, 64), (128, 128)}
)
DEFAULT_CUDA_ARCH = "89"
ARCH_ENV_VAR = "LOCUS_GLA_CUDA_ARCH"

_CUDA_SOURCE = Path(__file__).resolve().parent / "cuda" / "gla.cu"
_BUILD_LOCK = threading.Lock()
_LIB_LOCK = threading.Lock()
_LOADED_LIB: ctypes.CDLL | None = None
_NVCC_VERSION_CACHE: dict[str, str] = {}


def find_nvcc() -> str | None:
    """Locate ``nvcc`` via ``NVCC``, ``PATH``, ``CUDA_PATH``, or default install dirs."""
    override = os.environ.get("NVCC")
    if override and Path(override).is_file():
        return override
    on_path = shutil.which("nvcc")
    if on_path:
        return on_path
    suffixes = ("nvcc.exe",) if os.name == "nt" else ("nvcc",)
    candidates: list[Path] = []
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates.extend(Path(cuda_path) / "bin" / name for name in suffixes)
    if os.name == "nt":
        for env_name in ("ProgramFiles", "ProgramW6432"):
            root = os.environ.get(env_name)
            if root:
                toolkit = Path(root) / "NVIDIA GPU Computing Toolkit" / "CUDA"
                candidates.extend(
                    sorted((p / "bin" / "nvcc.exe" for p in toolkit.glob("v*")), reverse=True)
                )
    else:
        candidates.append(Path("/usr/local/cuda/bin/nvcc"))
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _nvcc_version_text(nvcc: str) -> str:
    cached = _NVCC_VERSION_CACHE.get(nvcc)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [nvcc, "--version"], capture_output=True, text=True, errors="replace", timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError):
        version = "unknown"
    else:
        version = (proc.stdout or proc.stderr).strip() if proc.returncode == 0 else "unknown"
    _NVCC_VERSION_CACHE[nvcc] = version
    return version


def _find_vcvars64() -> str | None:
    """Locate ``vcvars64.bat`` dynamically (Windows only; no hard-coded drive paths)."""
    if os.name != "nt":
        return None
    candidates: list[Path] = []
    program_files_x86 = os.environ.get("ProgramFiles(x86)")
    if program_files_x86:
        vswhere = Path(program_files_x86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        if vswhere.is_file():
            try:
                proc = subprocess.run(
                    [
                        str(vswhere),
                        "-latest",
                        "-products",
                        "*",
                        "-requires",
                        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                        "-property",
                        "installationPath",
                    ],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=60,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                proc = None
            if proc is not None and proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    install_path = line.strip()
                    if install_path:
                        candidates.append(
                            Path(install_path) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                        )
    for env_name in ("ProgramFiles", "ProgramW6432"):
        root = os.environ.get(env_name)
        if root:
            vs_root = Path(root) / "Microsoft Visual Studio"
            candidates.extend(
                sorted(vs_root.glob("*/*/VC/Auxiliary/Build/vcvars64.bat"), reverse=True)
            )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _cuda_arch() -> str:
    arch = os.environ.get(ARCH_ENV_VAR, DEFAULT_CUDA_ARCH).strip()
    if not re.fullmatch(r"\d{2,3}", arch):
        raise RuntimeError(f"{ARCH_ENV_VAR} must be a CUDA arch number such as '89' or '80', got {arch!r}")
    return arch


def _build_flags(arch: str) -> list[str]:
    compute = f"compute_{arch}"
    flags = [
        "-O3",
        "-std=c++17",
        "-shared",
        "-gencode",
        f"arch={compute},code=sm_{arch}",
        "-gencode",
        f"arch={compute},code={compute}",
    ]
    if os.name == "nt":
        flags += ["-Xcompiler", "/MD", "-Xcompiler", "/O2"]
    else:
        flags += ["-Xcompiler", "-fPIC"]
    return flags


def _cache_key(source: bytes, flags: list[str], nvcc_version: str) -> str:
    digest = hashlib.sha256()
    digest.update(source)
    digest.update(b"\0")
    digest.update("\0".join(flags).encode("utf-8"))
    digest.update(b"\0")
    digest.update(os.name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(nvcc_version.encode("utf-8"))
    return digest.hexdigest()


def _compile(nvcc: str, source: Path, output: Path, flags: list[str]) -> None:
    nvcc_line = " ".join(f'"{token}"' for token in [nvcc, *flags, "-o", str(output), str(source)])
    if os.name == "nt":
        # Launch through a short .bat file so MSVC's vcvars64.bat and the nvcc
        # command line do not need nested cmd.exe quoting.
        vcvars: str | None = None
        if shutil.which("cl") is None:
            vcvars = _find_vcvars64()
            if vcvars is None:
                raise RuntimeError(
                    "nvcc on Windows requires the MSVC host compiler (cl.exe) and vcvars64.bat was not "
                    "found. Run from a Visual Studio Developer Command Prompt or set NVCC."
                )
        script = output.parent / f".tmp-build-{os.getpid()}-{uuid.uuid4().hex}.bat"
        lines = ["@echo off"]
        if vcvars is not None:
            lines.append(f'call "{vcvars}"')
        lines.append(nvcc_line)
        script.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
        try:
            command: list[str] = ["cmd", "/d", "/c", str(script)]
            proc = subprocess.run(
                command, capture_output=True, text=True, errors="replace", timeout=600, check=False
            )
        finally:
            script.unlink(missing_ok=True)
    else:
        command = [nvcc, *flags, "-o", str(output), str(source)]
        proc = subprocess.run(
            command, capture_output=True, text=True, errors="replace", timeout=600, check=False
        )
    if proc.returncode != 0 or not output.is_file():
        details = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
        raise RuntimeError(
            f"nvcc build of the GLA CUDA kernel failed (exit code {proc.returncode}):\n{details}"
        )


def build_kernel() -> Path:
    """Return the path to the built shared library, compiling it if needed."""
    nvcc = find_nvcc()
    if nvcc is None:
        raise RuntimeError(
            "nvcc was not found. Install the CUDA toolkit (>= 12), put nvcc on PATH, "
            "or set the NVCC or CUDA_PATH environment variable."
        )
    arch = _cuda_arch()
    flags = _build_flags(arch)
    source = _CUDA_SOURCE.read_bytes()
    key = _cache_key(source, flags, _nvcc_version_text(nvcc))
    build_dir = Path(tempfile.gettempdir()) / "locus_gla_build" / key
    suffix = ".dll" if os.name == "nt" else ".so"
    lib_name = f"gla_kernel{suffix}"
    lib_path = build_dir / lib_name

    with _BUILD_LOCK:
        if lib_path.is_file():
            return lib_path
        build_dir.mkdir(parents=True, exist_ok=True)
        tmp_out = build_dir / f".tmp-gla-{os.getpid()}-{uuid.uuid4().hex}{suffix}"
        try:
            _compile(nvcc, _CUDA_SOURCE, tmp_out, flags)
            try:
                os.replace(tmp_out, lib_path)
            except OSError:
                # Another process may have installed the same content-addressed
                # build first (or the library is already loaded on Windows).
                if not lib_path.is_file():
                    raise
        finally:
            tmp_out.unlink(missing_ok=True)
    if not lib_path.is_file():
        raise RuntimeError("nvcc build finished without producing the GLA kernel library")
    return lib_path


def load_library() -> ctypes.CDLL:
    """Load and cache the compiled kernel library, binding ``launch_gla``."""
    global _LOADED_LIB
    if _LOADED_LIB is not None:
        return _LOADED_LIB
    with _LIB_LOCK:
        if _LOADED_LIB is None:
            lib_path = build_kernel()
            lib = ctypes.CDLL(str(lib_path))
            launch = lib.launch_gla
            launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
            launch.restype = ctypes.c_int
            _LOADED_LIB = lib
        return _LOADED_LIB


def kernel_available() -> bool:
    """Return True if the CUDA kernel can be built and loaded on this machine."""
    try:
        load_library()
    except Exception:
        return False
    return True


def gla_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """Run the fused CUDA GLA recurrence on contiguous float32 CUDA tensors.

    Supports ``DK, DV in {64, 128}``, arbitrary ``B >= 0``, ``H >= 0``, ``T >= 0``.
    Non-contiguous inputs are made contiguous. Launches on the current PyTorch
    CUDA stream of ``q.device``.
    """
    q, k, g, v = validate_gla_inputs(q, k, g, v, supported_dk_dv=SUPPORTED_SHAPES)
    if q.device.type != "cuda":
        raise ValueError(f"gla_cuda requires CUDA tensors, got device {q.device}")
    b, h, t, dk = q.shape
    dv = v.shape[3]
    out = torch.empty((b, h, t, dv), dtype=torch.float32, device=q.device)
    lib = load_library()
    with torch.cuda.device(q.device):
        stream = torch.cuda.current_stream(q.device).cuda_stream
        rc = lib.launch_gla(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(k.data_ptr()),
            ctypes.c_void_p(g.data_ptr()),
            ctypes.c_void_p(v.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            int(b),
            int(h),
            int(t),
            int(dk),
            int(dv),
            ctypes.c_void_p(int(stream)),
        )
    if rc != 0:
        raise RuntimeError(f"launch_gla returned CUDA error code {rc}")
    return out
