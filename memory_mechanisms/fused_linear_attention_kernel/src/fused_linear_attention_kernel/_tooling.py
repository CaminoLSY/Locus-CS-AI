"""Shared helpers for the verification-report modules.

Tool discovery is dynamic (environment variables, ``PATH``, ``CUDA_PATH``, and
``ProgramFiles``-derived directories); no local absolute paths are embedded in
source or emitted into report JSON. ``sanitize_text`` strips any drive-letter
or home-directory paths that third-party tools or exceptions may include.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Iterable, Sequence

from .kernel import find_nvcc

_WIN_PATH_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s'\"<>|,;)]*")
_HOME_PATH_RE = re.compile(r"(?:/Users/|/home/|\\\\Users\\\\)[^\s'\"<>|,;)]*")


def repo_root() -> Path | None:
    """Locate the repository root by walking up to the ``.git`` directory."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ".git").exists():
            return parent
    cwd = Path.cwd().resolve()
    for parent in (cwd, *cwd.parents):
        if (parent / ".git").exists():
            return parent
    return None


def relative_posix(path: str | os.PathLike[str]) -> str:
    """Repo-relative POSIX path when inside the repository, otherwise the basename."""
    resolved = Path(path).resolve()
    root = repo_root()
    if root is not None:
        try:
            return resolved.relative_to(root).as_posix()
        except ValueError:
            pass
    return resolved.name


def sha256_file(path: str | os.PathLike[str]) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_pin(paths: Iterable[str | os.PathLike[str]]) -> dict[str, str]:
    """Sorted mapping of repo-relative POSIX path -> SHA-256 of file bytes."""
    pinned: dict[str, str] = {}
    for path in paths:
        resolved = Path(path).resolve()
        pinned[relative_posix(resolved)] = sha256_file(resolved)
    return dict(sorted(pinned.items()))


def sanitize_text(text: object, *, limit: int = 300) -> str:
    """Collapse whitespace and replace local absolute paths with ``<path>``."""
    cleaned = _WIN_PATH_RE.sub("<path>", str(text))
    cleaned = _HOME_PATH_RE.sub("<path>", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:limit]


def _cuda_install_dirs() -> list[Path]:
    """Candidate CUDA toolkit root directories derived from ``nvcc`` / ``CUDA_PATH``."""
    roots: list[Path] = []
    nvcc = find_nvcc()
    if nvcc is not None:
        roots.append(Path(nvcc).resolve().parent.parent)
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        roots.append(Path(cuda_path))
    unique: list[Path] = []
    for root in roots:
        if root not in unique and root.is_dir():
            unique.append(root)
    return unique


def _find_tool(env_var: str, explicit_candidates: Sequence[Path], names: Sequence[str]) -> str | None:
    override = os.environ.get(env_var)
    if override and Path(override).is_file():
        return override
    for candidate in explicit_candidates:
        if candidate.is_file():
            return str(candidate)
    for name in names:
        on_path = shutil.which(name)
        if on_path:
            return on_path
    return None


def find_cuobjdump() -> str | None:
    exe = "cuobjdump.exe" if os.name == "nt" else "cuobjdump"
    names = (exe, "cuobjdump") if os.name == "nt" else ("cuobjdump",)
    candidates = [root / "bin" / exe for root in _cuda_install_dirs()]
    return _find_tool("CUOBJDUMP", candidates, names)


def find_compute_sanitizer() -> str | None:
    candidates: list[Path] = []
    for root in _cuda_install_dirs():
        if os.name == "nt":
            candidates.extend(
                [
                    root / "compute-sanitizer" / "compute-sanitizer.exe",
                    root / "bin" / "compute-sanitizer.exe",
                ]
            )
        else:
            candidates.extend([root / "compute-sanitizer" / "compute-sanitizer", root / "bin" / "compute-sanitizer"])
    names = (
        ("compute-sanitizer.exe", "compute-sanitizer.bat", "compute-sanitizer")
        if os.name == "nt"
        else ("compute-sanitizer",)
    )
    return _find_tool("COMPUTE_SANITIZER", candidates, names)


def find_ncu() -> str | None:
    """Locate ``ncu.exe`` on PATH, via ``NCU``, or under Program Files/NVIDIA Corporation."""
    override = os.environ.get("NCU")
    if override and Path(override).is_file():
        return override
    names = ("ncu.exe", "ncu.bat", "ncu") if os.name == "nt" else ("ncu",)
    for name in names:
        on_path = shutil.which(name)
        if on_path:
            return on_path
    roots: list[Path] = []
    for env_name in ("ProgramFiles", "ProgramW6432"):
        root = os.environ.get(env_name)
        if root:
            roots.append(Path(root) / "NVIDIA Corporation")
    for root in roots:
        if not root.is_dir():
            continue
        for pattern in ("Nsight Compute*/target/*/ncu.exe", "Nsight Compute*/ncu.exe"):
            for candidate in sorted(root.glob(pattern), reverse=True):
                if candidate.is_file():
                    return str(candidate)
        for suite in sorted(root.glob("Nsight Compute*"), reverse=True):
            for candidate in sorted(suite.glob("**/ncu.exe")):
                if candidate.is_file():
                    return str(candidate)
    return None


def run_tool(
    tool_path: str,
    args: Sequence[str],
    *,
    timeout: int = 600,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a CLI tool capturing text output; never raises on non-zero exit.

    On Windows a ``.bat``/``.cmd`` wrapper is invoked through a temporary
    wrapper script so quoted arguments survive ``cmd.exe`` parsing.
    """
    kwargs: dict[str, object] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if os.name == "nt" and tool_path.lower().endswith((".bat", ".cmd")):
        temp_dir = Path(tempfile.gettempdir())
        script = temp_dir / f".tmp-tool-{os.getpid()}-{uuid.uuid4().hex}.bat"
        quoted = " ".join(f'"{token}"' for token in [tool_path, *args])
        script.write_text(f"@echo off\r\ncall {quoted}\r\n", encoding="utf-8")
        try:
            return subprocess.run(
                ["cmd", "/d", "/c", str(script)],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                check=False,
                env=env,
                **kwargs,
            )
        finally:
            script.unlink(missing_ok=True)
    return subprocess.run(
        [tool_path, *args],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
        check=False,
        env=env,
        **kwargs,
    )


def version_line(text: str, pattern: str = r"Version\s+([0-9][0-9A-Za-z.\-]*)") -> str | None:
    match = re.search(pattern, text)
    return match.group(1) if match else None
