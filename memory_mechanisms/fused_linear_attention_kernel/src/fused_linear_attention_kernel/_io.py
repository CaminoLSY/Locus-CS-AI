"""Small stdlib-only helpers for atomic result writes.

Every writer creates a sibling temporary file in the destination directory,
flushes and fsyncs it, then atomically replaces the destination with
``os.replace``. On any failure the temporary file is removed and the previous
destination (if any) is left untouched.
"""
from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def atomic_write_bytes(dest: str | os.PathLike[str], data: bytes) -> Path:
    """Atomically write ``data`` to ``dest`` via a sibling temp file."""
    path = Path(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def atomic_write_text(dest: str | os.PathLike[str], text: str, *, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text to ``dest``."""
    return atomic_write_bytes(dest, text.encode(encoding))


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def atomic_write_json(dest: str | os.PathLike[str], obj: Any, *, indent: int = 2) -> Path:
    """Atomically write ``obj`` as newline-terminated JSON."""
    text = json.dumps(obj, indent=indent, ensure_ascii=False, default=_json_default) + "\n"
    return atomic_write_text(dest, text)


def atomic_write_csv(
    dest: str | os.PathLike[str],
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
) -> Path:
    """Atomically write rows as CSV with a header row and ``\\n`` line endings."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames), extrasaction="raise", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return atomic_write_text(dest, buffer.getvalue())
