"""Local file_read tool (no strands_tools.file_read — removed in tools 0.9.0)."""

from __future__ import annotations

import logging
import os

from strands import tool

logger = logging.getLogger("strands-agent")

WORKING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(WORKING_DIR, "artifacts")
_MAX_CHARS = 200_000


def _resolve_path(path: str) -> str:
    raw = (path or "").strip().replace("\\", "/")
    while raw.startswith("./"):
        raw = raw[2:]
    if not raw:
        raise ValueError("empty path")
    if os.path.isabs(raw):
        return os.path.normpath(raw)
    for prefix in ("application/artifacts/", "artifacts/"):
        if raw.lower().startswith(prefix):
            raw = raw[len(prefix):]
            break
    joined = os.path.normpath(os.path.join(ARTIFACTS_DIR, raw.lstrip("/")))
    try:
        if os.path.commonpath([os.path.normpath(joined), os.path.normpath(ARTIFACTS_DIR)]) != os.path.normpath(
            ARTIFACTS_DIR
        ):
            joined = os.path.join(ARTIFACTS_DIR, os.path.basename(raw) or "file.bin")
    except ValueError:
        joined = os.path.join(ARTIFACTS_DIR, os.path.basename(raw) or "file.bin")
    return joined


@tool
def file_read(path: str) -> str:
    """Read a text file under the artifacts directory.

    Prefer a bare filename (e.g. report.md). Paths like artifacts/... are remapped.

    Args:
        path: Absolute path or artifacts-relative path.
    """
    if not isinstance(path, str) or not path.strip():
        return "Error: path is required"
    logger.info("###### file_read: %s ######", path.strip())
    try:
        full_path = _resolve_path(path)
    except ValueError as e:
        return f"Error: invalid path ({e})"
    try:
        with open(full_path, "r", encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        return f"Error: file not found: {full_path}"
    except IsADirectoryError:
        return f"Error: path is a directory: {full_path}"
    except UnicodeDecodeError:
        return f"Error: {full_path} is not UTF-8 text."
    except OSError as e:
        return f"Error: failed to read {full_path}: {e}"
    if len(text) > _MAX_CHARS:
        text = text[:_MAX_CHARS] + f"\n\n...[truncated at {_MAX_CHARS} characters]"
    return text
