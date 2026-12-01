"""Local file_write tool (no strands_tools.file_write — removed in tools 0.9.0)."""

from __future__ import annotations

import logging
import os

from strands import tool

from tools.file_read import ARTIFACTS_DIR, _resolve_path

logger = logging.getLogger("strands-agent")


@tool
def file_write(path: str, content: str = "") -> str:
    """Write text content to a file under the artifacts directory.

    Prefer a bare filename (e.g. report.md). CRITICAL: content must always be passed.

    Args:
        path: Absolute path or artifacts-relative path.
        content: Full file content to write. REQUIRED.
    """
    if not isinstance(path, str) or not path.strip():
        return "Error: path is required"
    if not content:
        return (
            "Error: content parameter is required. "
            "Pass the full content as file_write(path='...', content='...')."
        )
    original = path.strip()
    logger.info("###### file_write: %s ######", original)
    try:
        remapped = _resolve_path(original)
    except ValueError as e:
        return f"Error: invalid path ({e})"
    parent = os.path.dirname(remapped) or remapped
    try:
        os.makedirs(ARTIFACTS_DIR, exist_ok=True)
        os.makedirs(parent, exist_ok=True)
    except OSError as e:
        return f"Error: could not create directory for {remapped}: {e}"
    try:
        with open(remapped, "w", encoding="utf-8") as f:
            f.write(content)
    except OSError as e:
        return f"Error: failed to write {remapped}: {e}"
    return f"File saved: {remapped} ({len(content)} characters)"
