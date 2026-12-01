"""Local builtin tools (replacements for strands_tools current_time/file_*)."""

from tools.current_time import current_time
from tools.file_read import file_read
from tools.file_write import file_write

__all__ = ["current_time", "file_read", "file_write"]
