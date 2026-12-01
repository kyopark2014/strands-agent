"""Local current_time tool (no strands_tools.current_time — removed in tools 0.9.0).

Ported from langgraph ``get_current_time`` (Asia/Seoul + Korean weekday).
"""

from __future__ import annotations

import datetime
import logging
from zoneinfo import ZoneInfo

from strands import tool

logger = logging.getLogger("strands-agent")

_KOREAN_WEEKDAYS = ("월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일")
_SEOUL = ZoneInfo("Asia/Seoul")


@tool
def current_time(format: str = "%Y-%m-%d %H:%M:%S") -> str:
    """Returns the current date and time in Asia/Seoul, including the Korean weekday.

    Example: "2026-08-08 15:51:06 (토요일)"

    Args:
        format: ``strftime`` pattern for the timestamp portion.
    """
    fmt = (format or "%Y-%m-%d %H:%M:%S").replace("'", "")
    now = datetime.datetime.now(_SEOUL)
    timestr = f"{now.strftime(fmt)} ({_KOREAN_WEEKDAYS[now.weekday()]})"
    logger.info("current_time: %s", timestr)
    return timestr
