from datetime import datetime

from .registry import tool


@tool("current_datetime", "Get today's date, time and weekday.", {})
def current_datetime() -> str:
    return datetime.now().strftime("%A, %d %B %Y, %H:%M")
