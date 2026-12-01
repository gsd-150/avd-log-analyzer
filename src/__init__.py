"""AVD security log analyzer core package (Python 3.14 only)."""

import sys


if sys.version_info[:2] != (3, 14):
    raise RuntimeError(
        "avd_log_analyzer 仅支持 Python 3.14；"
        f"当前解释器为 Python {sys.version_info.major}.{sys.version_info.minor}。"
    )

from .incident_builder import build_incidents
from .log_loader import LogValidationError, load_and_clean_logs
from .rules import RulesConfig, detect_all_rules

__all__ = [
    "LogValidationError",
    "RulesConfig",
    "build_incidents",
    "detect_all_rules",
    "load_and_clean_logs",
]
