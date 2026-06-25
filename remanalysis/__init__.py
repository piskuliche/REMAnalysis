"""Analysis of walker diffusion in replica-exchange MD (REMD) logs."""

from __future__ import annotations

from . import analysis, animation, parsing, plotting
from .parsing import parse_log

__all__ = ["analysis", "animation", "parsing", "plotting", "parse_log"]
__version__ = "0.1.0"
