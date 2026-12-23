"""舊「指令主控台」已由終端機取代；此模組保留相容名稱。"""

from __future__ import annotations

from .terminal_panel import TerminalPanel

CommandConsoleWidget = TerminalPanel

__all__ = ["CommandConsoleWidget", "TerminalPanel"]
