"""Eunomos 模組化介面元件套件。"""

from .arrangement_view import ArrangementTrackLane, ArrangementViewWidget
from .command_console import CommandConsoleWidget
from .master_meter_panel import LufsBarWidget, MasterMeterPanelWidget
from .mixer_panel import (
    MasterStripWidget,
    MixerPanelWidget,
    PeakBarWidget,
    StereoMeterWidget,
    TrackStripWidget,
    configure_compact_spin,
)
from .terminal_panel import TerminalPanel
from .piano_roll import PianoRollDialog, PianoRollWidget
from .transport_bar import TransportBarWidget

__all__ = [
    "ArrangementTrackLane",
    "ArrangementViewWidget",
    "CommandConsoleWidget",
    "LufsBarWidget",
    "MasterMeterPanelWidget",
    "MasterStripWidget",
    "StereoMeterWidget",
    "MixerPanelWidget",
    "PeakBarWidget",
    "PianoRollDialog",
    "PianoRollWidget",
    "TerminalPanel",
    "TrackStripWidget",
    "TransportBarWidget",
    "configure_compact_spin",
]
