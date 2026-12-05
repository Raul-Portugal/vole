"""Home-cage studies: cages recorded day and night for weeks (docs/HOMECAGE.md).

``clock`` places files on the room's clock and gives Zeitgeber time; ``study`` holds the cages, mice,
light schedule and events; ``series`` lists one cage's files with their gaps.
"""

from .clock import LightSchedule, start_from_container, start_from_name
from .series import CageTimeline, RecordingFile, describe_file, scan_folder
from .study import Cage, Event, HomeCageStudy, Mouse, read_events_csv

__all__ = [
    "Cage", "CageTimeline", "Event", "HomeCageStudy", "LightSchedule", "Mouse", "RecordingFile",
    "describe_file", "read_events_csv", "scan_folder", "start_from_container", "start_from_name",
]
