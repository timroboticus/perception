"""Runs other people's vision models on what a robot sees."""

from perception.detector import Detection, Detector, Seen
from perception.find import Eyes, FindObject
from perception.floor import FloorWatcher, FreeFloor, Glance, Lens, OnFloor, look_closer, on_floor
from perception.get import model_path
from perception.go_to import GoTo

__version__ = "0.11.0"
__all__ = [
    "Detection",
    "Detector",
    "Eyes",
    "FindObject",
    "FloorWatcher",
    "FreeFloor",
    "Glance",
    "GoTo",
    "Lens",
    "OnFloor",
    "Seen",
    "look_closer",
    "model_path",
    "on_floor",
]
