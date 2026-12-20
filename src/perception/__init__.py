"""Runs other people's vision models on what a robot sees."""

from perception.detector import Detection, Detector, Seen
from perception.find import Eyes, FindObject
from perception.get import model_path
from perception.go_to import GoTo

__version__ = "0.2.0"
__all__ = ["Detection", "Detector", "Eyes", "FindObject", "GoTo", "Seen", "model_path"]
