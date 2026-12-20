"""Runs other people's vision models on what a robot sees."""

from perception.detector import Detection, Detector, Seen
from perception.find import Eyes, FindObject
from perception.get import model_path

__version__ = "0.2.0"
__all__ = ["Detection", "Detector", "Eyes", "FindObject", "Seen", "model_path"]
