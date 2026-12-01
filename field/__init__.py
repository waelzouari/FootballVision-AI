"""Validated pitch calibration and projection primitives."""

from .calibration import PitchCalibration, estimate_pitch_calibration
from .boundary import PitchBoundary, TemporalPitchBoundarySmoother, detect_pitch_boundary
from .config import load_pitch_calibration
from .line_detection import PitchGeometryCandidates, detect_pitch_geometry
from .pitch_view import write_pitch_view

__all__ = [
    "PitchCalibration",
    "PitchBoundary",
    "TemporalPitchBoundarySmoother",
    "estimate_pitch_calibration",
    "load_pitch_calibration",
    "PitchGeometryCandidates",
    "detect_pitch_geometry",
    "detect_pitch_boundary",
    "write_pitch_view",
]
