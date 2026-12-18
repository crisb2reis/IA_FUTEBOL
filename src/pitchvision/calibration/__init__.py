"""Calibration and 2D projection modules."""

from pitchvision.calibration.homography import (
    HomographyEstimate,
    KeypointHomographyCalibrator,
    ManualAnchorCalibrator,
    NullCalibrator,
    PitchCalibrator,
    build_calibrator,
    is_homography_plausible,
    smooth_homography_matrix,
    solve_homography_ransac,
)
from pitchvision.calibration.lens import LensUndistorter
from pitchvision.calibration.projection import (
    bbox_center_point,
    bbox_foot_point,
    compute_projection_error_m,
    project_point_to_surface,
)

__all__ = [
    "HomographyEstimate",
    "KeypointHomographyCalibrator",
    "LensUndistorter",
    "ManualAnchorCalibrator",
    "NullCalibrator",
    "PitchCalibrator",
    "bbox_center_point",
    "bbox_foot_point",
    "build_calibrator",
    "compute_projection_error_m",
    "is_homography_plausible",
    "project_point_to_surface",
    "smooth_homography_matrix",
    "solve_homography_ransac",
]
