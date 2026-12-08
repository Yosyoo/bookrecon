"""Forward print-scan model: geometric warp (S7) and optical/ink degradation (S8)."""

from .degrade import apply_degradation, estimate_degradation
from .joint_geom import (
    JointGeometryResult,
    estimate_joint_geometry,
    evaluate_geometry_against_truth,
    fit_geometry_from_correspondences,
    render_pdf_page_gray,
)
from .warp import (
    ideal_to_scan,
    random_geometry_field,
    scan_to_ideal,
    warp_ideal_image,
)

__all__ = [
    "JointGeometryResult",
    "apply_degradation",
    "estimate_degradation",
    "estimate_joint_geometry",
    "evaluate_geometry_against_truth",
    "fit_geometry_from_correspondences",
    "ideal_to_scan",
    "random_geometry_field",
    "render_pdf_page_gray",
    "scan_to_ideal",
    "warp_ideal_image",
]
