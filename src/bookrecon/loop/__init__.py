"""S9 / M6: Forward-domain residual analysis, error attribution, and MDL-gated closed loop."""

from .attribution import (
    AttributionDecision,
    ErrorCategory,
    attribute_residuals,
)
from .refine import (
    LoopIterationLog,
    LoopResult,
    refine_page_closed_loop,
)
from .residual import (
    LineResidualStats,
    MissingRegionBox,
    ResidualReport,
    SlotAnomaly,
    analyze_page_residuals,
    compute_huber_pixel_loss,
    compute_mdl_objective,
    predict_scan_page,
    save_residual_triptych,
)

__all__ = [
    "AttributionDecision",
    "ErrorCategory",
    "LineResidualStats",
    "LoopIterationLog",
    "LoopResult",
    "MissingRegionBox",
    "ResidualReport",
    "SlotAnomaly",
    "analyze_page_residuals",
    "attribute_residuals",
    "compute_huber_pixel_loss",
    "compute_mdl_objective",
    "predict_scan_page",
    "refine_page_closed_loop",
    "save_residual_triptych",
]
