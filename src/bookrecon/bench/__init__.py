"""300-DPI zero-dilation strict evaluation and diagnostic page-pair visual metrics."""

from .strict_eval import (
    StrictL4Report,
    StrictPageMetrics,
    evaluate_l4_strict,
)
from .visual_metrics import (
    PageVisualScore,
    build_red_blue_diff,
    evaluate_page_pair,
)

__all__ = [
    "PageVisualScore",
    "StrictL4Report",
    "StrictPageMetrics",
    "build_red_blue_diff",
    "evaluate_l4_strict",
    "evaluate_page_pair",
]
