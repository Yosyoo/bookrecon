"""S2: Full-resolution subpixel book measurement (purely in scan pixel coordinates)."""

from .dewarp import (
    DewarpResult,
    dewarp_page_if_curved,
    estimate_page_baseline_curvature,
    get_onnx_uvdoc_dewarper,
)
from .subpixel import (
    iter_native_pages,
    measure_book,
    measure_page_array,
)

__all__ = [
    "DewarpResult",
    "dewarp_page_if_curved",
    "estimate_page_baseline_curvature",
    "get_onnx_uvdoc_dewarper",
    "iter_native_pages",
    "measure_book",
    "measure_page_array",
]
