"""S2: Full-resolution subpixel book measurement (purely in scan pixel coordinates)."""

from .subpixel import (
    iter_native_pages,
    measure_book,
    measure_page_array,
)

__all__ = [
    "iter_native_pages",
    "measure_book",
    "measure_page_array",
]
