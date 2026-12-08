"""S3 / M1: Discrete publisher specification inversion from subpixel measurements."""

from .hierarchy import BookHierarchy, HierarchyLevel, invert_book_hierarchy
from .invert import invert_book_spec
from .tables import (
    ALL_SIZE_CODES,
    BODY_SIZE_CODES,
    TRACKING_GRID_EM,
    TRIM_SIZES_MM,
    leading_rules_for_size,
)

__all__ = [
    "ALL_SIZE_CODES",
    "BODY_SIZE_CODES",
    "TRACKING_GRID_EM",
    "TRIM_SIZES_MM",
    "BookHierarchy",
    "HierarchyLevel",
    "invert_book_hierarchy",
    "invert_book_spec",
    "leading_rules_for_size",
]
