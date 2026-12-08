"""S3 / M1: Discrete publisher specification inversion, hierarchy swatches, and book template."""

from .book_census import (
    PageArchetypeProfile,
    WholeBookCensus,
    build_whole_book_detail_crops,
    build_whole_book_visual_boards,
    probe_exemplar_period_style,
    render_whole_book_exemplars,
    scan_whole_book_census,
)
from .hierarchy import BookHierarchy, HierarchyLevel, invert_book_hierarchy
from .invert import invert_book_spec
from .tables import (
    ALL_SIZE_CODES,
    BODY_SIZE_CODES,
    TRACKING_GRID_EM,
    TRIM_SIZES_MM,
    leading_rules_for_size,
)
from .template import (
    BookTemplate,
    FolioTemplate,
    FootnoteTemplate,
    HeaderTemplate,
    HeadingLevelTemplate,
    QuoteTemplate,
    SmallBodyTemplate,
    infer_book_template_from_program,
    query_mllm_book_template,
)

__all__ = [
    "ALL_SIZE_CODES",
    "BODY_SIZE_CODES",
    "TRACKING_GRID_EM",
    "TRIM_SIZES_MM",
    "BookHierarchy",
    "BookTemplate",
    "FolioTemplate",
    "FootnoteTemplate",
    "HeaderTemplate",
    "HeadingLevelTemplate",
    "HierarchyLevel",
    "PageArchetypeProfile",
    "QuoteTemplate",
    "SmallBodyTemplate",
    "WholeBookCensus",
    "build_whole_book_detail_crops",
    "build_whole_book_visual_boards",
    "infer_book_template_from_program",
    "invert_book_hierarchy",
    "invert_book_spec",
    "leading_rules_for_size",
    "probe_exemplar_period_style",
    "query_mllm_book_template",
    "render_whole_book_exemplars",
    "scan_whole_book_census",
]
