"""Non-text page region detection and reconstruction (tables, pure-vector diagrams, clean photos)."""

from .detect import NonTextRegion, detect_nontext_regions, detect_page_layout_and_nontext
from .layout import DocLayoutBox, doclayout_available, run_doclayout
from .reconstruct import (
    ReconstructedNonText,
    TableCell,
    parse_otsl_table,
    query_mllm_diagram_tikz,
    reconstruct_photo,
    reconstruct_table,
    reconstruct_vector_diagram,
    render_table_latex,
)

__all__ = [
    "DocLayoutBox",
    "NonTextRegion",
    "ReconstructedNonText",
    "TableCell",
    "detect_nontext_regions",
    "detect_page_layout_and_nontext",
    "doclayout_available",
    "parse_otsl_table",
    "query_mllm_diagram_tikz",
    "reconstruct_photo",
    "reconstruct_table",
    "reconstruct_vector_diagram",
    "render_table_latex",
    "run_doclayout",
]
