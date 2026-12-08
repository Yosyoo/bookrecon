"""BookRecon v12 Tier-B L4 Discrete-StyleSheet Native PDF Facsimile Engine (`--engine facsimile`)."""

from .abs_font import (
    FontState,
    estimate_page_ink_gain,
    infer_line_fonts_analysis_by_synthesis,
)
from .engine import FacsimilePageTelemetry, FacsimileResult, run_facsimile_reconstruction
from .layers import (
    FigureLayer,
    PageVectorLayers,
    ShadedRect,
    SolidMarker,
    VectorRule,
    extract_page_vector_layers,
)
from .line_fitter import (
    FacsimileLine,
    build_facsimile_preamble,
    build_initial_facsimile_lines,
    emit_facsimile_page_typst,
    register_lines_subpixel,
)
from .native_renderer import (
    MathXObjectCompiler,
    NativeFontBank,
    build_native_facsimile_page,
    build_native_font_bank,
    count_pdf_image_xobjects,
    emit_and_render_native_pdf,
)
from .residual_healer import (
    deduplicate_overlapping_lines,
    detect_closed_boxes,
    detect_residual_wavy_underlines,
    heal_fragmented_math_clusters,
    heal_high_residual_lines,
    promote_math_lines_via_local_vl,
)
from .stylesheet import (
    BookStyleSheet,
    BookStyleSpec,
    bind_lines_to_stylesheet,
    build_book_stylesheet,
    infer_book_period_style,
    normalize_text_period_style,
    snap_discrete_size_pt,
)

__all__ = [
    "BookStyleSheet",
    "BookStyleSpec",
    "FacsimileLine",
    "FacsimilePageTelemetry",
    "FacsimileResult",
    "FigureLayer",
    "FontState",
    "MathXObjectCompiler",
    "NativeFontBank",
    "PageVectorLayers",
    "ShadedRect",
    "SolidMarker",
    "VectorRule",
    "bind_lines_to_stylesheet",
    "build_book_stylesheet",
    "build_facsimile_preamble",
    "build_initial_facsimile_lines",
    "build_native_facsimile_page",
    "build_native_font_bank",
    "count_pdf_image_xobjects",
    "deduplicate_overlapping_lines",
    "detect_closed_boxes",
    "detect_residual_wavy_underlines",
    "emit_and_render_native_pdf",
    "emit_facsimile_page_typst",
    "estimate_page_ink_gain",
    "extract_page_vector_layers",
    "heal_fragmented_math_clusters",
    "heal_high_residual_lines",
    "infer_book_period_style",
    "infer_line_fonts_analysis_by_synthesis",
    "normalize_text_period_style",
    "promote_math_lines_via_local_vl",
    "register_lines_subpixel",
    "run_facsimile_reconstruction",
    "snap_discrete_size_pt",
]
