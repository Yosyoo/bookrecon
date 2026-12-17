"""Stage 5: Character-level source metrology, multi-scale error attribution, and FeedbackRouter (V17.4)."""

from .char_metrology import (
    CharAlignmentPair,
    CharErrorSignature,
    MeasuredCharBox,
    analyze_char_error_signatures,
    measure_line_char_boxes,
)
from .error_attribution import (
    AttributedError,
    BookAttributionReport,
    ErrorRoute,
    ErrorScope,
    attribute_book_errors,
    attribute_page_errors,
)
from .feedback_router import (
    FeedbackActionRecord,
    FeedbackRouter,
    attempt_revectorize_page_rasters,
    inject_missing_figures_into_ir,
)
from .figure_fidelity import (
    FigureClass,
    FigureFidelityStatus,
    FigureFidelityVerdict,
    FigurePolicy,
    build_retained_raster_verdict,
    classify_figure_asset,
    is_figure_class_vectorizable,
    verify_revectorized_figure,
)
from .page_dimensions import (
    DimensionStatus,
    DimensionVerdict,
    PageVerificationDimensions,
    build_page_verification_dimensions,
    compute_render_artifact_sha256,
    has_reliable_geometry_trigger,
    summarize_verification_by_page_type,
)

__all__ = [
    "AttributedError",
    "BookAttributionReport",
    "CharAlignmentPair",
    "CharErrorSignature",
    "DimensionStatus",
    "DimensionVerdict",
    "ErrorRoute",
    "ErrorScope",
    "FeedbackActionRecord",
    "FeedbackRouter",
    "FigureClass",
    "FigureFidelityStatus",
    "FigureFidelityVerdict",
    "FigurePolicy",
    "MeasuredCharBox",
    "PageVerificationDimensions",
    "analyze_char_error_signatures",
    "attempt_revectorize_page_rasters",
    "attribute_book_errors",
    "attribute_page_errors",
    "build_page_verification_dimensions",
    "build_retained_raster_verdict",
    "classify_figure_asset",
    "compute_render_artifact_sha256",
    "has_reliable_geometry_trigger",
    "inject_missing_figures_into_ir",
    "is_figure_class_vectorizable",
    "measure_line_char_boxes",
    "summarize_verification_by_page_type",
    "verify_revectorized_figure",
]
