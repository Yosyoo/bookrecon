"""Declarative XeLaTeX book reconstruction: MLLM+metrology BookTemplate -> SemanticBook -> book.tex."""

from .emitter import TexCompileResult, compile_book_tex, emit_book_tex
from .feedback import (
    FeedbackRoundRecord,
    PageVisualScore,
    TexFeedbackResult,
    evaluate_page_pair,
    query_mllm_visual_feedback,
    run_tex_visual_feedback_loop,
)
from .mllm_composer import (
    call_mllm_vision,
    compose_page_tex_with_mllm,
    repair_compile_error_with_mllm,
    sanitize_page_body_tex,
    verify_tex_character_fidelity,
    vlm_is_configured,
)
from .semantic import FootnoteItem, SemanticBlock, SemanticBook, SemanticPage, extract_semantic_book
from .template import (
    BookTemplate,
    FolioTemplate,
    FootnoteTemplate,
    HeaderTemplate,
    QuoteTemplate,
    SmallBodyTemplate,
    infer_book_template_from_program,
    query_mllm_book_template,
)

__all__ = [
    "BookTemplate",
    "FeedbackRoundRecord",
    "FolioTemplate",
    "FootnoteItem",
    "FootnoteTemplate",
    "HeaderTemplate",
    "PageVisualScore",
    "QuoteTemplate",
    "SemanticBlock",
    "SemanticBook",
    "SemanticPage",
    "SmallBodyTemplate",
    "TexCompileResult",
    "TexFeedbackResult",
    "call_mllm_vision",
    "compile_book_tex",
    "compose_page_tex_with_mllm",
    "emit_book_tex",
    "evaluate_page_pair",
    "extract_semantic_book",
    "infer_book_template_from_program",
    "query_mllm_book_template",
    "query_mllm_visual_feedback",
    "repair_compile_error_with_mllm",
    "run_tex_visual_feedback_loop",
    "sanitize_page_body_tex",
    "verify_tex_character_fidelity",
    "vlm_is_configured",
]
