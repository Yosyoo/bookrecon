"""BookRecon v5 Frame-Anchored Typst Precision Engine & Per-Block Visual Surgery."""

from .emitter import TypstCompileResult, compile_book_typst, emit_book_typst
from .ir import (
    BookTypstPalette,
    InlineStyleSpan,
    RichBookIR,
    RichFrame,
    RichPageIR,
    build_rich_book_ir,
)
from .math_conv import latex_math_to_typst
from .prose_norm import normalize_prose_typography
from .rules import BookFolioSpec, BookGlobalRules, invert_book_global_rules
from .surgery import (
    BlockVisualAudit,
    TypstSurgeryResult,
    run_typst_visual_surgery_loop,
)

__all__ = [
    "BlockVisualAudit",
    "BookFolioSpec",
    "BookGlobalRules",
    "BookTypstPalette",
    "InlineStyleSpan",
    "RichBookIR",
    "RichFrame",
    "RichPageIR",
    "TypstCompileResult",
    "TypstSurgeryResult",
    "build_rich_book_ir",
    "compile_book_typst",
    "emit_book_typst",
    "invert_book_global_rules",
    "latex_math_to_typst",
    "normalize_prose_typography",
    "run_typst_visual_surgery_loop",
]
