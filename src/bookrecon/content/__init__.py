"""S5 / M4: Physical line assembly, OCR/VL decoding, render-and-compare lattice, and CLReq rules."""

from .clreq import (
    PUNCTUATION_PROFILES,
    CharClass,
    LineLayoutAnalysis,
    PunctuationProfile,
    classify_char,
    measure_line_layout,
    select_punctuation_profile,
)
from .decoder import (
    DecodedLine,
    DecodedPage,
    ReviewItem,
    decode_book_to_program,
    decode_page_array,
)
from .lattice import (
    RenderCompareScorer,
    slot_candidates,
)

__all__ = [
    "PUNCTUATION_PROFILES",
    "CharClass",
    "DecodedLine",
    "DecodedPage",
    "LineLayoutAnalysis",
    "PunctuationProfile",
    "RenderCompareScorer",
    "ReviewItem",
    "classify_char",
    "decode_book_to_program",
    "decode_page_array",
    "measure_line_layout",
    "select_punctuation_profile",
    "slot_candidates",
]
