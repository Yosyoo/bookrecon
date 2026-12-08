"""S5 / M4: Physical line assembly, grid-constrained render-and-compare decoding, and layout consistency."""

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
    "DecodedLine",
    "DecodedPage",
    "RenderCompareScorer",
    "ReviewItem",
    "decode_book_to_program",
    "decode_page_array",
    "slot_candidates",
]
