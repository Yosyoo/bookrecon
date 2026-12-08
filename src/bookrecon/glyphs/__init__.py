"""S4 / M2: Multi-instance super-resolved glyph atlas, forward-domain font retrieval & reconstruction."""

from .atlas import (
    AtlasCharEntry,
    AtlasOutlier,
    GlyphAtlas,
    build_glyph_atlas,
    harvest_char_instances,
)
from .font_catalog import (
    FontFamilyEntry,
    InferredFontPalette,
    MultiScriptFontCatalog,
    discover_multiscript_catalog,
    infer_book_font_palette_mllm,
)
from .reconstruct import (
    FontReconstructionResult,
    reconstruct_font_from_atlas,
)
from .retrieve import (
    CandidateFont,
    FontMatchScore,
    FontRetrievalResult,
    discover_cjk_fonts,
    retrieve_font_from_atlas,
)

__all__ = [
    "AtlasCharEntry",
    "AtlasOutlier",
    "CandidateFont",
    "FontFamilyEntry",
    "FontMatchScore",
    "FontReconstructionResult",
    "FontRetrievalResult",
    "GlyphAtlas",
    "InferredFontPalette",
    "MultiScriptFontCatalog",
    "build_glyph_atlas",
    "discover_cjk_fonts",
    "discover_multiscript_catalog",
    "harvest_char_instances",
    "infer_book_font_palette_mllm",
    "reconstruct_font_from_atlas",
    "retrieve_font_from_atlas",
]
