"""Typst font palette resolution and table geometry."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..glyphs.retrieve import CandidateFont, discover_cjk_fonts
from ..spec.hierarchy import BookHierarchy, _font_typeface_class
from ..spec.template import BookTemplate

TypefaceClass = Literal["songti", "heiti", "kaiti", "fangsong"]


class BookTypstPalette(BaseModel):
    """Book-wide physical Typst font families and font search directories."""

    songti_family: str = "FZShuSong-Z01"
    heiti_family: str = "FZHei-B01"
    kaiti_family: str = "FZKai-Z03"
    fangsong_family: str = "FZFangSong-Z02"
    latin_family: str = "STIX Two Text"
    latin_sans_family: str = "TeX Gyre Heros"
    latin_mono_family: str = "Source Code Pro"
    math_family: str = "STIX Two Math"
    header_family: str = "FZShuSong-Z01"
    footnote_family: str = "FZShuSong-Z01"
    body_weight: str = "regular"
    heading_weight: str = "bold"
    math_bold_vector_style: str = "bold_upright"
    font_dirs: list[str] = Field(default_factory=list)


class TableGridData(BaseModel):
    """Exact-geometry table payload for native Typst `#table` emission."""

    table_style: Literal["full_grid", "open_sides", "booktabs"] = "full_grid"
    rows: list[list[dict[str, Any]]] = Field(default_factory=list)
    col_widths_frac: list[float] | None = None
    row_heights_frac: list[float] | None = None
    col_alignments: list[str] | None = None
    caption: str = ""
    note: str = ""


class RichFrame(BaseModel):
    """Measured table bounds and the editable cell grid used by the Typst table emitter."""

    frame_id: str
    kind: Literal["table"]
    x_bp: float
    y_bp: float
    width_bp: float
    height_bp: float
    font_class: TypefaceClass = "songti"
    size_pt: float = 10.5
    table_data: TableGridData


def _pick_delicate_family(
    fonts: list[CandidateFont],
    cls: TypefaceClass,
    preferred_font: CandidateFont | None = None,
) -> tuple[str, list[str]]:
    """Select the cleanest Regular book face for a typeface class, avoiding heavy semi-bold Kai."""
    dirs: list[str] = []
    if (
        preferred_font is not None
        and _font_typeface_class(preferred_font) == cls
        and not (cls == "kaiti" and "zhenkai" in preferred_font.postscript_name.lower())
    ):
        dirs.append(str(Path(preferred_font.path).resolve().parent))
        return preferred_font.family, dirs

    cls_fonts = [f for f in fonts if _font_typeface_class(f) == cls]
    pref_order = {
        "songti": ("FZShuSong-Z01", "Songti SC", "FandolSong", "STSong", "Source Han Serif CN"),
        "heiti": ("FZHei-B01", "Heiti SC", "FandolHei", "Lantinghei SC", "Source Han Sans CN"),
        "kaiti": ("FZKai-Z03", "Kaiti SC", "FandolKai", "LXGW WenKai GB Lite", "Kai"),
        "fangsong": ("FZFangSong-Z02", "STFangsong", "FandolFang"),
    }[cls]
    for fam in pref_order:
        for f in cls_fonts:
            if (
                f.family == fam
                and f.subfamily.lower() in {"regular","normal","book","roman"}
            ):
                dirs.append(str(Path(f.path).resolve().parent))
                return f.family, dirs
    if cls_fonts:
        dirs.append(str(Path(cls_fonts[0].path).resolve().parent))
        return cls_fonts[0].family, dirs
    return (
        {"songti": "Songti SC", "heiti": "Heiti SC", "kaiti": "Kaiti SC", "fangsong": "STFangsong"}[
            cls
        ],
        dirs,
    )


def build_typst_palette(
    template: BookTemplate,
    hierarchy: BookHierarchy | None = None,
    candidates: list[CandidateFont] | None = None,
) -> BookTypstPalette:
    """Resolve exact physical Typst font families and search directories for all 4 CJK classes + math."""
    fonts = candidates if candidates is not None else discover_cjk_fonts()
    dirs: set[str] = set()
    for p_str in (
        template.body_font_path,
        template.heiti_font_path,
        template.latin_font_path,
        template.math_font_path,
        template.header.font_path,
        template.footnote.font_path,
        template.quote.font_path,
        template.small_body.font_path,
    ):
        if p_str and Path(p_str).exists():
            dirs.add(str(Path(p_str).resolve().parent))
    for f in fonts:
        dirs.add(str(Path(f.path).resolve().parent))

    body_f = hierarchy.levels["body"].font if (hierarchy and "body" in hierarchy.levels) else None
    quote_f = (
        hierarchy.levels["quote"].font if (hierarchy and "quote" in hierarchy.levels) else None
    )
    hdr_f = (
        hierarchy.levels["header"].font if (hierarchy and "header" in hierarchy.levels) else None
    )
    fn_f = (
        hierarchy.levels["footnote"].font
        if (hierarchy and "footnote" in hierarchy.levels)
        else None
    )
    heiti_f = None
    if hierarchy:
        for lv in hierarchy.levels.values():
            if lv.typeface_class == "heiti":
                heiti_f = lv.font
                break

    songti_fam, d1 = _pick_delicate_family(fonts, "songti", body_f)
    heiti_fam, d2 = _pick_delicate_family(fonts, "heiti", heiti_f)
    kaiti_fam, d3 = _pick_delicate_family(fonts, "kaiti", quote_f)
    fangsong_fam, d4 = _pick_delicate_family(fonts, "fangsong", None)
    for dl in (d1, d2, d3, d4):
        dirs.update(dl)

    hdr_fam = songti_fam
    if hdr_f is not None:
        h_cls = _font_typeface_class(hdr_f)
        hdr_fam = {
            "songti": songti_fam,
            "heiti": heiti_fam,
            "kaiti": kaiti_fam,
            "fangsong": fangsong_fam,
        }[h_cls]
    fn_fam = songti_fam
    if fn_f is not None and _font_typeface_class(fn_f) in {"fangsong", "songti"}:
        fn_fam = fangsong_fam if _font_typeface_class(fn_f) == "fangsong" else songti_fam
    elif fn_f is not None and _font_typeface_class(fn_f) == "kaiti":
        fn_fam = kaiti_fam

    for extra in (
        "/System/Library/Fonts/Supplemental",
        "/Library/TeX/Root/texmf-dist/fonts/opentype/public/stix2-otf",
        str(Path.home() / "Library/Fonts"),
    ):
        if Path(extra).is_dir():
            dirs.add(extra)

    return BookTypstPalette(
        songti_family=songti_fam,
        heiti_family=heiti_fam,
        kaiti_family=kaiti_fam,
        fangsong_family=fangsong_fam,
        latin_family="STIX Two Text",
        math_family="STIX Two Math",
        header_family=hdr_fam,
        footnote_family=fn_fam,
        font_dirs=sorted(dirs),
    )
