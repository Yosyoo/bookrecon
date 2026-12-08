"""Typst font palette resolution, lightweight table/frame models, and line typeface physics."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from ..glyphs.atlas import _is_cjk_ideograph
from ..glyphs.retrieve import CandidateFont, discover_cjk_fonts
from ..spec.hierarchy import BookHierarchy, _font_typeface_class, _measure_stroke_physics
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


class InlineStyleSpan(BaseModel):
    """Character-range inline typeface override (e.g. inline Heiti lead-ins)."""

    start: int
    end: int
    font_class: TypefaceClass = "heiti"


class TableGridData(BaseModel):
    """Exact-geometry table payload for native Typst `#table` emission."""

    table_style: Literal["full_grid", "open_sides", "booktabs"] = "full_grid"
    rows: list[list[dict[str, Any]]] = Field(default_factory=list)
    col_widths_frac: list[float] | None = None
    row_heights_frac: list[float] | None = None
    col_alignments: list[str] | None = None
    caption: str = ""
    note: str = ""


class GridColumnCell(BaseModel):
    """One cell inside a 2D multi-column row."""

    x_bp: float
    width_bp: float
    text: str


class RichFrame(BaseModel):
    """Lightweight frame descriptor (used for prebuilt table emission & facsimile helpers)."""

    frame_id: str
    kind: Literal[
        "header",
        "folio",
        "rule",
        "prose",
        "display_math",
        "grid_row",
        "table",
        "figure",
        "footnote",
    ]
    x_bp: float
    y_bp: float
    width_bp: float
    height_bp: float
    font_class: TypefaceClass = "songti"
    size_pt: float = 10.5
    leading_pt: float = 15.0
    tracking_em: float = 0.0
    align: Literal["left", "center", "right", "justify"] = "justify"
    first_line_indent_bp: float = 0.0
    text: str = ""
    math_tag: str | None = None
    inline_styles: list[InlineStyleSpan] = Field(default_factory=list)
    grid_cells: list[GridColumnCell] = Field(default_factory=list)
    table_data: TableGridData | None = None
    asset_path: str | None = None
    caption: str = ""
    stroke_width_bp: float = 0.45
    line_count: int = 1
    style_id: str = "body"
    style_token: str = ""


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
        "songti": ("FZShuSong-Z01", "Songti SC", "FandolSong", "STSong"),
        "heiti": ("FZHei-B01", "Heiti SC", "FandolHei", "Lantinghei SC"),
        "kaiti": ("FZKai-Z03", "Kaiti SC", "FandolKai", "LXGW WenKai GB Lite", "Kai"),
        "fangsong": ("FZFangSong-Z02", "STFangsong", "FandolFang"),
    }[cls]
    for fam in pref_order:
        for f in cls_fonts:
            if (
                f.family == fam
                and "bold" not in f.subfamily.lower()
                and "black" not in f.subfamily.lower()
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


def _crop_cjk_tiles_in_line(
    ink: np.ndarray,
    bbox_bp: tuple[float, float, float, float],
    scale_pt_per_px: float,
    body_pitch_px: float,
    *,
    square_cjk_only: bool = False,
) -> list[np.ndarray]:
    """Slice a line strip into vertically tight char-sized ink tiles."""
    h, w = ink.shape
    x0 = max(0, math.floor(bbox_bp[0] / scale_pt_per_px))
    y0 = max(0, math.floor(bbox_bp[1] / scale_pt_per_px))
    x1 = min(w, math.ceil(bbox_bp[2] / scale_pt_per_px))
    y1 = min(h, math.ceil(bbox_bp[3] / scale_pt_per_px))
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        return []
    strip = ink[y0:y1, x0:x1]
    step = max(12, round(body_pitch_px))
    max_tile_h = max(12, round(1.15 * body_pitch_px))
    tiles: list[np.ndarray] = []
    for sx in range(0, max(1, strip.shape[1] - step // 2), step):
        sub = strip[:, sx : min(strip.shape[1], sx + step)]
        if sub.shape[1] < 8:
            continue
        if sub.shape[0] > max_tile_h:
            row_ink = (sub >= 0.35).mean(axis=1)
            active = np.where(row_ink >= 0.05)[0]
            if len(active) >= 4:
                ry0 = max(0, int(active[0]) - 1)
                ry1 = min(sub.shape[0], int(active[-1]) + 2)
                if ry1 - ry0 < round(0.75 * body_pitch_px):
                    cy = (ry0 + ry1) // 2
                    half = max(6, round(0.48 * body_pitch_px))
                    ry0 = max(0, cy - half)
                    ry1 = min(sub.shape[0], ry0 + 2 * half)
                sub = sub[ry0:ry1, :]
        if sub.shape[0] < 8:
            continue
        if square_cjk_only:
            on = sub >= 0.38
            ys_on = np.where(on.any(axis=1))[0]
            xs_on = np.where(on.any(axis=0))[0]
            if len(ys_on) < 4 or len(xs_on) < 4:
                continue
            ink_h = int(ys_on[-1] - ys_on[0] + 1)
            ink_w = int(xs_on[-1] - xs_on[0] + 1)
            if ink_w < 0.56 * body_pitch_px or ink_h < 0.58 * body_pitch_px:
                continue
            if float(on.mean()) < 0.12:
                continue
            tiles.append(sub)
        elif float((sub >= 0.40).mean()) >= 0.08:
            tiles.append(sub)
    return tiles


def _dense_cjk_subset(tiles: list[np.ndarray]) -> list[np.ndarray]:
    """Select the densest 60% of tiles so sparse math symbols don't dilute CJK fill."""
    if len(tiles) <= 3:
        return tiles
    scored = sorted(tiles, key=lambda t: float((t >= 0.45).mean()), reverse=True)
    k = max(2, math.ceil(0.60 * len(scored)))
    return scored[:k]


def _measure_line_typeface_physics(
    ink: np.ndarray,
    bbox_bp: tuple[float, float, float, float],
    scale_pt_per_px: float,
    body_pitch_px: float,
    body_fill: float,
    body_oblique: float,
    text: str,
    explicit_gaps: list[tuple[int, float]] | None = None,
) -> tuple[TypefaceClass, list[InlineStyleSpan], float, float, float]:
    """Measure per-line typeface class (`heiti`/`kaiti`/`songti`) and inline leading Heiti span."""
    n_cjk = sum(1 for c in text if _is_cjk_ideograph(c))
    if n_cjk < 1:
        return "songti", [], 1.0, 1.30, body_oblique

    sq_tiles = _crop_cjk_tiles_in_line(
        ink, bbox_bp, scale_pt_per_px, body_pitch_px, square_cjk_only=True
    )
    tiles = _crop_cjk_tiles_in_line(
        ink, bbox_bp, scale_pt_per_px, body_pitch_px, square_cjk_only=False
    )
    if not tiles:
        return "songti", [], 1.0, 1.30, body_oblique

    cjk_tiles = _dense_cjk_subset(sq_tiles if len(sq_tiles) >= 2 else tiles)
    fill, vh, ob = _measure_stroke_physics(cjk_tiles)
    rel_fill = fill / max(body_fill, 0.05)

    if rel_fill >= 1.21 and vh <= 1.24 and ob < 0.60:
        return "heiti", [], rel_fill, vh, ob

    inline_spans: list[InlineStyleSpan] = []
    stripped = text.strip()
    m_lead_ws = re.match(
        r"^([\u4e00-\u9fff]{1,6}(?:\s*\d+(?:\.\d+)?)?)(?:[\s　]+|(?=\$)|(?=[A-Za-z]))",
        stripped,
    )
    has_phys_lead_gap = bool(
        explicit_gaps
        and any(
            1 <= int(gi) <= 6 and float(gb) >= 0.48 * body_pitch_px * scale_pt_per_px
            for gi, gb in explicit_gaps
        )
    )
    if (has_phys_lead_gap or m_lead_ws) and len(tiles) >= 2:
        lead_len = (
            len(m_lead_ws.group(1).replace(" ", ""))
            if m_lead_ws
            else int(explicit_gaps[0][0])  # type: ignore[index]
        )
        k_pref = max(1, min(lead_len, len(tiles) - 1, 6))
        pref_tiles = tiles[:k_pref]
        rest_tiles = tiles[k_pref:]
        p_fill, p_vh, p_ob = _measure_stroke_physics(pref_tiles)
        r_fill, _r_vh, _r_ob = _measure_stroke_physics(_dense_cjk_subset(rest_tiles))
        min_rel_rest = 1.12 if has_phys_lead_gap else 1.22
        min_rel_body = 1.14 if has_phys_lead_gap else 1.20
        max_vh = 1.30 if (has_phys_lead_gap and k_pref == 1) else 1.22
        if (
            p_fill >= min_rel_rest * max(r_fill, 0.06)
            and p_fill >= min_rel_body * max(body_fill, 0.06)
            and p_vh <= max_vh
            and p_ob < 0.60
        ):
            if m_lead_ws:
                inline_spans.append(
                    InlineStyleSpan(start=0, end=len(m_lead_ws.group(1)), font_class="heiti")
                )
            elif has_phys_lead_gap and lead_len <= len(stripped):
                inline_spans.append(InlineStyleSpan(start=0, end=lead_len, font_class="heiti"))

    if not inline_spans and len(tiles) >= 3:
        tile_fills = [float((t >= 0.45).mean()) for t in tiles]
        rest_slice = tile_fills[2:] if len(tile_fills) >= 4 else tile_fills[1:]
        rest_med = float(np.median(rest_slice))
        if rest_med >= 0.06:
            k_bold = 0
            for tf in tile_fills[: min(8, len(tile_fills) - 1)]:
                if tf >= max(1.22 * rest_med, 1.18 * body_fill):
                    k_bold += 1
                else:
                    break
            if k_bold >= 1:
                _lf, l_vh, l_ob = _measure_stroke_physics(tiles[:k_bold])
                if l_vh <= 1.22 and l_ob < 0.60 and m_lead_ws:
                    inline_spans.append(
                        InlineStyleSpan(start=0, end=len(m_lead_ws.group(1)), font_class="heiti")
                    )
    return "songti", inline_spans, rel_fill, vh, ob


def _estimate_page_body_physics(
    ink: np.ndarray,
    lines: list[dict[str, Any]],
    scale_pt_per_px: float,
    body_pitch_px: float,
) -> tuple[float, float, float]:
    """Measure baseline body ink fill (dense-CJK subset), V/H ratio, and oblique ratio on this page."""
    body_tiles: list[np.ndarray] = []
    for ln in lines:
        if ln.get("style_id") != "body":
            continue
        txt = str(ln.get("text", ""))
        if txt.startswith("$$") or sum(1 for c in txt if _is_cjk_ideograph(c)) < 8:
            continue
        sb = ln.get("source_bbox_bp")
        if not sb or len(sb) != 4:
            continue
        l_tiles = _crop_cjk_tiles_in_line(
            ink,
            tuple(float(v) for v in sb),  # type: ignore[arg-type]
            scale_pt_per_px,
            body_pitch_px,
            square_cjk_only=True,
        )
        body_tiles.extend(_dense_cjk_subset(l_tiles))
        if len(body_tiles) >= 90:
            break
    if len(body_tiles) >= 8:
        return _measure_stroke_physics(body_tiles)
    return 0.22, 1.30, 0.51
