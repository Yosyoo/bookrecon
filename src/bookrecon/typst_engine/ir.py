"""Frame-Anchored Rich Visual-Style Document IR (`RichBookIR`).

Preserves ALL 2D physical geometry AND pixel-measured visual typography from the scan:
  - Per-line & per-run typeface class (`songti` / `heiti` / `kaiti` / `fangsong`) measured
    directly from scanned ink fill, V/H stroke-width contrast, and Sobel oblique edge ratio
    (zero keyword hardcoding: naturally recovers Heiti theorems, Kaiti analysis remarks,
    inline bold lead-ins `例1`/`解`/`证`, and delicate footnotes!).
  - Exact 2D frame anchoring for prose, wrap-figure split zones, multi-column grids with
    exact column x-positions, exact-geometry tables (measured col widths & row heights +
    vertical CJK headers), pure-vector PDF figures, rules, headers, folios, and footnotes.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..content.inline_visual import format_text_with_explicit_gaps
from ..glyphs.atlas import _is_cjk_ideograph
from ..glyphs.retrieve import CandidateFont, discover_cjk_fonts
from ..program import BookProgram
from ..spec.hierarchy import BookHierarchy, _font_typeface_class, _measure_stroke_physics
from ..tex.semantic import _RE_EQ_TAG, _group_main_lines_into_row_bands, _join_wrapped_text
from ..tex.template import BookTemplate
from .prose_norm import normalize_prose_typography
from .rules import BookGlobalRules, invert_book_global_rules

TypefaceClass = Literal["songti", "heiti", "kaiti", "fangsong"]
_CIRCLED_SET = frozenset("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳")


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
    """Character-range inline typeface override (e.g. inline Heiti `例1`/`解`/`柯西中值定理`)."""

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
    """One cell inside a 2D multi-column row with its exact scanned horizontal offset."""

    x_bp: float
    width_bp: float
    text: str


class RichFrame(BaseModel):
    """One geometrically anchored, richly styled element on a reconstructed page."""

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
    # Typography
    font_class: TypefaceClass = "songti"
    size_pt: float = 10.5
    leading_pt: float = 15.0
    tracking_em: float = 0.0
    align: Literal["left", "center", "right", "justify"] = "justify"
    first_line_indent_bp: float = 0.0
    # Payload
    text: str = ""
    math_tag: str | None = None
    inline_styles: list[InlineStyleSpan] = Field(default_factory=list)
    grid_cells: list[GridColumnCell] = Field(default_factory=list)
    table_data: TableGridData | None = None
    asset_path: str | None = None
    caption: str = ""
    # Rule payload
    stroke_width_bp: float = 0.45
    # Diagnostic metadata
    line_count: int = 1
    style_id: str = "body"
    style_token: str = ""


class RichPageIR(BaseModel):
    """Complete Frame-Anchored Rich Visual-Style IR for one book page."""

    page_number: int
    width_bp: float
    height_bp: float
    margin_left_bp: float
    margin_right_bp: float
    frames: list[RichFrame] = Field(default_factory=list)


class RichBookIR(BaseModel):
    """Complete multi-page Frame-Anchored Rich-Style Book IR."""

    schema_version: str = "5.0"
    palette: BookTypstPalette
    rules: BookGlobalRules | None = None
    pages: list[RichPageIR] = Field(default_factory=list)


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
    # Priority order: Founder book faces -> macOS publishing Regular -> Fandol Regular -> LXGW Lite
    pref_order = {
        "songti": ("FZShuSong-Z01", "Songti SC", "FandolSong", "STSong"),
        "heiti": ("FZHei-B01", "Heiti SC", "FandolHei", "Lantinghei SC"),
        "kaiti": ("FZKai-Z03", "Kaiti SC", "FandolKai", "LXGW WenKai GB Lite", "Kai"),
        "fangsong": ("FZFangSong-Z02", "STFangsong", "FandolFang"),
    }[cls]
    for fam in pref_order:
        for f in cls_fonts:
            if f.family == fam and "bold" not in f.subfamily.lower() and "black" not in f.subfamily.lower():
                dirs.append(str(Path(f.path).resolve().parent))
                return f.family, dirs
    if cls_fonts:
        dirs.append(str(Path(cls_fonts[0].path).resolve().parent))
        return cls_fonts[0].family, dirs
    return {"songti": "Songti SC", "heiti": "Heiti SC", "kaiti": "Kaiti SC", "fangsong": "STFangsong"}[cls], dirs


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
    quote_f = hierarchy.levels["quote"].font if (hierarchy and "quote" in hierarchy.levels) else None
    hdr_f = hierarchy.levels["header"].font if (hierarchy and "header" in hierarchy.levels) else None
    fn_f = hierarchy.levels["footnote"].font if (hierarchy and "footnote" in hierarchy.levels) else None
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
        hdr_fam = {"songti": songti_fam, "heiti": heiti_fam, "kaiti": kaiti_fam, "fangsong": fangsong_fam}[h_cls]
    fn_fam = songti_fam
    if fn_f is not None and _font_typeface_class(fn_f) in {"fangsong", "songti"}:
        fn_fam = fangsong_fam if _font_typeface_class(fn_f) == "fangsong" else songti_fam
    elif fn_f is not None and _font_typeface_class(fn_f) == "kaiti":
        # Use delicate Regular Kaiti (FZKai-Z03 / Kaiti SC), NEVER heavy LXGWZhenKaiGB!
        fn_fam = kaiti_fam

    # Standard macOS/TeX Live STIX paths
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


def _to_ink_density(gray: np.ndarray) -> np.ndarray:
    paper = float(np.percentile(gray, 93))
    ink = min(float(np.percentile(gray, 2)), paper - 30.0)
    return np.clip((paper - gray.astype(np.float32)) / max(paper - ink, 25.0), 0.0, 1.0)


def _crop_cjk_tiles_in_line(
    ink: np.ndarray,
    bbox_bp: tuple[float, float, float, float],
    scale_pt_per_px: float,
    body_pitch_px: float,
    *,
    square_cjk_only: bool = False,
) -> list[np.ndarray]:
    """Slice a line strip into vertically tight char-sized ink tiles.

    When `square_cjk_only=True`, rejects narrow/short Latin or slanted math glyphs
    (`ink_w < 0.56*pitch` or `ink_h < 0.58*pitch`) so italic math symbols (`f(x)`, `x_0`)
    NEVER contaminate Chinese typeface (Kaiti vs Songti vs Heiti) physics!
    """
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
        # Vertically tighten to ink-active rows if strip is inflated by tall inline math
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
    """Select the densest 60% of tiles so sparse math symbols `(a,b)` don't dilute CJK fill."""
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
    """Measure true per-line typeface class (`heiti`/`kaiti`/`songti`) AND inline leading Heiti span.

    100% physics-driven (zero book-specific keywords):
      - Measures dense-CJK tile subset so inline math symbols `(a,b)` never dilute bold theorem fill.
      - Whole line Heiti: rel_fill >= 1.22, V/H <= 1.24, oblique < 0.60.
      - Whole line Kaiti: oblique >= max(0.61, body_oblique + 0.075) & rel_fill < 1.22.
      - Gap-guided inline prefix Heiti: whenever a physical horizontal gap separates a leading
        1-6 char prefix from the rest of the line, directly compare the prefix crop's tight
        ink fill against the rest of the line (catches 1-char `解`/`证` AND multi-char `例1`/`柯西中值定理`!).
    """
    n_cjk = sum(1 for c in text if _is_cjk_ideograph(c))
    if n_cjk < 1:
        return "songti", [], 1.0, 1.30, body_oblique

    # Use strictly square-CJK tiles for typeface classification so slanted italic math
    # (`f(x)`, `x_0`, `3:5`) NEVER tricks the oblique detector into false Kaiti flips!
    sq_tiles = _crop_cjk_tiles_in_line(ink, bbox_bp, scale_pt_per_px, body_pitch_px, square_cjk_only=True)
    tiles = _crop_cjk_tiles_in_line(ink, bbox_bp, scale_pt_per_px, body_pitch_px, square_cjk_only=False)
    if not tiles:
        return "songti", [], 1.0, 1.30, body_oblique

    cjk_tiles = _dense_cjk_subset(sq_tiles if len(sq_tiles) >= 2 else tiles)
    fill, vh, ob = _measure_stroke_physics(cjk_tiles)
    rel_fill = fill / max(body_fill, 0.05)

    # 1. Whole-line Heiti detection (e.g. bold theorem statements, centered headings like `习题 1-2`)
    if rel_fill >= 1.21 and vh <= 1.24 and ob < 0.60:
        return "heiti", [], rel_fill, vh, ob

    # 2. Whole-line Kaiti is NO LONGER decided noisily per line — only decided at the
    # merged semantic-paragraph level in `flush_prose_buf` using strict pure-CJK physics!

    # 3. Gap-guided inline leading bold/Heiti run detection (ZERO keyword hardcoding!)
    inline_spans: list[InlineStyleSpan] = []
    stripped = text.strip()
    m_lead_ws = re.match(
        r"^([\u4e00-\u9fff]{1,6}(?:\s*\d+(?:\.\d+)?)?)(?:[\s　]+|(?=\$)|(?=[A-Za-z]))",
        stripped,
    )
    has_phys_lead_gap = bool(
        explicit_gaps
        and any(1 <= int(gi) <= 6 and float(gb) >= 0.48 * body_pitch_px * scale_pt_per_px for gi, gb in explicit_gaps)
    )
    if (has_phys_lead_gap or m_lead_ws) and len(tiles) >= 2:
        # Compare tight ink fill of the leading prefix tile(s) vs the rest of the line
        lead_len = len(m_lead_ws.group(1).replace(" ", "")) if m_lead_ws else int(explicit_gaps[0][0])  # type: ignore[index]
        k_pref = max(1, min(lead_len, len(tiles) - 1, 6))
        pref_tiles = tiles[:k_pref]
        rest_tiles = tiles[k_pref:]
        p_fill, p_vh, p_ob = _measure_stroke_physics(pref_tiles)
        r_fill, _r_vh, _r_ob = _measure_stroke_physics(_dense_cjk_subset(rest_tiles))
        # Physical gap + noticeably heavier ink on the leading glyph(s) -> genuine inline Heiti!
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
                inline_spans.append(InlineStyleSpan(start=0, end=len(m_lead_ws.group(1)), font_class="heiti"))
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
                    inline_spans.append(InlineStyleSpan(start=0, end=len(m_lead_ws.group(1)), font_class="heiti"))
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


def _detect_vertical_rules_and_sidebar_boxes(
    scan_gray: np.ndarray,
    pw: float,
    ph: float,
    margin_l: float,
    margin_r: float,
    nontext_boxes: list[tuple[float, float, float, float]],
    horiz_rules: list[dict[str, Any]] | None = None,
) -> tuple[list[tuple[float, float, float, float, float]], list[tuple[float, float, float, float]]]:
    """Detect pure-vector vertical box rules `(x, y0, w, h, stroke)` and narrow sidebar callout boxes `(x0, y0, x1, y1)`."""
    import cv2

    sh, sw = scan_gray.shape[:2]
    if sh < 100 or sw < 100:
        return [], []
    sx = pw / max(sw, 1)
    sy = ph / max(sh, 1)
    text_w = max(120.0, margin_r - margin_l)

    bin_img = (scan_gray < 200).astype(np.uint8) * 255
    v_len = max(24, round(0.032 * sh))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    v_open = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, v_kern)
    n_lbl, _lbls, stats, _ = cv2.connectedComponentsWithStats(v_open, connectivity=8)

    # Collect horizontal rule endpoints so genuine box verticals anchor cleanly (never false-triggering on matrix parens!)
    h_endpoints: list[tuple[float, float]] = []
    for hr in horiz_rules or []:
        hx0 = float(hr.get("x0_bp", 0.0))
        hx1 = float(hr.get("x1_bp", 0.0))
        hy = float(hr.get("y_bp", 0.0))
        h_endpoints.append((hx0, hy))
        h_endpoints.append((hx1, hy))

    v_rules: list[tuple[float, float, float, float, float]] = []
    for k in range(1, n_lbl):
        px, py, pw_px, ph_px, _area = (int(stats[k, c]) for c in range(5))
        x_bp = px * sx
        y_bp = py * sy
        w_bp = pw_px * sx
        h_bp = ph_px * sy
        if w_bp > 5.5 or h_bp < 24.0:
            continue
        if x_bp < margin_l - 16.0 or x_bp > margin_r + 16.0:
            continue
        if y_bp < 0.05 * ph or (y_bp + h_bp) > 0.95 * ph:
            continue
        # Must connect to at least one horizontal rule endpoint (within 10pt) -> 100% rejects tall matrix parentheses!
        if h_endpoints:
            touches_h = any(
                abs(x_bp - ex) <= 10.0 and (abs(y_bp - ey) <= 10.0 or abs((y_bp + h_bp) - ey) <= 10.0)
                for ex, ey in h_endpoints
            )
            if not touches_h:
                continue
        inside_nt = False
        for nx0, ny0, nx1, ny1 in nontext_boxes:
            if (nx0 - 4.0) <= x_bp <= (nx1 + 4.0) and min(ny1 + 4.0, y_bp + h_bp) - max(ny0 - 4.0, y_bp) >= 0.45 * h_bp:
                inside_nt = True
                break
        if inside_nt:
            continue
        stroke = round(float(np.clip(w_bp, 0.45, 2.2)), 2)
        v_rules.append((round(x_bp, 2), round(y_bp, 2), round(max(0.45, w_bp), 2), round(h_bp, 2), stroke))

    v_rules.sort(key=lambda r: (r[1], r[0]))
    sidebar_boxes: list[tuple[float, float, float, float]] = []
    used: set[int] = set()
    for i in range(len(v_rules)):
        if i in used:
            continue
        xi, yi, _wi, hi, _si = v_rules[i]
        best_j: int | None = None
        best_dx = 1e9
        for j in range(i + 1, len(v_rules)):
            if j in used:
                continue
            xj, yj, _wj, hj, _sj = v_rules[j]
            if abs(yi - yj) <= 9.0 and abs((yi + hi) - (yj + hj)) <= 9.0:
                dx = xj - xi
                if 0.18 * text_w <= dx <= 0.98 * text_w and dx < best_dx:
                    best_dx = dx
                    best_j = j
        if best_j is not None:
            used.add(i)
            used.add(best_j)
            xj, yj, _wj, hj, _sj = v_rules[best_j]
            bw = xj - xi
            bh = max(hi, hj)
            if 0.18 * text_w <= bw <= 0.56 * text_w and bh >= 40.0:
                sidebar_boxes.append((round(xi, 2), round(min(yi, yj), 2), round(xj, 2), round(max(yi + hi, yj + hj), 2)))

    return v_rules, sidebar_boxes


_SIDEBAR_OCR_CACHE: list[Any] = []


def _ocr_crop_lines_bp(
    scan_gray: np.ndarray,
    crop_bp: tuple[float, float, float, float],
    pw: float,
    ph: float,
    body_pt: float,
) -> list[dict[str, Any]]:
    """Run fast RapidOCR on one isolated rectangular sub-region (untangles sidebar-vs-main gutter lines)."""
    import cv2

    sh, sw = scan_gray.shape[:2]
    bx0, by0, bx1, by1 = crop_bp
    px0 = max(0, int(bx0 / max(pw, 1.0) * sw))
    py0 = max(0, int(by0 / max(ph, 1.0) * sh))
    px1 = min(sw, int(bx1 / max(pw, 1.0) * sw))
    py1 = min(sh, int(by1 / max(ph, 1.0) * sh))
    if px1 <= px0 + 24 or py1 <= py0 + 18:
        return []
    crop_bgr = cv2.cvtColor(scan_gray[py0:py1, px0:px1], cv2.COLOR_GRAY2BGR)
    try:
        if not _SIDEBAR_OCR_CACHE:
            from rapidocr import RapidOCR

            _SIDEBAR_OCR_CACHE.append(RapidOCR())
        res = _SIDEBAR_OCR_CACHE[0](crop_bgr)
    except Exception:  # noqa: BLE001
        return []
    boxes = getattr(res, "boxes", None)
    txts = getattr(res, "txts", None)
    if boxes is None or txts is None:
        return []

    sx = pw / max(sw, 1)
    sy = ph / max(sh, 1)
    raw_items: list[dict[str, Any]] = []
    for box, txt in zip(boxes, txts, strict=False):
        s = str(txt).strip()
        if not s:
            continue
        xs = [float(pt[0]) + px0 for pt in box]
        ys = [float(pt[1]) + py0 for pt in box]
        lx0, ly0, lx1, ly1 = min(xs) * sx, min(ys) * sy, max(xs) * sx, max(ys) * sy
        raw_items.append(
            {
                "text": s,
                "x_bp": round(lx0, 2),
                "width_bp": round(max(4.0, lx1 - lx0), 2),
                "baseline_y_bp": round(ly1 - 0.15 * max(6.0, ly1 - ly0), 2),
                "source_bbox_bp": [round(lx0, 2), round(ly0, 2), round(lx1, 2), round(ly1, 2)],
                "style_id": "body",
                "is_formula": False,
            }
        )
    raw_items.sort(key=lambda d: (round(d["source_bbox_bp"][1], 1), d["source_bbox_bp"][0]))
    merged: list[dict[str, Any]] = []
    for it in raw_items:
        sb = it["source_bbox_bp"]
        cy = 0.5 * (sb[1] + sb[3])
        if merged:
            pb = merged[-1]["source_bbox_bp"]
            pcy = 0.5 * (pb[1] + pb[3])
            if abs(cy - pcy) <= 0.45 * body_pt:
                gap = sb[0] - pb[2]
                sep = "  " if gap >= 0.85 * body_pt else (" " if gap >= 0.25 * body_pt else "")
                merged[-1]["text"] = merged[-1]["text"] + sep + it["text"]
                merged[-1]["source_bbox_bp"] = [
                    min(pb[0], sb[0]),
                    min(pb[1], sb[1]),
                    max(pb[2], sb[2]),
                    max(pb[3], sb[3]),
                ]
                merged[-1]["x_bp"] = merged[-1]["source_bbox_bp"][0]
                merged[-1]["width_bp"] = round(merged[-1]["source_bbox_bp"][2] - merged[-1]["source_bbox_bp"][0], 2)
                continue
        merged.append(it)
    return merged


def _build_rich_page_ir(
    p: dict[str, Any],
    program: BookProgram,
    template: BookTemplate,
    palette: BookTypstPalette,
    gray: np.ndarray | None,
    rules: BookGlobalRules,
) -> RichPageIR:
    spec = program.spec
    s = spec.scale_pt_per_px
    body_pt = template.body_size_pt
    body_lead = template.body_leading_pt
    body_pitch_px = body_pt * (1.0 + spec.styles["body"].tracking_em) / s
    sb_pt = template.small_body.size_pt if template.small_body.enabled else round(body_pt * 0.85, 2)
    sb_lead = template.small_body.leading_pt if template.small_body.enabled else round(body_lead * 0.84, 2)
    fn_pt = template.footnote.size_pt
    fn_lead = template.footnote.leading_pt
    hdr_pt = template.header.size_pt
    fol_pt = template.folio.size_pt

    pnum = int(p["page_number"])
    pw = float(p.get("width_bp", template.trim_width_bp))
    ph = float(p.get("height_bp", template.trim_height_bp))
    margins = spec.margins_odd_pt if (pnum % 2 == 1) else spec.margins_even_pt
    if margins is None:
        margins = spec.margins_odd_pt or spec.margins_even_pt
    margin_l = margins[0] if margins is not None else template.margin_inner_bp
    margin_r = margins[1] if margins is not None else (pw - template.margin_outer_bp)
    text_w = max(120.0, margin_r - margin_l)

    ink = _to_ink_density(gray) if gray is not None else None
    raw_lines = list(p.get("lines", []))
    if ink is not None:
        b_fill, _b_vh, b_ob = _estimate_page_body_physics(ink, raw_lines, s, body_pitch_px)
    else:
        b_fill, b_ob = 0.22, 0.51

    frames: list[RichFrame] = []
    f_seq = 0

    def next_fid(prefix: str) -> str:
        nonlocal f_seq
        f_seq += 1
        return f"p{pnum:04d}-{prefix}-{f_seq:03d}"

    # 1. Exact horizontal rules (header rules & footnote rules at exact scanned coordinates!)
    raw_rules = p.get("rules", [])
    fn_rule_ys: list[float] = []
    for r in raw_rules:
        rx0, ry, rx1 = float(r["x0_bp"]), float(r["y_bp"]), float(r["x1_bp"])
        sw = max(0.35, min(1.2, float(r.get("stroke_width_bp", 0.45))))
        if ry >= 0.45 * ph:
            fn_rule_ys.append(ry)
        frames.append(
            RichFrame(
                frame_id=next_fid("rule"),
                kind="rule",
                x_bp=round(rx0, 2),
                y_bp=round(ry, 2),
                width_bp=round(max(2.0, rx1 - rx0), 2),
                height_bp=round(sw, 2),
                stroke_width_bp=round(sw, 2),
            )
        )
    fn_boundary_y = min(fn_rule_ys) if fn_rule_ys else (0.72 * ph)

    # 2. Separate headers, folios, footnotes, and main content lines
    main_lines: list[dict[str, Any]] = []
    fn_lines: list[dict[str, Any]] = []
    for ln in sorted(raw_lines, key=lambda x: (float(x["baseline_y_bp"]), float(x["x_bp"]))):
        st = str(ln.get("style_id", "body"))
        txt = str(ln.get("text", "")).strip()
        if not txt:
            continue
        sb = ln.get("source_bbox_bp")
        lx0 = float(sb[0]) if sb else float(ln["x_bp"])
        ly0 = float(sb[1]) if sb else (float(ln["baseline_y_bp"]) - 0.85 * body_pt)
        lx1 = float(sb[2]) if sb else (lx0 + float(ln["width_bp"]))
        ly1 = float(sb[3]) if sb else (float(ln["baseline_y_bp"]) + 0.15 * body_pt)

        if st == "header":
            hdr_txt = format_text_with_explicit_gaps(
                txt, ln.get("explicit_gaps", []), min_gap_bp=0.50 * hdr_pt
            )
            # Pixel white-valley gap recovery for headers when OCR fused `第一章` + `函数与极限` into one box
            if "  " not in hdr_txt and ink is not None:
                m_hdr_lead = re.match(r"^(第[一二三四五六七八九十百千\d]+[章节目篇回卷部])([^\s　].+)$", hdr_txt)
                if m_hdr_lead:
                    hx0 = max(0, math.floor(lx0 / s))
                    hy0 = max(0, math.floor(ly0 / s))
                    hx1 = min(ink.shape[1], math.ceil(lx1 / s))
                    hy1 = min(ink.shape[0], math.ceil(ly1 / s))
                    if hx1 > hx0 + 20 and hy1 > hy0 + 4:
                        col_ink = (ink[hy0:hy1, hx0:hx1] >= 0.35).any(axis=0)
                        # Check for a real white valley (>= 0.55 * hdr_pt) in the left half of the header
                        min_val_px = max(4, round(0.55 * hdr_pt / s))
                        run = 0
                        has_valley = False
                        for v_on in col_ink[: max(1, int(0.55 * len(col_ink)))]:
                            if not v_on:
                                run += 1
                                if run >= min_val_px:
                                    has_valley = True
                                    break
                            else:
                                run = 0
                        if has_valley:
                            hdr_txt = f"{m_hdr_lead.group(1)}  {m_hdr_lead.group(2)}"
            frames.append(
                RichFrame(
                    frame_id=next_fid("hdr"),
                    kind="header",
                    x_bp=round(lx0, 2),
                    y_bp=round(ly0, 2),
                    width_bp=round(max(lx1 - lx0 + 24.0, 50.0), 2),
                    height_bp=round(max(ly1 - ly0, hdr_pt * 1.2), 2),
                    font_class="kaiti" if palette.header_family == palette.kaiti_family else "songti",
                    size_pt=hdr_pt,
                    leading_pt=round(hdr_pt * 1.2, 2),
                    align="left",
                    text=hdr_txt,
                    style_id="header",
                )
            )
        elif st == "folio":
            fol_spec = rules.folio
            canon_folio = fol_spec.format_folio(pnum, txt)
            # Use PRINTED page number parity (NOT PDF page index!) for recto/verso outer-mirror!
            # Real books with front matter have printed odd pages on RIGHT and printed even pages on LEFT.
            m_fn = re.search(r"\d+", canon_folio)
            printed_n = int(m_fn.group(0)) if m_fn else pnum
            fol_y = (
                fol_spec.y_bp
                if (fol_spec.y_bp is not None and abs(ly0 - fol_spec.y_bp) <= 8.0)
                else ly0
            )
            if fol_spec.align_mode == "center":
                fol_x, fol_w = margin_l, text_w
                fol_align: Literal["left", "center", "right", "justify"] = "center"
            elif printed_n % 2 == 1:
                fol_w = 64.0
                fol_x = max(margin_l, margin_r - fol_w)
                fol_align = "right"
            else:
                fol_w = 64.0
                fol_x = margin_l
                fol_align = "left"
            frames.append(
                RichFrame(
                    frame_id=next_fid("fol"),
                    kind="folio",
                    x_bp=round(fol_x, 2),
                    y_bp=round(fol_y, 2),
                    width_bp=round(fol_w, 2),
                    height_bp=round(max(ly1 - ly0, fol_pt * 1.2), 2),
                    font_class="songti",
                    size_pt=fol_spec.size_pt,
                    leading_pt=round(fol_spec.size_pt * 1.2, 2),
                    align=fol_align,
                    text=canon_folio,
                    style_id="folio",
                )
            )
        elif st not in {"body", "small_body", "heading", "quote"}:
            ln_y = float(ln["baseline_y_bp"])
            if (ln_y > fn_boundary_y) or (txt[0] in _CIRCLED_SET and ln_y > 0.65 * ph):
                fn_lines.append(ln)
            else:
                q_ln = dict(ln)
                q_ln["style_id"] = (
                    "quote"
                    if (template.quote.enabled and lx0 >= margin_l + 1.25 * body_pt)
                    else ("small_body" if template.small_body.enabled else "body")
                )
                main_lines.append(q_ln)
        else:
            main_lines.append(ln)

    # 3. Emit exact-geometry Non-Text blocks (Tables & Pure-Vector Figures!)
    fig_boxes_bp: list[tuple[float, float, float, float]] = []
    for nt in p.get("nontext_blocks", []):
        bx0, by0, bx1, by1 = (float(v) for v in nt["bbox_bp"])
        bw, bh = max(8.0, bx1 - bx0), max(8.0, by1 - by0)
        if nt.get("kind") == "table" and nt.get("table_rows"):
            cap = normalize_prose_typography(str(nt.get("caption", "")).strip(), math_mode=False)
            note = normalize_prose_typography(str(nt.get("note", "")).strip(), math_mode=False)
            if cap:
                frames.append(
                    RichFrame(
                        frame_id=next_fid("tcap"),
                        kind="prose",
                        x_bp=round(margin_l, 2),
                        y_bp=round(max(12.0, by0 - 14.5), 2),
                        width_bp=round(text_w, 2),
                        height_bp=14.0,
                        font_class="heiti",
                        size_pt=round(max(8.5, body_pt * 0.88), 2),
                        leading_pt=round(max(11.0, body_pt * 1.1), 2),
                        align="center",
                        text=cap,
                        style_id="table_caption",
                    )
                )
            frames.append(
                RichFrame(
                    frame_id=next_fid("tbl"),
                    kind="table",
                    x_bp=round(bx0, 2),
                    y_bp=round(by0, 2),
                    width_bp=round(bw, 2),
                    height_bp=round(bh, 2),
                    font_class="songti",
                    size_pt=round(max(7.5, body_pt * 0.86), 2),
                    leading_pt=round(max(9.5, body_pt * 1.05), 2),
                    table_data=TableGridData(
                        table_style=nt.get("table_style") or "full_grid",
                        rows=nt["table_rows"],
                        col_widths_frac=nt.get("col_widths_frac"),
                        row_heights_frac=nt.get("row_heights_frac"),
                        col_alignments=nt.get("col_alignments"),
                        caption=cap,
                        note=note,
                    ),
                    style_id="table",
                )
            )
            if note:
                frames.append(
                    RichFrame(
                        frame_id=next_fid("tnote"),
                        kind="prose",
                        x_bp=round(margin_l, 2),
                        y_bp=round(by1 + 3.0, 2),
                        width_bp=round(text_w, 2),
                        height_bp=round(max(14.0, fn_lead * max(1, math.ceil(len(note) / 42.0))), 2),
                        font_class="kaiti" if template.quote.enabled else "songti",
                        size_pt=fn_pt,
                        leading_pt=fn_lead,
                        align="justify",
                        first_line_indent_bp=round(2.0 * fn_pt, 2),
                        text=note,
                        style_id="table_note",
                    )
                )
        else:
            cap = str(nt.get("caption", "")).strip()
            # Include the figure caption's vertical footprint in the side-exclusion envelope
            # so wrap-figure prose beside the caption never widens prematurely and collides!
            fig_boxes_bp.append((bx0, by0, bx1, by1 + (18.0 if cap else 2.0)))
            frames.append(
                RichFrame(
                    frame_id=next_fid("fig"),
                    kind="figure",
                    x_bp=round(bx0, 2),
                    y_bp=round(by0, 2),
                    width_bp=round(bw, 2),
                    height_bp=round(bh, 2),
                    asset_path=str(nt.get("asset_path", "")),
                    caption=cap,
                    size_pt=round(max(8.0, body_pt * 0.85), 2),
                    style_id="figure",
                )
            )

    # 3b. Universal Vertical Box Rules & Narrow Sidebar Callout Box Gutter Separation!
    # Restores all 4 sides of rectangular theorem/definition/dialogue boxes AND prevents left/right
    # margin callout boxes (e.g. Axler sidebar remarks) from merging across the gutter with main prose!
    if gray is not None:
        all_nt_boxes = [
            (float(nt["bbox_bp"][0]), float(nt["bbox_bp"][1]), float(nt["bbox_bp"][2]), float(nt["bbox_bp"][3]))
            for nt in p.get("nontext_blocks", [])
            if len(nt.get("bbox_bp", [])) == 4
        ]
        v_rules, sidebar_boxes = _detect_vertical_rules_and_sidebar_boxes(
            gray, pw, ph, margin_l, margin_r, all_nt_boxes, horiz_rules=p.get("rules", [])
        )
        for vx, vy, vw, vh, vstroke in v_rules:
            frames.append(
                RichFrame(
                    frame_id=next_fid("vrule"),
                    kind="rule",
                    x_bp=vx,
                    y_bp=vy,
                    width_bp=vw,
                    height_bp=vh,
                    stroke_width_bp=vstroke,
                    style_id="rule",
                )
            )
        for sx0, sy0, sx1, sy1 in sidebar_boxes:
            fig_boxes_bp.append((sx0 - 2.0, sy0 - 2.0, sx1 + 2.0, sy1 + 2.0))
            crossing_any = False
            kept_main: list[dict[str, Any]] = []
            for ln in main_lines:
                sb = ln.get("source_bbox_bp")
                lx0 = float(sb[0]) if sb else float(ln["x_bp"])
                ly0 = float(sb[1]) if sb else (float(ln["baseline_y_bp"]) - 0.85 * body_pt)
                lx1 = float(sb[2]) if sb else (lx0 + float(ln["width_bp"]))
                ly1 = float(sb[3]) if sb else (float(ln["baseline_y_bp"]) + 0.15 * body_pt)
                v_ov = min(sy1 + 4.0, ly1) - max(sy0 - 4.0, ly0)
                if v_ov >= 4.0:
                    inside_box = lx0 >= sx0 - 4.0 and lx1 <= sx1 + 4.0
                    crosses = (lx0 < sx1 - 6.0 and lx1 > sx1 + 10.0) or (lx0 < sx0 - 10.0 and lx1 > sx0 + 6.0)
                    if inside_box or crosses:
                        if crosses:
                            crossing_any = True
                        continue
                kept_main.append(ln)
            main_lines = kept_main

            box_lines = _ocr_crop_lines_bp(gray, (sx0 + 3.0, sy0 + 3.0, sx1 - 3.0, sy1 - 3.0), pw, ph, body_pt)
            if box_lines:
                raw_bt = box_lines[0]["text"]
                for bl in box_lines[1:]:
                    raw_bt = _join_wrapped_text(raw_bt, bl["text"])
                box_txt = normalize_prose_typography(raw_bt, math_mode=rules.math_inline_normalize)
                box_pt = round(max(8.0, body_pt * 0.86), 2)
                frames.append(
                    RichFrame(
                        frame_id=next_fid("sbox"),
                        kind="prose",
                        x_bp=round(sx0 + 5.0, 2),
                        y_bp=round(sy0 + 5.0, 2),
                        width_bp=round(max(40.0, (sx1 - sx0) - 10.0), 2),
                        height_bp=round(max(18.0, (sy1 - sy0) - 10.0), 2),
                        font_class="kaiti",
                        size_pt=box_pt,
                        leading_pt=round(box_pt * 1.38, 2),
                        align="justify",
                        first_line_indent_bp=0.0,
                        text=box_txt,
                        line_count=len(box_lines),
                        style_id="sidebar_box",
                    )
                )
            if crossing_any:
                left_space = sx0 - margin_l
                right_space = margin_r - sx1
                if right_space >= left_space and right_space >= 60.0:
                    adj_box = (sx1 + 6.0, sy0 - 4.0, margin_r + 6.0, sy1 + 4.0)
                elif left_space >= 60.0:
                    adj_box = (margin_l - 6.0, sy0 - 4.0, sx0 - 6.0, sy1 + 4.0)
                else:
                    adj_box = None
                if adj_box is not None:
                    adj_lines = _ocr_crop_lines_bp(gray, adj_box, pw, ph, body_pt)
                    main_lines.extend(adj_lines)

    # 4. Measure pixel-level typeface class & inline bold lead-ins for EVERY main line!
    enriched: list[dict[str, Any]] = []
    for ln in main_lines:
        d = dict(ln)
        sb = ln.get("source_bbox_bp")
        bbox_bp = (
            (float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3]))
            if (sb and len(sb) == 4)
            else (
                float(ln["x_bp"]),
                float(ln["baseline_y_bp"]) - 0.85 * body_pt,
                float(ln["x_bp"]) + float(ln["width_bp"]),
                float(ln["baseline_y_bp"]) + 0.15 * body_pt,
            )
        )
        d["_bbox"] = bbox_bp
        txt = str(ln.get("text", "")).strip()
        if ink is not None and not (txt.startswith("$$") and txt.endswith("$$")):
            fc, inl, rel_f, vh, ob = _measure_line_typeface_physics(
                ink,
                bbox_bp,
                s,
                body_pitch_px,
                b_fill,
                b_ob,
                txt,
                explicit_gaps=ln.get("explicit_gaps"),
            )
        else:
            fc, inl, rel_f, vh, ob = "songti", [], 1.0, 1.30, b_ob
        if d.get("style_id") == "quote" and template.quote.enabled:
            fc = template.quote.typeface_class
        d["_font_class"] = fc
        d["_inline_styles"] = inl
        d["_rel_fill"] = rel_f
        d["_vh"] = vh
        d["_ob"] = ob
        enriched.append(d)

    # 4b. Structural style-level hygiene BEFORE paragraph merging:
    #   (i) Promote Chinese section headings (`三、...`, `一、...`, centered `习题 ...`) to `heading` so they
    #       NEVER shrink below body_pt (`8.5pt`)!
    #   (ii) Prevent isolated 1-2 line runs (e.g. `成立。`, `在定理证明之前...`) from falsely shrinking to
    #       `small_body` when they are NOT inside a contiguous >=3-line small_body zone (like exercises/notes)!
    re_sec_head = re.compile(r"^(?:[一二三四五六七八九十]+[、.]\s*[\u4e00-\u9fff]|习\s*题\s*[\d一二三四五六七八九十])")
    for d in enriched:
        t_s = str(d.get("text", "")).strip()
        if len(t_s) <= 22 and re_sec_head.match(t_s) and not t_s.endswith(("。", "，", "；")):
            d["style_id"] = "heading"
            if d["_rel_fill"] >= 1.12 and d["_vh"] <= 1.25:
                d["_font_class"] = "heiti"

    # Measure contiguous `small_body` runs (skipping display_math lines between small_body items!)
    sb_run_indices: list[list[int]] = []
    cur_sb_run: list[int] = []
    for idx, d in enumerate(enriched):
        t_s = str(d.get("text", "")).strip()
        if d.get("style_id") == "small_body":
            cur_sb_run.append(idx)
        elif t_s.startswith("$$") and t_s.endswith("$$") and cur_sb_run:
            continue
        else:
            if cur_sb_run:
                sb_run_indices.append(cur_sb_run)
                cur_sb_run = []
    if cur_sb_run:
        sb_run_indices.append(cur_sb_run)
    for run in sb_run_indices:
        # An isolated 1-2 line small_body tag surrounded by body prose (e.g. `成立。` or a 1-line remark)
        # is a per-line height jitter artifact, NOT a true small-body section (exercises/notes have >= 3 lines!)
        if len(run) <= 2:
            for idx in run:
                enriched[idx]["style_id"] = "body"

    # 4c. Bidirectional bold-theorem cohesion (e.g. multi-line Heiti theorems where the title line
    # `柯西中值定理 如果函数 f(x) 及 F(x) 满足` or `(3) 对任一 x ∈ (a,b)...` sits adjacent to confirmed
    # Heiti lines and has elevated CJK stroke fill >= 1.11x).
    for _pass in range(2):
        for idx in range(len(enriched)):
            cur = enriched[idx]
            if cur["_font_class"] != "songti":
                continue
            txt_c = str(cur.get("text", "")).strip()
            if txt_c.startswith("$$") and txt_c.endswith("$$"):
                continue
            has_bold_neighbor = False
            for off in (-1, 1, -2, 2):
                j = idx + off
                if not (0 <= j < len(enriched)):
                    continue
                nb = enriched[j]
                if nb["_font_class"] != "heiti":
                    continue
                if abs(off) == 2:
                    mid_txt = str(enriched[idx + (1 if off > 0 else -1)].get("text", "")).strip()
                    if not (mid_txt.startswith("$$") and mid_txt.endswith("$$")):
                        continue
                dy_nb = abs(float(cur["baseline_y_bp"]) - float(nb["baseline_y_bp"]))
                max_dy = 4.5 * body_lead if abs(off) == 2 else 1.75 * body_lead
                if dy_nb <= max_dy:
                    has_bold_neighbor = True
                    break
            if (
                has_bold_neighbor
                and cur["_rel_fill"] >= 1.11
                and cur["_vh"] <= 1.26
                and cur["_ob"] < 0.60
            ):
                cur["_font_class"] = "heiti"
                cur["_inline_styles"] = []

    # 5. Group main lines into 2D row bands -> emit Frame-Anchored DisplayMath, GridRows, and Prose!
    row_bands = _group_main_lines_into_row_bands(enriched, body_pt)
    prose_buf: list[dict[str, Any]] = []

    def flush_prose_buf() -> None:
        if not prose_buf:
            return
        first = prose_buf[0]
        st = str(first.get("style_id", "body"))
        sz = sb_pt if st == "small_body" else (
            template.quote.size_pt if (st == "quote" and template.quote.enabled) else (
                max(rules.heading_min_size_pt, body_pt) if st == "heading" else body_pt
            )
        )
        ld = sb_lead if st == "small_body" else (
            template.quote.leading_pt if (st == "quote" and template.quote.enabled) else body_lead
        )

        x0s = [float(b["_bbox"][0]) for b in prose_buf]
        x1s = [float(b["_bbox"][2]) for b in prose_buf]
        y0_min = min(float(b["_bbox"][1]) for b in prose_buf)
        y1_max = max(float(b["_bbox"][3]) for b in prose_buf)
        min_x0 = min(x0s)
        max_x1 = max(x1s)

        narrowed_r = margin_r
        narrowed_l = margin_l
        for fx0, fy0, fx1, fy1 in fig_boxes_bp:
            v_ov = min(y1_max, fy1) - max(y0_min, fy0)
            if v_ov >= 0.30 * min(y1_max - y0_min, fy1 - fy0):
                if fx0 >= margin_l + 0.35 * text_w:
                    narrowed_r = min(narrowed_r, fx0 - 6.0)
                elif fx1 <= margin_r - 0.35 * text_w:
                    narrowed_l = max(narrowed_l, fx1 + 6.0)

        is_centered = (
            len(prose_buf) == 1
            and (max_x1 - min_x0) <= 0.65 * text_w
            and abs(0.5 * (min_x0 + max_x1) - 0.5 * (margin_l + margin_r)) <= 0.08 * text_w
            and st in {"heading", "body", "small_body"}
            and len(str(first["text"])) <= 22
            and not str(first["text"]).endswith(("。", "，", "；", "："))
        )
        if is_centered and st != "heading":
            sz = max(sz, body_pt)

        if is_centered:
            fx = margin_l
            fw = text_w
            f_align: Literal["left", "center", "right", "justify"] = "center"
            indent_bp = 0.0
        else:
            base_l = narrowed_l
            if len(prose_buf) >= 2 and min_x0 >= narrowed_l + 1.25 * body_pt:
                base_l = min_x0
            elif len(prose_buf) == 1 and min_x0 >= narrowed_l + 1.15 * body_pt:
                base_l = narrowed_l
            fx = base_l
            fw = max(40.0, narrowed_r - base_l)
            first_x0 = float(first["_bbox"][0])
            indent_bp = max(0.0, first_x0 - base_l)
            if indent_bp < 0.70 * sz:
                indent_bp = 0.0
            elif abs(indent_bp - 2.0 * sz) <= 0.65 * sz:
                indent_bp = round(2.0 * sz, 2)
            f_align = "justify" if (len(prose_buf) >= 2 or (max_x1 >= narrowed_r - 1.5 * sz)) else "left"

        # Trim cross-line VL/OCR bleed (if line A ends with a duplicate of line B's start)
        cleaned_buf_texts: list[str] = [str(b["text"]).strip() for b in prose_buf]
        for bi in range(len(cleaned_buf_texts) - 1):
            ta = cleaned_buf_texts[bi]
            tb = cleaned_buf_texts[bi + 1]
            if len(tb) >= 6:
                prefix_b = tb[: min(12, len(tb))]
                pos_dup = ta.rfind(prefix_b)
                if pos_dup > 4 and pos_dup >= len(ta) - len(tb) - 4:
                    cleaned_buf_texts[bi] = ta[:pos_dup].rstrip()

        joined = cleaned_buf_texts[0]
        if st == "heading" or is_centered:
            joined = format_text_with_explicit_gaps(
                joined, first.get("explicit_gaps", []), min_gap_bp=0.52 * sz
            )
        for nxt_txt in cleaned_buf_texts[1:]:
            if nxt_txt:
                joined = _join_wrapped_text(joined, nxt_txt)

        # Paragraph-level publishing punctuation & inline-math normalization!
        use_math_norm = rules.math_inline_normalize or ("$" in joined)
        inline_styles_out = list(first.get("_inline_styles", []))
        if inline_styles_out:
            # Preserve exact leading inline-style prefix boundary while normalizing the rest of the paragraph
            sp0 = inline_styles_out[0]
            pref_part = joined[: sp0.end]
            rest_part = normalize_prose_typography(joined[sp0.end :], math_mode=use_math_norm)
            joined = pref_part + rest_part
        else:
            joined = normalize_prose_typography(joined, math_mode=use_math_norm)

        # TRUE PARAGRAPH-LEVEL PURE-CJK TYPEFACE DECISION (decided ONCE per merged paragraph,
        # never flipping random lines inside a Songti paragraph because of italic math!)
        fc: TypefaceClass = "songti"
        if st == "quote" and template.quote.enabled:
            fc = template.quote.typeface_class
        elif any(b["_font_class"] == "heiti" for b in prose_buf) and (
            sum(1 for b in prose_buf if b["_font_class"] == "heiti") >= math.ceil(0.5 * len(prose_buf))
        ):
            fc = "heiti"
        elif ink is not None and st == "body":
            para_sq_tiles: list[np.ndarray] = []
            for b in prose_buf:
                para_sq_tiles.extend(
                    _crop_cjk_tiles_in_line(ink, b["_bbox"], s, body_pitch_px, square_cjk_only=True)
                )
            n_cjk_p = sum(1 for c in joined if _is_cjk_ideograph(c))
            cjk_ratio_p = n_cjk_p / max(len(joined.replace(" ", "")), 1)
            if len(para_sq_tiles) >= 6 and n_cjk_p >= 8:
                p_fill, p_vh, p_ob = _measure_stroke_physics(_dense_cjk_subset(para_sq_tiles))
                p_rel = p_fill / max(b_fill, 0.05)
                if p_rel >= 1.20 and p_vh <= 1.24 and p_ob < 0.60:
                    fc = "heiti"
                elif (
                    "$" not in joined
                    and cjk_ratio_p >= 0.78
                    and (rules.allow_unindented_kaiti_prose or indent_bp >= 1.4 * sz)
                    and p_ob >= max(0.615, b_ob + 0.085)
                    and p_rel < 1.15
                ):
                    fc = "kaiti"

        if len(prose_buf) >= 2:
            dys = [
                float(prose_buf[k]["baseline_y_bp"]) - float(prose_buf[k - 1]["baseline_y_bp"])
                for k in range(1, len(prose_buf))
            ]
            med_dy = float(np.median(dys))
            if 0.80 * ld <= med_dy <= 1.25 * ld:
                ld = round(med_dy, 2)

        # Initialize multi-line body tracking smoothly from S4-calibrated book tracking
        init_track = (
            round(float(np.clip(spec.styles["body"].tracking_em * 0.42, 0.0, 0.055)), 4)
            if (len(prose_buf) >= 2 and st == "body")
            else 0.0
        )

        frames.append(
            RichFrame(
                frame_id=next_fid("prose"),
                kind="prose",
                x_bp=round(fx, 2),
                y_bp=round(y0_min, 2),
                width_bp=round(fw, 2),
                height_bp=round(max(y1_max - y0_min, ld), 2),
                font_class=fc,
                size_pt=round(sz, 2),
                leading_pt=round(ld, 2),
                tracking_em=init_track,
                align=f_align,
                first_line_indent_bp=round(indent_bp, 2),
                text=joined,
                inline_styles=[] if fc == "heiti" else inline_styles_out,
                line_count=len(prose_buf),
                style_id=st,
            )
        )
        prose_buf.clear()

    for band in row_bands:
        if len(band) >= 2:
            flush_prose_buf()
            if len(band) == 2:
                l_ln, r_ln = band[0], band[1]
                l_txt = str(l_ln.get("text", "")).strip()
                r_txt = str(r_ln.get("text", "")).strip()
                r_x0 = float(r_ln["_bbox"][0])
                m_tag = _RE_EQ_TAG.match(r_txt)
                is_l_math = (l_txt.startswith("$$") and l_txt.endswith("$$") and len(l_txt) > 4) or (
                    l_txt.startswith("$") and l_txt.endswith("$") and len(l_txt) > 2
                )
                if m_tag and is_l_math and r_x0 >= margin_l + 0.60 * text_w:
                    expr = l_txt[2:-2].strip() if l_txt.startswith("$$") else l_txt[1:-1].strip()
                    by0 = min(float(l_ln["_bbox"][1]), float(r_ln["_bbox"][1]))
                    by1 = max(float(l_ln["_bbox"][3]), float(r_ln["_bbox"][3]))
                    frames.append(
                        RichFrame(
                            frame_id=next_fid("math"),
                            kind="display_math",
                            x_bp=round(margin_l, 2),
                            y_bp=round(by0, 2),
                            width_bp=round(text_w, 2),
                            height_bp=round(max(by1 - by0, body_pt * 1.4), 2),
                            size_pt=body_pt,
                            text=expr,
                            math_tag=m_tag.group(1).strip(),
                            style_id="display_math",
                        )
                    )
                    continue

            by0 = min(float(x["_bbox"][1]) for x in band)
            by1 = max(float(x["_bbox"][3]) for x in band)
            is_sb = any(str(x.get("style_id", "")) == "small_body" for x in band)
            cells: list[GridColumnCell] = []
            for ci, item in enumerate(band):
                cx0 = float(item["_bbox"][0])
                next_x = float(band[ci + 1]["_bbox"][0]) - 6.0 if ci + 1 < len(band) else margin_r
                cw = max(30.0, next_x - cx0)
                cells.append(
                    GridColumnCell(
                        x_bp=round(cx0, 2),
                        width_bp=round(cw, 2),
                        text=str(item.get("text", "")).strip(),
                    )
                )
            frames.append(
                RichFrame(
                    frame_id=next_fid("grid"),
                    kind="grid_row",
                    x_bp=round(margin_l, 2),
                    y_bp=round(by0, 2),
                    width_bp=round(text_w, 2),
                    height_bp=round(max(by1 - by0, body_pt * 1.3), 2),
                    size_pt=sb_pt if is_sb else body_pt,
                    leading_pt=sb_lead if is_sb else body_lead,
                    grid_cells=cells,
                    style_id="small_body" if is_sb else "body",
                )
            )
            continue

        ln = band[0]
        txt = str(ln.get("text", "")).strip()
        st = str(ln.get("style_id", "body"))
        bx0, by0, bx1, by1 = ln["_bbox"]

        if txt.startswith("$$") and txt.endswith("$$") and len(txt) > 4:
            flush_prose_buf()
            mid_page = 0.5 * (margin_l + margin_r)
            mid_eq = 0.5 * (bx0 + bx1)
            eq_w = max(24.0, bx1 - bx0)
            is_centered_eq = (abs(mid_eq - mid_page) <= 0.14 * text_w) or (eq_w >= 0.65 * text_w)
            frames.append(
                RichFrame(
                    frame_id=next_fid("math"),
                    kind="display_math",
                    x_bp=round(margin_l if is_centered_eq else bx0, 2),
                    y_bp=round(by0, 2),
                    width_bp=round(text_w if is_centered_eq else max(eq_w + 18.0, 60.0), 2),
                    height_bp=round(max(by1 - by0, body_pt * 1.4), 2),
                    size_pt=sb_pt if st == "small_body" else body_pt,
                    align="center" if is_centered_eq else "left",
                    text=txt[2:-2].strip(),
                    style_id="display_math",
                )
            )
            continue

        if st == "heading":
            flush_prose_buf()
            prose_buf.append(ln)
            flush_prose_buf()
            continue

        if prose_buf:
            prev = prose_buf[-1]
            _p_bx0, p_by0, p_bx1, p_by1 = prev["_bbox"]
            dy_base = float(ln["baseline_y_bp"]) - float(prev["baseline_y_bp"])
            exp_lead = sb_lead if st == "small_body" else body_lead
            same_style = (prev.get("style_id") == st) and (
                (prev["_font_class"] == "heiti") == (ln["_font_class"] == "heiti")
            )
            starts_indent = bx0 >= margin_l + 1.15 * body_pt and not (
                prev["_bbox"][0] >= margin_l + 1.15 * body_pt and p_bx1 >= margin_r - 1.8 * body_pt
            )
            prev_short = (margin_r - p_bx1) >= 2.2 * body_pt
            prev_beside_fig = any(
                (min(p_by1, fy1) - max(p_by0, fy0) > 2.0) and (fx0 >= margin_l + 0.35 * text_w)
                for fx0, fy0, fx1, fy1 in fig_boxes_bp
            )
            cur_beside_fig = any(
                (min(by1, fy1) - max(by0, fy0) > 2.0) and (fx0 >= margin_l + 0.35 * text_w)
                for fx0, fy0, fx1, fy1 in fig_boxes_bp
            )
            width_transition = prev_beside_fig != cur_beside_fig
            if prev_beside_fig:
                prev_short = False
            dl_change = (
                ln.get("layout_block_id") is not None
                and prev.get("layout_block_id") is not None
                and ln.get("layout_block_id") != prev.get("layout_block_id")
            )
            # Never split mid-sentence on a noisy DocLayout box seam if prev reached the right margin
            # without sentence-ending punctuation and cur starts flush-left!
            if dl_change and not starts_indent and not prev_short:
                prev_t = str(prev.get("text", "")).strip()
                if prev_t and not prev_t.endswith(("。", "！", "？", "；", "：", ".", "!", "?")):
                    dl_change = False
            if (
                not same_style
                or dy_base > 1.48 * exp_lead
                or dy_base < 0.0
                or starts_indent
                or prev_short
                or width_transition
                or bool(ln.get("_inline_styles"))
                or dl_change
            ):
                flush_prose_buf()
        prose_buf.append(ln)

    flush_prose_buf()

    # 6. Emit Footnote zone as ONE unified flowing container anchored at the first footnote's scanned y0!
    # Prevents individual footnote frames from ever colliding when a footnote wraps by +1 line!
    fn_groups: list[list[dict[str, Any]]] = []
    for fln in fn_lines:
        ftxt = str(fln.get("text", "")).strip()
        if ftxt and ftxt[0] in _CIRCLED_SET:
            fn_groups.append([fln])
        elif fn_groups:
            fn_groups[-1].append(fln)
        else:
            fn_groups.append([fln])
    if fn_groups:
        sb0 = fn_groups[0][0].get("source_bbox_bp")
        fy0 = float(sb0[1]) if sb0 else (float(fn_groups[0][0]["baseline_y_bp"]) - 0.85 * fn_pt)
        sbl = fn_groups[-1][-1].get("source_bbox_bp")
        fy1 = float(sbl[3]) if sbl else (float(fn_groups[-1][-1]["baseline_y_bp"]) + 0.15 * fn_pt)
        # Measure actual footnote vertical pitch from consecutive footnote baselines on this page
        fn_dys = [
            float(fn_lines[k]["baseline_y_bp"]) - float(fn_lines[k - 1]["baseline_y_bp"])
            for k in range(1, len(fn_lines))
            if 6.0 <= (float(fn_lines[k]["baseline_y_bp"]) - float(fn_lines[k - 1]["baseline_y_bp"])) <= 16.0
        ]
        eff_fn_lead = round(float(np.median(fn_dys)), 2) if fn_dys else fn_lead
        eff_fn_pt = round(min(fn_pt, max(7.2, eff_fn_lead * 0.78)), 2)
        fn_paras: list[str] = []
        for fgrp in fn_groups:
            ftext = str(fgrp[0]["text"]).strip()
            for nxt in fgrp[1:]:
                ftext = _join_wrapped_text(ftext, str(nxt["text"]).strip())
            fn_paras.append(normalize_prose_typography(ftext, math_mode=("$" in ftext)))
        fn_indents = [
            max(0.0, float((g[0].get("source_bbox_bp") or [g[0]["x_bp"]])[0]) - margin_l)
            for g in fn_groups
        ]
        med_fn_ind = float(np.median(fn_indents)) if fn_indents else (1.8 * eff_fn_pt)
        eff_fn_indent = round(float(np.clip(med_fn_ind, 1.2 * eff_fn_pt, 2.6 * eff_fn_pt)), 2)
        frames.append(
            RichFrame(
                frame_id=next_fid("fnzone"),
                kind="footnote",
                x_bp=round(margin_l, 2),
                y_bp=round(fy0, 2),
                width_bp=round(text_w, 2),
                height_bp=round(max(fy1 - fy0, eff_fn_lead), 2),
                font_class="songti",
                size_pt=eff_fn_pt,
                leading_pt=eff_fn_lead,
                align="justify",
                first_line_indent_bp=eff_fn_indent,
                text="\n".join(fn_paras),
                line_count=len(fn_lines),
                style_id="footnote",
            )
        )

    frames = _dedup_and_resolve_frame_collisions(frames)
    return RichPageIR(
        page_number=pnum,
        width_bp=round(pw, 2),
        height_bp=round(ph, 2),
        margin_left_bp=round(margin_l, 2),
        margin_right_bp=round(margin_r, 2),
        frames=frames,
    )


def _dedup_and_resolve_frame_collisions(frames: list[RichFrame]) -> list[RichFrame]:
    """Universal 2D frame deduplication & vertical anti-collision guard.

    1. Drops residual OCR `prose`/`grid_row` fragments whose 2D area overlaps a
       `display_math`, `table`, or `figure` frame by >= 38% (prevents duplicate piecewise
       equations or edge fragments leaking from OCR alongside PP-DocLayoutV3).
    2. Drops duplicate overlapping `prose`/`grid_row` frames (IoA >= 45% in both axes),
       retaining the richer/longer frame.
    3. Gently relieves minor vertical touching between consecutive text frames so zero
       rendered lines collide.
    """
    anchors = [f for f in frames if f.kind in {"display_math", "table", "figure"}]
    kept: list[RichFrame] = []
    for fr in frames:
        if fr.kind in {"prose", "grid_row"}:
            fa = max(1.0, fr.width_bp * fr.height_bp)
            dup_anchor = False
            for anc in anchors:
                iw = max(0.0, min(fr.x_bp + fr.width_bp, anc.x_bp + anc.width_bp) - max(fr.x_bp, anc.x_bp))
                ih = max(0.0, min(fr.y_bp + fr.height_bp, anc.y_bp + anc.height_bp) - max(fr.y_bp, anc.y_bp))
                if (iw * ih) / fa >= 0.38:
                    dup_anchor = True
                    break
                # Also catch single-line prose fragment completely inside the vertical band of a display_math
                if anc.kind == "display_math" and fr.line_count == 1:
                    vh_ov = ih / max(fr.height_bp, 1.0)
                    if vh_ov >= 0.65 and iw >= 0.35 * fr.width_bp:
                        dup_anchor = True
                        break
            if dup_anchor:
                continue
        kept.append(fr)

    # Deduplicate overlapping text/grid/display_math frames (including duplicate straddling formulas!)
    def _text_richness(f: RichFrame) -> int:
        if f.kind == "grid_row":
            return sum(len(c.text) for c in f.grid_cells) + 20
        return len(f.text)

    text_indices = [i for i, f in enumerate(kept) if f.kind in {"prose", "grid_row", "display_math"}]
    drop_ids: set[int] = set()
    for a_pos in range(len(text_indices)):
        i = text_indices[a_pos]
        if i in drop_ids:
            continue
        fa = kept[i]
        for b_pos in range(a_pos + 1, len(text_indices)):
            j = text_indices[b_pos]
            if j in drop_ids:
                continue
            fb = kept[j]
            iw = max(0.0, min(fa.x_bp + fa.width_bp, fb.x_bp + fb.width_bp) - max(fa.x_bp, fb.x_bp))
            ih = max(0.0, min(fa.y_bp + fa.height_bp, fb.y_bp + fb.height_bp) - max(fa.y_bp, fb.y_bp))
            min_w = max(1.0, min(fa.width_bp, fb.width_bp))
            min_h = max(1.0, min(fa.height_bp, fb.height_bp))
            # For two display_math frames or display_math vs math-bearing grid_row, a looser vertical overlap
            # threshold (>= 32%) catches broken straddling duplicate formulas cleanly!
            both_mathish = (
                (fa.kind == "display_math" or (fa.kind == "grid_row" and any("$" in c.text for c in fa.grid_cells)))
                and (fb.kind == "display_math" or (fb.kind == "grid_row" and any("$" in c.text for c in fb.grid_cells)))
            )
            v_thresh = 0.30 if both_mathish else 0.55
            if (iw / min_w) >= 0.45 and (ih / min_h) >= v_thresh:
                # Prefer grid_row over straddling display_math when grid_row carries lead-in label + formula
                score_a = _text_richness(fa) + (40 if fa.kind == "grid_row" else 0)
                score_b = _text_richness(fb) + (40 if fb.kind == "grid_row" else 0)
                if score_a >= score_b:
                    drop_ids.add(j)
                else:
                    drop_ids.add(i)
                    break

    cleaned = [f for idx, f in enumerate(kept) if idx not in drop_ids]

    # Gentle vertical anti-collision pass for consecutive prose/grid/math frames
    flow_idxs = sorted(
        [i for i, f in enumerate(cleaned) if f.kind in {"prose", "grid_row", "display_math"}],
        key=lambda i: (cleaned[i].y_bp, cleaned[i].x_bp),
    )
    for k in range(len(flow_idxs) - 1):
        fa = cleaned[flow_idxs[k]]
        fb = cleaned[flow_idxs[k + 1]]
        iw = max(0.0, min(fa.x_bp + fa.width_bp, fb.x_bp + fb.width_bp) - max(fa.x_bp, fb.x_bp))
        if iw < 0.25 * min(fa.width_bp, fb.width_bp):
            continue
        est_h_a = (
            max(fa.height_bp, (fa.line_count - 1) * fa.leading_pt + fa.size_pt * 1.15)
            if fa.kind == "prose"
            else fa.height_bp
        )
        overlap_y = (fa.y_bp + est_h_a) - fb.y_bp
        if 0.5 < overlap_y <= 12.0:
            if fa.kind == "prose" and fa.line_count >= 2:
                # Tighten leading slightly first before shifting y
                avail_h = max(fa.size_pt * 1.1 * fa.line_count, fb.y_bp - fa.y_bp - 1.0)
                new_ld = (avail_h - fa.size_pt * 1.15) / max(fa.line_count - 1, 1)
                fa.leading_pt = round(max(fa.size_pt * 1.12, min(fa.leading_pt, new_ld)), 2)
                est_h_a = (fa.line_count - 1) * fa.leading_pt + fa.size_pt * 1.15
                overlap_y = (fa.y_bp + est_h_a) - fb.y_bp
            if overlap_y > 0.5:
                fb.y_bp = round(fb.y_bp + min(overlap_y + 1.0, 5.0), 2)

    # Also trim cross-frame duplicate tail bleed (e.g. frame A's last line accidentally absorbed frame B!)
    prose_ordered = sorted(
        [f for f in cleaned if f.kind == "prose"],
        key=lambda f: (f.y_bp, f.x_bp),
    )
    for k in range(len(prose_ordered) - 1):
        fa = prose_ordered[k]
        fb = prose_ordered[k + 1]
        if 0.0 <= fb.y_bp - fa.y_bp <= fa.height_bp + 24.0 and len(fb.text) >= 6:
            pref_b = fb.text.strip()[: min(12, len(fb.text.strip()))]
            pos = fa.text.rfind(pref_b)
            if pos >= 6:
                fa.text = fa.text[:pos].rstrip()

    return cleaned


def build_rich_book_ir(
    program: BookProgram,
    template: BookTemplate,
    scan_grays: dict[int, np.ndarray],
    *,
    hierarchy: BookHierarchy | None = None,
    candidates: list[CandidateFont] | None = None,
    vlm_config: VLMConfig | None = None,
) -> RichBookIR:
    """Lift `BookProgram` + raw scans into a Frame-Anchored Rich Visual-Style IR (`RichBookIR`)."""
    palette = build_typst_palette(template, hierarchy=hierarchy, candidates=candidates)
    rules = invert_book_global_rules(program, template, scan_grays, vlm_config=vlm_config)
    pages_out = [
        _build_rich_page_ir(p, program, template, palette, scan_grays.get(int(p["page_number"])), rules)
        for p in program.content.get("pages", [])
    ]
    return RichBookIR(palette=palette, rules=rules, pages=pages_out)
