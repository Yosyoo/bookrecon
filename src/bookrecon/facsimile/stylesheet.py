"""BookRecon v12 L4 Book-Level Discrete Style Sheet (`stylesheet.py`).

Replaces per-line continuous font-size guessing (`h_bp / 0.88` -> 7.1–11.1pt body drift) and
hardcoded punctuation rewriting with a true book-level L4 style specification:
  1. `BookStyleSheet`: locked discrete publishing `SizeCode`s (standard Chinese sizes + 0.5pt grid)
     bound to named style tokens (`body`, `heading_1`, `heading_2`, `theorem_head`, `caption`,
     `sidebar`, `footnote`, `header`, `mono`), plus locked CJK/Latin/Math font families and
     book-level period style (`hollow_circle` `。` vs `fullwidth_dot` `．` vs `halfwidth_dot` `.`).
  2. `infer_book_period_style()`: pure 2D connected-component hole topology (Euler number 0 donut
     vs Euler number 1 solid disk) across sentence-ending CJK periods — zero book-name hardcoding!
  3. `bind_lines_to_stylesheet()`: binds every `FacsimileLine` strictly to one named `style_id`
     from `BookStyleSheet`, guaranteeing `distinct_body_sizes == 1` (`body_size_cv == 0.000`)!
"""

from __future__ import annotations

import re
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..glyphs.font_catalog import InferredFontPalette
from ..program import BookProgram
from ..spec.template import BookTemplate

PeriodStyle = Literal["hollow_circle", "fullwidth_dot", "halfwidth_dot"]

# Discrete publishing SizeCode ladder (Chinese standard sizes + 0.5pt textbook increments)
DISCRETE_SIZE_LADDER: tuple[float, ...] = (
    5.5,
    6.5,
    7.5,
    8.0,
    8.5,
    9.0,
    9.5,
    10.0,
    10.5,
    11.0,
    12.0,
    13.0,
    14.0,
    15.0,
    16.0,
    18.0,
    20.0,
    22.0,
    24.0,
)

_RE_CJK_BEFORE_PERIOD = re.compile(r"([\u4e00-\u9fff）)】」』》”’])([。．.])(?![0-9A-Za-z.])")
_RE_MATH_SPAN = re.compile(r"\$[^$]+\$")


def snap_discrete_size_pt(raw_pt: float) -> float:
    """Snap any measured size strictly to the nearest discrete publishing SizeCode."""
    return min(DISCRETE_SIZE_LADDER, key=lambda s: abs(s - raw_pt))


class BookStyleSpec(BaseModel):
    style_id: str
    size_pt: float
    font_role: Literal["body", "heading", "secondary", "fangsong", "mono", "latin_sans"]
    bold: bool = False
    leading_pt: float = 0.0
    description: str = ""


class BookStyleSheet(BaseModel):
    schema_version: str = "l4-stylesheet-v12"
    body_size_pt: float
    body_leading_pt: float
    period_style: PeriodStyle = "hollow_circle"
    period_char: str = "。"
    period_votes: dict[str, int] = Field(default_factory=dict)
    body_cjk_family: str = ""
    heading_cjk_family: str = ""
    secondary_cjk_family: str = ""
    fangsong_family: str = ""
    latin_serif_family: str = ""
    latin_sans_family: str = ""
    latin_mono_family: str = ""
    math_family: str = ""
    math_bold_vector_style: str = "bold_upright"
    styles: dict[str, BookStyleSpec] = Field(default_factory=dict)


def _component_has_interior_hole(bin_patch: np.ndarray) -> bool:
    """Return True iff the largest foreground ink component has an enclosed white hole (donut `。` vs solid dot `．`)."""
    if bin_patch.size == 0 or int(bin_patch.sum()) < 6:
        return False
    # Pad by 2px of background (0) so border flood-fill reaches all exterior white pixels
    padded = cv2.copyMakeBorder((bin_patch > 0).astype(np.uint8), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    h, w = padded.shape
    # Keep ONLY the largest connected component (the period glyph itself)
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(padded, connectivity=8)
    if n_cc <= 1:
        return False
    best_c = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    fg = (lbl == best_c).astype(np.uint8)
    bx, by, bw, bh, fg_area = (int(st[best_c, k]) for k in range(5))
    if bw < 3 or bh < 3 or fg_area < 6:
        return False

    # Flood-fill background (fg == 0) starting from (0, 0)
    bg = (1 - fg).astype(np.uint8)
    ff = bg.copy()
    mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 2)
    # Any pixel still equal to 1 in `ff` is an ENCLOSED WHITE HOLE inside the period!
    hole_area = int(np.sum(ff == 1))
    # Also check dark-center ratio for tiny low-DPI scans where a hollow circle's 1px hole may partially close:
    # a hollow circle has lower fill density inside its bounding box (~0.38..0.64) vs a solid dot (~0.68..0.90)
    if hole_area >= 1:
        return True
    bbox_fill = fg_area / max(float(bw * bh), 1.0)
    # Check center 3x3 luminance trough (for slightly blurry scans of `。`)
    cy, cx = by + bh // 2, bx + bw // 2
    return bool(bw >= 7 and bh >= 7 and bbox_fill < 0.60 and fg[cy, cx] == 0)


def infer_book_period_style(
    program: BookProgram,
    scan_grays: dict[int, np.ndarray],
) -> tuple[PeriodStyle, str, dict[str, int]]:
    """Infer whether this book uses hollow-circle `。` or solid fullwidth dot `．` from pure 2D period topology."""
    body_pt = (
        float(program.spec.styles["body"].size.size_pt)
        if "body" in program.spec.styles
        else 10.5
    )
    n_hollow = 0
    n_solid = 0

    for pg in program.content.get("pages", []):
        pnum = int(pg["page_number"])
        scan_g = scan_grays.get(pnum)
        if scan_g is None:
            continue
        sh, sw = scan_g.shape[:2]
        pw = float(pg.get("width_bp", 420.0))
        ph = float(pg.get("height_bp", 595.0))
        sx, sy = sw / max(pw, 1.0), sh / max(ph, 1.0)
        paper_l = float(np.percentile(scan_g, 92))
        thr = max(110.0, paper_l - 42.0)

        for ln in pg.get("lines", []):
            txt = str(ln.get("text", "") or "").strip()
            bb = ln.get("source_bbox_bp")
            if not txt or not bb or len(bb) != 4:
                continue
            # Inspect ONLY clean sentence-ending periods right at the END of CJK lines (exact x position known!)
            if len(txt) < 6 or txt[-1] not in ("。", "．", "."):
                continue
            if not re.search(r"[\u4e00-\u9fff）)】」』》”’]$", txt[:-1]):
                continue
            x0, y0, x1, y1 = (float(v) for v in bb)
            if y0 < 0.09 * ph or y1 > 0.90 * ph or (x1 - x0) < 40.0:
                continue
            # Crop the rightmost ~0.9*body_pt of the line (lower half holds the sentence-ending period!)
            px0 = max(0, round((x1 - 0.85 * body_pt) * sx))
            px1 = min(sw, round((x1 + 1.5) * sx))
            py0 = max(0, round((y0 + 0.30 * (y1 - y0)) * sy))
            py1 = min(sh, round((y1 + 1.5) * sy))
            if px1 - px0 < 5 or py1 - py0 < 5:
                continue
            roi = scan_g[py0:py1, px0:px1]
            ink = (roi < thr).astype(np.uint8)
            # Find rightmost small isolated ink component (size <= 0.55 * body_pt) -> the period!
            n_cc, _lbl, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
            best_comp = None
            best_rx = -1
            max_p = max(6.0, 0.52 * body_pt * max(sx, sy))
            min_p = max(2.0, 0.10 * body_pt * min(sx, sy))
            for cid in range(1, n_cc):
                cx, cy, cw, ch, area = (int(st[cid, k]) for k in range(5))
                if (
                    min_p <= cw <= max_p
                    and min_p <= ch <= max_p
                    and 0.45 <= (cw / max(ch, 1)) <= 1.85
                    and area >= 6
                    and cx + cw > best_rx
                ):
                    best_rx = cx + cw
                    best_comp = (cx, cy, cw, ch)
            if best_comp is None:
                continue
            cx, cy, cw, ch = best_comp
            sub = ink[cy : cy + ch, cx : cx + cw]
            if _component_has_interior_hole(sub):
                n_hollow += 1
            else:
                n_solid += 1

    votes = {"hollow_circle": n_hollow, "solid_dot": n_solid}
    if n_solid + n_hollow >= 3 and n_solid >= 1.35 * max(n_hollow, 1):
        return "fullwidth_dot", "．", votes
    return "hollow_circle", "。", votes


def normalize_text_period_style(markup: str, period_char: str) -> str:
    """Enforce the book's locked period glyph (`．` vs `。`) and pull trailing CJK punctuation out of `$...$` math."""
    if not markup or period_char not in ("。", "．", "."):
        return markup
    out: list[str] = []
    pos = 0
    for m in _RE_MATH_SPAN.finditer(markup):
        if m.start() > pos:
            out.append(_RE_CJK_BEFORE_PERIOD.sub(rf"\1{period_char}", markup[pos : m.start()]))
        span = m.group(0)
        # Pull trailing CJK punctuation (`。`, `．`, `，`, `；`, `：`) out of inline `$...$` so it renders in body CJK font!
        m_trail = re.match(r"^(\$)(.+?)([。．,，；：])\s*(\$)$", span, flags=re.DOTALL)
        if m_trail and not span.startswith("$ "):
            p_out = period_char if m_trail.group(3) in ("。", "．") else m_trail.group(3)
            out.append(f"${m_trail.group(2).rstrip()}${p_out}")
        else:
            # Also normalize stray `。` inside math when book uses solid dot `．`
            out.append(span.replace("。", period_char) if period_char == "．" else span)
        pos = m.end()
    if pos < len(markup):
        tail = markup[pos:]
        # If tail starts immediately with `。` right after a `$...$` math span, normalize it too!
        if pos > 0 and tail.startswith("。") and period_char == "．":
            tail = period_char + tail[1:]
        out.append(_RE_CJK_BEFORE_PERIOD.sub(rf"\1{period_char}", tail))
    return "".join(out)


def build_book_stylesheet(
    program: BookProgram,
    template: BookTemplate,
    inferred_fonts: InferredFontPalette,
    scan_grays: dict[int, np.ndarray],
) -> BookStyleSheet:
    """Build the locked L4 book-level discrete style sheet from S2/S3 metrology + font palette + period topology."""
    raw_body_pt = (
        float(program.spec.styles["body"].size.size_pt)
        if "body" in program.spec.styles
        else float(template.body_size_pt)
    )
    body_pt = snap_discrete_size_pt(raw_body_pt)
    body_lead = round(float(template.body_leading_pt or body_pt * 1.55), 2)

    # Derive role sizes from measured `program.spec.styles` when present, falling back cleanly to proportional ratios
    measured_styles = getattr(program.spec, "styles", {}) or {}

    def _measured_size(keys: tuple[str, ...], fallback_pt: float) -> float:
        for k in keys:
            st = measured_styles.get(k)
            if st is not None and float(getattr(st, "size_pt", 0.0) or 0.0) >= 6.0:
                return snap_discrete_size_pt(float(st.size_pt))
        return snap_discrete_size_pt(fallback_pt)

    h1_raw = max(body_pt + 2.5, float(template.heading_size_pt or body_pt * 1.32))
    h1_pt = _measured_size(("chapter", "h1", "heading_1", "heading"), h1_raw)
    h2_pt = _measured_size(("section", "h2", "heading_2"), max(body_pt + 1.0, min(h1_pt - 1.0, body_pt * 1.14)))
    sidebar_pt = _measured_size(("quote", "sidebar", "secondary_2"), max(8.0, body_pt * 0.88))
    footnote_pt = _measured_size(("footnote", "secondary_1"), max(7.5, body_pt * 0.82))
    header_pt = _measured_size(("header",), max(7.5, body_pt * 0.82))
    caption_pt = _measured_size(("caption",), max(8.0, body_pt * 0.90))
    mono_pt = _measured_size(("mono", "code"), max(7.5, body_pt * 0.85))

    p_style, p_char, p_votes = infer_book_period_style(program, scan_grays)

    hdr_role = getattr(inferred_fonts, "header_cjk_role", "body")
    hdr_bold = getattr(inferred_fonts, "header_cjk_weight", "regular") == "bold"
    fn_role = getattr(inferred_fonts, "footnote_cjk_role", "body")
    cap_role = getattr(inferred_fonts, "caption_cjk_role", "heading")
    cap_bold = cap_role == "heading"
    qt_role = getattr(inferred_fonts, "quote_cjk_role", "secondary")

    styles = {
        "body": BookStyleSpec(
            style_id="body",
            size_pt=body_pt,
            font_role="body",
            bold=False,
            leading_pt=body_lead,
            description="Main prose body (locked discrete SizeCode across entire book)",
        ),
        "heading_1": BookStyleSpec(
            style_id="heading_1",
            size_pt=h1_pt,
            font_role="heading",
            bold=True,
            leading_pt=round(h1_pt * 1.35, 2),
            description="Primary title / chapter / section heading",
        ),
        "heading_2": BookStyleSpec(
            style_id="heading_2",
            size_pt=h2_pt,
            font_role="heading",
            bold=True,
            leading_pt=round(h2_pt * 1.35, 2),
            description="Secondary subsection heading",
        ),
        "theorem_head": BookStyleSpec(
            style_id="theorem_head",
            size_pt=body_pt,
            font_role="heading",
            bold=True,
            leading_pt=body_lead,
            description="Same-size bold heading / theorem / definition lead",
        ),
        "caption": BookStyleSpec(
            style_id="caption",
            size_pt=caption_pt,
            font_role=cap_role,
            bold=cap_bold,
            leading_pt=round(caption_pt * 1.35, 2),
            description="Figure/table caption derived from inferred book font palette",
        ),
        "sidebar": BookStyleSpec(
            style_id="sidebar",
            size_pt=sidebar_pt,
            font_role=qt_role,
            bold=False,
            leading_pt=round(sidebar_pt * 1.4, 2),
            description="Boxed sidebar / callout / block quote derived from inferred book font palette",
        ),
        "footnote": BookStyleSpec(
            style_id="footnote",
            size_pt=footnote_pt,
            font_role=fn_role,
            bold=False,
            leading_pt=round(footnote_pt * 1.35, 2),
            description="Bottom-of-page footnote text derived from inferred book font palette",
        ),
        "header": BookStyleSpec(
            style_id="header",
            size_pt=header_pt,
            font_role=hdr_role,
            bold=hdr_bold,
            leading_pt=round(header_pt * 1.25, 2),
            description="Running header and page folio derived from inferred book font palette",
        ),
        "mono": BookStyleSpec(
            style_id="mono",
            size_pt=mono_pt,
            font_role="mono",
            bold=False,
            leading_pt=round(mono_pt * 1.35, 2),
            description="Monospace code / algorithm listing",
        ),
    }

    return BookStyleSheet(
        body_size_pt=body_pt,
        body_leading_pt=body_lead,
        period_style=p_style,
        period_char=p_char,
        period_votes=p_votes,
        body_cjk_family=inferred_fonts.body_cjk_family,
        heading_cjk_family=inferred_fonts.heading_cjk_family,
        secondary_cjk_family=inferred_fonts.secondary_cjk_family,
        fangsong_family=inferred_fonts.fangsong_family,
        latin_serif_family=inferred_fonts.latin_serif_family,
        latin_sans_family=inferred_fonts.latin_sans_family,
        latin_mono_family=inferred_fonts.latin_mono_family,
        math_family=inferred_fonts.math_family,
        math_bold_vector_style=inferred_fonts.math_bold_vector_style,
        styles=styles,
    )


def bind_lines_to_stylesheet(
    lines: list[Any],
    stylesheet: BookStyleSheet,
    layers: Any,
    pw_bp: float,
    ph_bp: float,
    *,
    closed_boxes: list[tuple[float, float, float, float]] | None = None,
) -> None:
    """Bind EVERY `FacsimileLine` strictly to one discrete `BookStyleSheet` token (ZERO continuous size drift!)."""
    # Detect footnote divider rule y-coordinate
    footnote_rule_y: float | None = None
    for r in layers.rules:
        if (
            r.orientation == "h"
            and r.y0_bp > 0.55 * ph_bp
            and 25.0 <= (r.x1_bp - r.x0_bp) <= 0.55 * pw_bp
            and (footnote_rule_y is None or r.y0_bp < footnote_rule_y)
        ):
            footnote_rule_y = r.y0_bp

    body_pt = stylesheet.body_size_pt
    boxes = closed_boxes or []

    for ln in lines:
        if ln.kind == "display_math":
            ln.style_id = "body"
            ln.size_pt = body_pt
            continue

        # Normalize period glyph strictly to the book's inferred period convention (`．` vs `。`)
        ln.typst_markup = normalize_text_period_style(ln.typst_markup, stylesheet.period_char)

        ym = 0.5 * (ln.y0_bp + ln.y1_bp)
        xm = 0.5 * (ln.x0_bp + ln.x1_bp)
        txt = ln.raw_text.strip()

        # Check if inside a narrow sidebar box (`width <= 0.55 * pw`)
        in_narrow_sidebar = any(
            (bx1 - bx0) <= 0.55 * pw_bp and bx0 - 2.0 <= xm <= bx1 + 2.0 and by0 - 2.0 <= ym <= by1 + 2.0
            for bx0, by0, bx1, by1 in boxes
        )

        # Assign discrete book-level style_id!
        if ln.y0_bp < 0.085 * ph_bp or ln.y1_bp > 0.915 * ph_bp:
            sid = "header"
        elif footnote_rule_y is not None and ln.y0_bp > footnote_rule_y + 1.0:
            sid = "footnote"
        elif ln.font_role == "mono":
            sid = "mono"
        elif in_narrow_sidebar:
            sid = "sidebar"
        elif re.match(r"^(?:表|图|Table|Fig\.?)\s*\d", txt) and len(txt) <= 44:
            sid = "caption"
        elif ln.font_role == "secondary":
            sid = "sidebar"
        elif ln.font_role == "heading":
            if ln.size_pt >= body_pt + 2.2:
                sid = "heading_1"
            elif ln.size_pt >= body_pt + 0.9:
                sid = "heading_2"
            elif ln.bold:
                sid = "theorem_head"
            else:
                sid = "caption"
        else:
            sid = "body"

        spec = stylesheet.styles[sid]
        ln.style_id = sid
        # HARD-LOCK size_pt strictly to the discrete stylesheet spec!
        ln.size_pt = spec.size_pt
        if sid in ("header", "footnote", "mono", "caption"):
            ln.font_role = spec.font_role
            ln.bold = spec.bold
        elif sid == "body":
            ln.font_role = "body"
            ln.bold = False
        elif sid == "sidebar":
            # Honor stylesheet role unless the line already carries a detected heading/bold label
            if in_narrow_sidebar and ln.font_role == "body":
                ln.font_role = spec.font_role
                ln.bold = spec.bold
        elif sid in ("heading_1", "heading_2", "theorem_head"):
            ln.font_role = spec.font_role
            ln.bold = spec.bold
