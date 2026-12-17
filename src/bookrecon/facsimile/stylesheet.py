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

import numpy as np
from pydantic import BaseModel, Field

from ..glyphs.font_catalog import InferredFontPalette
from ..program import BookProgram
from ..punctuation import (
    PeriodStyle,
    infer_book_period_style,
    normalize_text_period_style,
)
from ..punctuation import (
    _component_has_interior_hole as _component_has_interior_hole,  # noqa: PLC0414  # compatibility export
)
from ..spec.template import BookTemplate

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
