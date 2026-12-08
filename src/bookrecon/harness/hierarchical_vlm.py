"""BookRecon v14 Global Book-Hierarchy Constrained VLM Engine (`hierarchical_vlm.py`).

Replaces Red/Blue pixel-diff local fitting (which induces per-page spacing reward hacking)
with a principled 3-stage publishing architecture:

  - **Stage 0 (Objective Physical Metrology — Deterministic)**:
    Trim size, odd/even margins, body size & leading (S2/S3), multi-script font catalog +
    S4/visual font arbitration, 2D period topology (`．` vs `。`), circled footnote detection,
    pre-vectorized figure PDFs & measured `#table` assets (`nontext/`), and high-recall
    PaddleOCR/VL text+formula reference transcripts.

  - **Stage 1 (Cross-Page Global Book Hierarchy Inversion -> Locked `book_theme.typ`)**:
    VLM observes sampled pages across the entire book jointly (plus header/footer zoom strips)
    and outputs ONE strictly typed `BookHierarchySpec` JSON covering every hierarchy level
    (`h1`, `h2`, `theorem_box`, `theorem_inline`, `example_block`, `proof_block`, `sidebar_wrap`,
    `quote_box`, `exercise_block`, `footnote`, `header`, `footer`).
    `compile_book_theme_typst` compiles `BookHierarchySpec` deterministically into locked Typst 0.15
    macros — including `#wrap-box` (1:1 rectangular wrap-around) and `#side-figure` (1:1 mixed
    text-figure side-by-side layout).

  - **Stage 2 (Constrained Per-Page Semantic & Spatial Composition)**:
    VLM reads each clean original scan + Paddle reference + vector figure manifest and emits ONLY
    declarative calls to the locked `book_theme.typ` macros. `enforce_page_hierarchy_constraints`
    hard-blocks per-page `#set par/text/page`, negative `#v(-...)`, and ad-hoc style drift so
    every instance of a hierarchy level across the entire book renders identically.

  - **Stage 3 (Two-Tier Relational & Spatial Visual QA — ZERO Red/Blue Pixel Diff!)**:
    * Tier A (Cross-Page Global Calibration): VLM inspects clean `[Scan | Render]` pairs across
      pages to calibrate book-wide `BookHierarchySpec` parameters (header/footer alignment,
      theorem styling, global leading scale) ONCE for the entire book.
    * Tier B (Per-Page Relational Audit): VLM inspects clean `[Scan | Render]` side-by-side
      (NO Red/Blue pixel soup!) to verify where every word/line sits (column/wrap split points),
      each figure/box's relative position & width, hierarchy tags, and missing/garbled formulas.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pdfplumber
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..facsimile.stylesheet import infer_book_period_style, normalize_text_period_style
from ..glyphs.font_catalog import InferredFontPalette, infer_book_font_palette_mllm
from ..program import BookProgram
from ..spec.template import BookTemplate
from ..typst_engine.compiler import TypstCompileResult, compile_book_typst
from ..typst_engine.palette import BookTypstPalette, build_typst_palette
from ..vlm_client import call_mllm_vision, vlm_is_configured
from .page_metrology import (
    _RE_CJK,
    _RE_NUM_TAG,
    _append_trace,
    _build_contact_sheet,
    _build_header_footer_zoom_sheet,
    _build_page_reference_manifest,
    _cjk_bigrams,
    _detect_printed_parity,
    _measure_page_horizontal_margins,
    _measure_page_vertical_bands,
    _merge_inferred_fonts_into_palette,
    _split_page_slots,
    _strip_code_fence,
)

FontRole = Literal["body", "heading", "secondary", "fangsong", "mono"]
AlignRole = Literal["left", "center", "right"]


class HeaderMasterSpec(BaseModel):
    present: bool = True
    has_folio: bool = False
    odd_align: Literal["left", "center", "right", "split"] = "right"
    even_align: Literal["left", "center", "right", "split"] = "left"
    rule_style: Literal["none", "full_below", "flanking_short", "double_below"] = "none"
    font_role: FontRole = "body"
    size_pt: float = 9.0


class FooterMasterSpec(BaseModel):
    present: bool = False
    odd_align: AlignRole = "right"
    even_align: AlignRole = "left"
    decoration: Literal["plain", "dots"] = "plain"
    size_pt: float = 9.0


class HeadingLevelSpec(BaseModel):
    font_role: FontRole = "heading"
    bold: bool = True
    size_pt: float = 13.0
    align: AlignRole = "left"
    space_above_em: float = 0.9
    space_below_em: float = 0.45
    tracking_em: float = 0.0


class TheoremBoxSpec(BaseModel):
    stroke_pt: float = 0.65
    fill_luma: int = 255
    radius_pt: float = 0.0
    inset_x_pt: float = 9.5
    inset_y_pt: float = 7.5
    title_font_role: FontRole = "heading"
    title_bold: bool = True
    space_v_em: float = 0.45


class TheoremInlineSpec(BaseModel):
    whole_bold: bool = True
    font_role: FontRole = "heading"
    space_above_em: float = 0.45
    space_below_em: float = 0.35


class ExampleBlockSpec(BaseModel):
    has_top_rule: bool = False
    has_bottom_rule: bool = False
    rule_pt: float = 0.5
    lead_font_role: FontRole = "heading"
    lead_bold: bool = True
    space_v_em: float = 0.45


class ProofBlockSpec(BaseModel):
    lead_font_role: FontRole = "heading"
    lead_bold: bool = True
    qed_style: Literal["solid_square", "hollow_square", "none"] = "none"


class SidebarWrapSpec(BaseModel):
    stroke_pt: float = 0.65
    shadow_pt: float = 4.2
    fill_luma: int = 255
    font_role: FontRole = "body"
    size_pt: float = 8.8
    default_width_pct: float = 38.0


class QuoteBoxSpec(BaseModel):
    stroke_pt: float = 0.65
    fill_luma: int = 255
    font_role: FontRole = "secondary"
    size_pt: float = 9.5
    inset_pt: float = 9.0


class ExerciseBlockSpec(BaseModel):
    font_role: FontRole = "body"
    size_pt: float = 9.2
    leading_scale: float = 0.92
    spacing_em: float = 0.45


class FootnoteSpec(BaseModel):
    separator_pct: float = 30.0
    font_role: FontRole = "body"
    size_pt: float = 8.2
    indent_em: float = 2.0
    marker_style: Literal["circled", "arabic"] = "arabic"


class BookHierarchySpec(BaseModel):
    """Book-wide locked L4 semantic hierarchy & style contract (enforced identically on EVERY page)."""

    book_genre: str = "Academic textbook"
    body_indent_em: float = 2.0
    body_justify: bool = True
    body_leading_scale: float = 1.0
    paragraph_gap_em: float = 0.0
    period_style: Literal["fullwidth_dot", "hollow_circle"] = "hollow_circle"
    period_char: Literal["．", "。"] = "。"
    bold_vector_style: Literal["bold_upright", "blackboard"] = "bold_upright"
    header: HeaderMasterSpec = Field(default_factory=HeaderMasterSpec)
    footer: FooterMasterSpec = Field(default_factory=FooterMasterSpec)
    h1: HeadingLevelSpec = Field(
        default_factory=lambda: HeadingLevelSpec(size_pt=14.0, align="center", space_above_em=1.2, space_below_em=0.8)
    )
    h2: HeadingLevelSpec = Field(
        default_factory=lambda: HeadingLevelSpec(size_pt=11.5, align="left", space_above_em=0.85, space_below_em=0.4)
    )
    theorem_box: TheoremBoxSpec = Field(default_factory=TheoremBoxSpec)
    theorem_inline: TheoremInlineSpec = Field(default_factory=TheoremInlineSpec)
    example_block: ExampleBlockSpec = Field(default_factory=ExampleBlockSpec)
    proof_block: ProofBlockSpec = Field(default_factory=ProofBlockSpec)
    sidebar_wrap: SidebarWrapSpec = Field(default_factory=SidebarWrapSpec)
    quote_box: QuoteBoxSpec = Field(default_factory=QuoteBoxSpec)
    exercise_block: ExerciseBlockSpec = Field(default_factory=ExerciseBlockSpec)
    footnote: FootnoteSpec = Field(default_factory=FootnoteSpec)
    notes: str = ""


class RelationalPageTelemetry(BaseModel):
    page_number: int
    compiled: bool = False
    page_count: int = 1
    image_xobjects: int = 0
    char_overlap_collisions: int = 0
    cjk_recall: float = 0.0
    bigram_recall: float = 0.0
    num_token_recall: float = 1.0
    formula_recall: float = 1.0
    figure_recall: float = 1.0
    bare_math_leaks: int = 0
    literal_dollar_leaks: int = 0
    style_violations_stripped: int = 0
    missing_lines: list[str] = Field(default_factory=list)
    missing_formulas: list[str] = Field(default_factory=list)
    missing_figures: list[str] = Field(default_factory=list)
    qa_defects_found: int = 0
    rounds_executed: int = 0


class HierarchicalVLMResult(BaseModel):
    book_typ_path: str
    book_pdf_path: str
    hierarchy_spec_path: str
    theme_typ_path: str
    trace_path: str
    report_path: str
    pages: int
    overflow_pages: int
    total_image_xobjects: int
    total_collisions: int
    mean_cjk_recall: float
    total_style_violations_stripped: int
    compare_images: list[str] = Field(default_factory=list)
    page_telemetry: list[RelationalPageTelemetry] = Field(default_factory=list)


_THEME_API_DOC = """\
LOCKED BOOK THEME API (`book_theme.typ`) — USE ONLY THESE SEMANTIC MACROS!
(Single pages are FORBIDDEN from writing `#set page/par/text`, negative `#v(-...)`, or raw ad-hoc box styles!)

1. Page Master Slots (place at the very top of your page output, NEVER inside body flow):
   - `#header-slot[#page-header([Header Title], folio: [213], is_odd: IS_ODD_PAGE)]` (omit `folio:` if folio is in footer!)
   - `#footer-slot[#page-footer([25], is_odd: IS_ODD_PAGE)]` (omit `#footer-slot` if folio is in header!)

2. Book-Wide Locked Hierarchy Levels (identical typography across ALL pages):
   - `#h1[Chapter / Major Title]` — Level-1 opener heading (e.g. `结语`, `习题答案与提示`)
   - `#h2[Section / Subheading]` — Level-2 subheading (e.g. `直和`, `向量空间的商`, `习 题 1–7`)
   - `#theorem-box(title: [1.39 子空间的和...])[Body of theorem/definition...]` — Bordered theorem/definition box
   - `#theorem-inline[定理 3（收敛数列的保号性） 如果 ...]` — Unboxed theorem/corollary paragraph (styled per book spec)
   - `#example-block[...]` — Example block (automatically applies book-wide top/bottom rules & spacing; pass `top-rule: false` or `bottom-rule: false` ONLY when a single example has no separator rule on the scan!)
   - `#lead[证明]` / `#lead[证]` / `#lead[解]` / `#lead[注意]` / `#lead[1.41 例]` / `#lead[例 3]` — Locked bold/Heiti lead-in
   - `#qed` — Flush-right QED marker (auto-styled solid/hollow per book spec!)
   - `#quote-box[...]` — Bordered secondary-font callout / courtroom quote / remark box
   - `#exercise-block[...]` — Numbered exercise list container (locked book-wide exercise font size & leading!)
   - `#uwave[子数列]` — Pure-vector baseline wavy underline
   - `#fn[Footnote text...]` — Inline footnote (auto-styled `①②③` or `123` per book spec!). Place `#fn[...]` INLINE at the exact sentence where the marker appears, REPLACING the literal `①`–`⑧` (NEVER keep both `①` and `#fn[...]`, NEVER dump all `#fn[...]` at the end of the page, and NEVER repeat `①` inside `#fn[...]`)!

3. Mixed Text-Figure & Wrap-Around Primitives (1:1 Expressive Power with InDesign / LaTeX):
   - Rectangular Sidebar / Callout Wrap-Around (when text flows BESIDE a box and then wraps FULL-WIDTH BELOW it):
     `#wrap-box(side: left, width: 38%, note: [Sidebar box text...], beside: [ONLY the 5-6 lines that sit beside the sidebar box...], below: [Remaining lines of the same proof/paragraph that return to FULL PAGE WIDTH directly beneath the sidebar box!])`
     * CRITICAL: Inspect the scan carefully to split `beside:` vs `below:` at the EXACT word where the scan returns to full page width! Do NOT leave `below:` empty if text wraps beneath the sidebar on the scan!
   - Side-by-Side Text + Prebuilt Pure-Vector Figure (e.g. Example 3.80 equations on left, diagram on right):
     `#side-figure(side: right, width: 32%, fig: "assets/fig-p0085-02.pdf")[Put ALL equations and prose lines that sit beside the figure in the scan inside this block!]`
   - Centered Standalone Figure:
     `#block-figure(fig: "assets/fig-p0300-01.pdf", width: 55%, caption: [图 6-17])`
   - Page Footer Argument Rule: pass ONLY the bare page number to `#page-footer([25], is_odd: IS_ODD_PAGE)` — NEVER include `·` dots (the theme adds `· 25 ·` automatically when `decoration == "dots"`!).
   - 2-Column Sub-Items (e.g. `(1) arctan x ~ x;` and `(2) sec x - 1 ~ x^2/2.`):
     `#two-col[(1) ...][(2) ...]`
   - Unindented continuation paragraph (immediately after a display equation or wrap-box):
     `#noindent[的形式，其中每个 $u_j$ 属于 $U_j$．...]`

4. Typst 0.15 Math Essentials (ZERO syntax errors!):
   - Inline math `$...$`, display math `$ ... $` (spaces inside `$`). ALWAYS wrap EVERY formula (including `frac(...)`, `sec x - 1 ~ frac(x^2, 2)`, `arctan x ~ x`) inside `$...$`!
   - Fractions `frac(a, b)`, roots `sqrt(x)`, dots `dots.c` / `dots`, circled plus `plus.o`, angle brackets `chevron.l u, v chevron.r`, norms `|| u ||`, calligraphy `cal(L)`.
   - Conjugate overbar: ALWAYS `overline(lambda)` (NEVER `bar(lambda)` — `bar(...)` prints `|λ|`!).
   - Set membership: ALWAYS put spaces around `in`: `$0 in U_1$` (NEVER `$0inU_1$`).
   - Limits & inequalities: `limits(lim)_(n -> infinity)`, `⩽`, `⩾`, `dif x` (NEVER `diff`).
   - Matrices: `mat(delim: "(", gap: #0.6em, 2, 0, 0; 0, 1, -1; 0, 1, 1)` (semicolon separates rows, comma separates columns).
   - Piecewise: `cases(x^2 "," & x >= 0, -x "," & x < 0)`.
   - Escape leading list markers when NOT making a Typst list: `1\\. `, `\\*`, `\\<`.
   - NEVER put Chinese fullwidth commas `，` inside macro parentheses `(...)` — use ASCII `,` for macro arguments!
"""


def _font_role_var(role: FontRole) -> str:
    return {
        "body": "FONT_BODY",
        "heading": "FONT_HEADING",
        "secondary": "FONT_SECONDARY",
        "fangsong": "FONT_FANGSONG",
        "mono": "FONT_MONO",
    }.get(role, "FONT_BODY")


def _detect_circled_footnotes(program: BookProgram) -> bool:
    hits = 0
    for pg in program.content.get("pages", []):
        for ln in pg.get("lines", []) or []:
            if re.search(r"[①②③④⑤⑥⑦⑧⑨⑩]", str(ln.get("text", ""))):
                hits += 1
    return hits >= 2


def compile_book_theme_typst(
    spec: BookHierarchySpec,
    palette: BookTypstPalette,
    template: BookTemplate,
    program: BookProgram,
    inferred_fonts: InferredFontPalette | None = None,
) -> str:
    """Deterministically compile `BookHierarchySpec` into a locked, bug-free Typst 0.15 `book_theme.typ`."""
    body_pt = round(template.body_size_pt, 2)
    raw_pitch = round(template.body_leading_pt, 2)
    base_lead = max(2.2, round((raw_pitch - 0.85 * body_pt) * max(0.72, min(1.35, spec.body_leading_scale)), 2))
    par_spacing = round(max(base_lead, base_lead + max(0.0, spec.paragraph_gap_em) * body_pt), 2)
    pw = round(template.trim_width_bp, 2)
    ph = round(template.trim_height_bp, 2)

    lat_primary = (
        palette.latin_sans_family
        if (inferred_fonts is not None and inferred_fonts.primary_latin_role == "sans")
        else palette.latin_family
    )
    body_cjk = inferred_fonts.body_cjk_family if inferred_fonts is not None else palette.songti_family
    head_cjk = inferred_fonts.heading_cjk_family if inferred_fonts is not None else palette.heiti_family
    sec_cjk = inferred_fonts.secondary_cjk_family if inferred_fonts is not None else palette.kaiti_family
    fang_cjk = inferred_fonts.fangsong_family if inferred_fonts is not None else palette.fangsong_family
    body_wt = palette.body_weight or "regular"
    justify_str = "true" if spec.body_justify else "false"

    # Header rule rendering logic
    hdr = spec.header
    hdr_fvar = _font_role_var(hdr.font_role)
    if hdr.rule_style == "full_below":
        hdr_body = (
            "  stack(dir: ttb, spacing: 3.5pt, content_line, line(length: 100%, stroke: 0.5pt + black))"
        )
    elif hdr.rule_style == "double_below":
        hdr_body = (
            "  stack(dir: ttb, spacing: 2.5pt, content_line, line(length: 100%, stroke: 0.8pt + black), "
            "line(length: 100%, stroke: 0.4pt + black))"
        )
    elif hdr.rule_style == "flanking_short":
        hdr_body = (
            "  if is_odd {\n"
            "    grid(columns: (1fr, auto, 34pt), column-gutter: 5pt, align: horizon,\n"
            "      line(length: 100%, stroke: 0.45pt + luma(90)), title, line(length: 100%, stroke: 0.45pt + luma(90)))\n"
            "  } else {\n"
            "    grid(columns: (34pt, auto, 1fr), column-gutter: 5pt, align: horizon,\n"
            "      line(length: 100%, stroke: 0.45pt + luma(90)), title, line(length: 100%, stroke: 0.45pt + luma(90)))\n"
            "  }"
        )
    else:
        hdr_body = "  content_line"

    def _align_expr(al: str) -> str:
        if al == "split":
            return (
                "if folio != none { grid(columns: (1fr, auto), align: horizon, title, folio) } else { align(left)[#title] }"
            )
        if al == "left":
            return "align(left)[#if folio != none { [#folio #h(1.0em) #title] } else { title }]"
        if al == "center":
            return "align(center)[#title]"
        return "align(right)[#if folio != none { [#title #h(1.0em) #folio] } else { title }]"

    odd_hdr_expr = _align_expr(hdr.odd_align)
    even_hdr_expr = _align_expr(hdr.even_align)

    ftr = spec.footer
    ftr_txt = '[· #num ·]' if ftr.decoration == "dots" else '[#num]'

    tb = spec.theorem_box
    tb_fill = f"luma({tb.fill_luma})" if tb.fill_luma < 252 else "none"
    tb_wt = '"bold"' if tb.title_bold else '"regular"'

    ti = spec.theorem_inline
    ti_wt = '"bold"' if ti.whole_bold else '"regular"'

    ex = spec.example_block
    ex_wt = '"bold"' if ex.lead_bold else '"regular"'
    ex_top = "true" if ex.has_top_rule else "false"
    ex_bot = "true" if ex.has_bottom_rule else "false"

    pr = spec.proof_block
    pr_wt = '"bold"' if pr.lead_bold else '"regular"'
    if pr.qed_style == "solid_square":
        qed_def = "#let qed = [#h(1fr)#box(width: 4.2pt, height: 4.2pt, fill: black)]"
    elif pr.qed_style == "hollow_square":
        qed_def = "#let qed = [#h(1fr)#box(width: 4.5pt, height: 4.5pt, stroke: 0.6pt + black)]"
    else:
        qed_def = "#let qed = []"

    sb = spec.sidebar_wrap
    sb_fill = f"luma({sb.fill_luma})" if sb.fill_luma < 252 else "none"
    sb_shadow = max(sb.stroke_pt, sb.shadow_pt)

    qb = spec.quote_box
    qb_fill = f"luma({qb.fill_luma})" if qb.fill_luma < 252 else "none"

    fn = spec.footnote
    fn_num = '"①"' if fn.marker_style == "circled" else '"1"'

    h1 = spec.h1
    h2 = spec.h2
    h1_wt = '"bold"' if h1.bold else '"regular"'
    h2_wt = '"bold"' if h2.bold else '"regular"'

    exl = spec.exercise_block
    exl_lead = max(2.0, round(base_lead * exl.leading_scale, 2))

    lines = [
        "// =============================================================================",
        "// BookRecon v14 LOCKED Global Book Hierarchy Theme (`book_theme.typ`)",
        "// Compiled deterministically from `BookHierarchySpec` — identical across ALL pages!",
        "// =============================================================================",
        f'#let FONT_BODY = ("{lat_primary}", "{body_cjk}", "FZShuSong-Z01", "Songti SC")',
        f'#let FONT_HEADING = ("{palette.latin_sans_family}", "{head_cjk}", "{lat_primary}", "Heiti SC")',
        f'#let FONT_SECONDARY = ("{lat_primary}", "{sec_cjk}", "Kaiti SC")',
        f'#let FONT_FANGSONG = ("{lat_primary}", "{fang_cjk}", "STFangsong")',
        f'#let FONT_MONO = "{palette.latin_mono_family}"',
        f'#let FONT_MATH = "{palette.math_family}"',
        f"#let PAGE_W = {pw:.2f}pt",
        f"#let PAGE_H = {ph:.2f}pt",
        f"#let BODY_SIZE = {body_pt:.2f}pt",
        f"#let BODY_LEADING = {base_lead:.2f}pt",
        f"#let PAR_SPACING = {par_spacing:.2f}pt",
        "#let IS_ODD_PAGE = true",
        "",
        f'#set text(font: FONT_BODY, size: BODY_SIZE, weight: "{body_wt}", lang: "zh", region: "cn", cjk-latin-spacing: auto)',
        f"#set par(leading: BODY_LEADING, spacing: PAR_SPACING, justify: {justify_str}, first-line-indent: (amount: {spec.body_indent_em:.2f}em, all: true))",
        "#show math.equation: set text(font: FONT_MATH)",
        "#show math.equation.where(block: true): set block(above: 0.65em, below: 0.65em)",
        "#set math.cases(gap: 0.16em)",
        f"#set footnote(numbering: {fn_num})",
        f"#set footnote.entry(indent: {fn.indent_em:.2f}em, gap: 0.42em, separator: line(length: {fn.separator_pct:.0f}%, stroke: 0.5pt))",
        f"#show footnote.entry: set text(font: {_font_role_var(fn.font_role)}, size: {fn.size_pt:.2f}pt)",
        "",
        "// --- Page Master: Running Header & Footer (Odd/Even Mirrored) ---",
        "#let page-header(title, folio: none, is_odd: true) = {",
        "  set par(first-line-indent: 0pt)",
        f"  set text(font: {hdr_fvar}, size: {hdr.size_pt:.2f}pt)",
        f"  let content_line = if is_odd {{ {odd_hdr_expr} }} else {{ {even_hdr_expr} }}",
        hdr_body,
        "}",
        "",
        "#let page-footer(num, is_odd: true) = {",
        "  set par(first-line-indent: 0pt)",
        f"  set text(font: FONT_BODY, size: {ftr.size_pt:.2f}pt)",
        f"  if is_odd {{ align({ftr.odd_align}){ftr_txt} }} else {{ align({ftr.even_align}){ftr_txt} }}",
        "}",
        "",
        "// --- Book-Wide Locked Hierarchy Macros ---",
        "#let h1(body) = {",
        f"  v({h1.space_above_em:.2f}em)",
        "  set par(first-line-indent: 0pt)",
        f"  align({h1.align})[#text(font: {_font_role_var(h1.font_role)}, weight: {h1_wt}, size: {h1.size_pt:.2f}pt, tracking: {h1.tracking_em:.2f}em)[#body]]",
        f"  v({h1.space_below_em:.2f}em)",
        "}",
        "",
        "#let h2(body) = {",
        f"  v({h2.space_above_em:.2f}em)",
        "  set par(first-line-indent: 0pt)",
        f"  align({h2.align})[#text(font: {_font_role_var(h2.font_role)}, weight: {h2_wt}, size: {h2.size_pt:.2f}pt, tracking: {h2.tracking_em:.2f}em)[#body]]",
        f"  v({h2.space_below_em:.2f}em)",
        "}",
        "",
        "#let lead(body) = text(font: "
        + f"{_font_role_var(pr.lead_font_role)}, weight: {pr_wt}"
        + ")[#body]",
        qed_def,
        "",
        "#let noindent(body) = { par(first-line-indent: 0pt)[#body] }",
        "",
        "#let theorem-box(title: none, body) = {",
        f"  v({tb.space_v_em:.2f}em)",
        f"  block(width: 100%, stroke: {tb.stroke_pt:.2f}pt + black, fill: {tb_fill}, radius: {tb.radius_pt:.2f}pt, inset: (x: {tb.inset_x_pt:.1f}pt, y: {tb.inset_y_pt:.1f}pt), breakable: false)[",
        "    #set par(first-line-indent: 0pt)",
        f"    #if title != none {{ [#text(font: {_font_role_var(tb.title_font_role)}, weight: {tb_wt})[#title]#v(0.28em)] }}",
        "    #body",
        "  ]",
        f"  v({tb.space_v_em:.2f}em)",
        "}",
        "",
        "#let theorem-inline(body) = {",
        f"  v({ti.space_above_em:.2f}em)",
        f"  text(font: {_font_role_var(ti.font_role)}, weight: {ti_wt})[#body]",
        f"  v({ti.space_below_em:.2f}em)",
        "}",
        "",
        f"#let example-block(top-rule: {ex_top}, bottom-rule: {ex_bot}, body) = {{",
        f"  v({ex.space_v_em:.2f}em)",
        f"  if top-rule {{ line(length: 100%, stroke: {ex.rule_pt:.2f}pt + black); v(0.35em) }}",
        "  block(width: 100%, breakable: true)[#set par(first-line-indent: 0pt); #body]",
        f"  if bottom-rule {{ v(0.35em); line(length: 100%, stroke: {ex.rule_pt:.2f}pt + black) }}",
        f"  v({ex.space_v_em:.2f}em)",
        "}",
        "",
        "#let quote-box(body) = {",
        "  v(0.35em)",
        f"  block(width: 100%, stroke: {qb.stroke_pt:.2f}pt + black, fill: {qb_fill}, inset: {qb.inset_pt:.1f}pt, breakable: false)[",
        f"    #set text(font: {_font_role_var(qb.font_role)}, size: {qb.size_pt:.2f}pt)",
        "    #set par(first-line-indent: 0pt)",
        "    #body",
        "  ]",
        "  v(0.35em)",
        "}",
        "",
        "#let exercise-block(body) = {",
        f"  set text(font: {_font_role_var(exl.font_role)}, size: {exl.size_pt:.2f}pt)",
        f"  show math.equation: set text(font: FONT_MATH, size: {exl.size_pt:.2f}pt)",
        f"  set par(first-line-indent: 0pt, leading: {exl_lead:.2f}pt, spacing: {max(exl_lead, round(exl.spacing_em * exl.size_pt, 2)):.2f}pt)",
        "  body",
        "}",
        "",
        "// --- 1:1 Mixed Text-Figure & Rectangular Wrap-Around Primitives ---",
        f"#let wrap-box(side: left, width: {sb.default_width_pct:.0f}%, note: [], beside: [], below: none) = {{",
        "  let card = block(",
        "    width: 100%,",
        f"    stroke: (top: {sb.stroke_pt:.2f}pt + black, left: {sb.stroke_pt:.2f}pt + black, right: {sb_shadow:.2f}pt + black, bottom: {sb_shadow:.2f}pt + black),",
        f"    fill: {sb_fill},",
        "    inset: (x: 7.5pt, y: 6.5pt),",
        "  )[",
        f"    #set text(font: {_font_role_var(sb.font_role)}, size: {sb.size_pt:.2f}pt)",
        "    #set par(first-line-indent: 0pt, justify: true)",
        "    #note",
        "  ]",
        "  let prose = [#set par(first-line-indent: 0pt, justify: true); #beside]",
        "  if side == left {",
        "    grid(columns: (width, 1fr), column-gutter: 12pt, align: top, card, prose)",
        "  } else {",
        "    grid(columns: (1fr, width), column-gutter: 12pt, align: top, prose, card)",
        "  }",
        "  if below != none {",
        "    v(0.15em)",
        "    par(first-line-indent: 0pt)[#below]",
        "  }",
        "}",
        "",
        "#let side-figure(side: right, width: 38%, fig: none, caption: none, body) = {",
        "  let img_blk = block(width: 100%)[",
        "    #set par(first-line-indent: 0pt)",
        "    #if fig != none { align(center)[#image(fig, width: 100%)] }",
        "    #if caption != none { v(0.2em); align(center)[#text(size: 8.8pt)[#caption]] }",
        "  ]",
        "  let txt_blk = [#set par(first-line-indent: 0pt, justify: true); #body]",
        "  if side == right {",
        "    grid(columns: (1fr, width), column-gutter: 12pt, align: horizon, txt_blk, img_blk)",
        "  } else {",
        "    grid(columns: (width, 1fr), column-gutter: 12pt, align: horizon, img_blk, txt_blk)",
        "  }",
        "}",
        "",
        "#let block-figure(fig: none, width: 60%, caption: none) = {",
        "  v(0.4em)",
        "  align(center)[",
        "    #set par(first-line-indent: 0pt)",
        "    #if fig != none { image(fig, width: width) }",
        "    #if caption != none { v(0.25em); text(size: 9.0pt)[#caption] }",
        "  ]",
        "  v(0.4em)",
        "}",
        "",
        "#let two-col(left_item, right_item) = {",
        "  grid(columns: (1fr, 1fr), column-gutter: 12pt, [#set par(first-line-indent: 0pt); #left_item], [#set par(first-line-indent: 0pt); #right_item])",
        "}",
        "",
        "#let fn(body) = footnote(body)",
        "",
        "#let uwave(body) = context {",
        "  let m = measure(body)",
        "  let w = m.width",
        "  let amp = 0.85pt",
        "  let period = 4.5pt",
        "  let n = calc.max(2, int(calc.round(w / period)))",
        "  let step = w / n",
        "  box(width: w)[#set par(first-line-indent: 0pt);#body#place(bottom + left, dx: 0pt, dy: 2.3pt, curve(",
        "    stroke: 0.55pt + black,",
        "    curve.move((0pt, 0pt)),",
        "    ..for i in range(n) {",
        "      let x0 = i * step",
        "      let xm = (i + 0.5) * step",
        "      let x1 = (i + 1.0) * step",
        "      (",
        "        curve.quad((x0 + step * 0.25, -amp * 1.4), (xm, 0pt)),",
        "        curve.quad((xm + step * 0.25, amp * 1.4), (x1, 0pt)),",
        "      )",
        "    },",
        "  ))]",
        "}",
        "",
        "// Suppress unused-variable warning in Typst if `ex_wt` referenced later",
        f"#let _EX_LEAD_WT = {ex_wt}",
        "",
    ]
    return "\n".join(lines)


def _fix_math_and_bare_frac(src: str) -> str:
    """Fix VLM Typst math slips strictly (LaTeX escapes inside `$...$`, `bar(lambda)`, `0inU_1`, bare `frac(...)`)."""
    latex_to_typst_tokens = (
        (r"\\varepsilon\b", "epsilon"),
        (r"\\epsilon\b", "epsilon"),
        (r"\\leqslant\b", "⩽"),
        (r"\\geqslant\b", "⩾"),
        (r"\\leq\b", "<="),
        (r"\\geq\b", ">="),
        (r"\\cdots\b", "dots.c"),
        (r"\\ldots\b", "dots"),
        (r"\\dots\b", "dots"),
        (r"\\infty\b", "infinity"),
        (r"\\forall\b", "forall"),
        (r"\\exists\b", "exists"),
        (r"\\rightarrow\b", "->"),
        (r"\\to\b", "->"),
        (r"\\cdot\b", "dot.c"),
        (r"\\times\b", "times"),
        (r"\\oplus\b", "plus.o"),
        (r"\\sim\b", "tilde"),
        (r"\\in\b", " in "),
        (r"\\notin\b", " in.not "),
        (r"\\alpha\b", "alpha"),
        (r"\\beta\b", "beta"),
        (r"\\gamma\b", "gamma"),
        (r"\\delta\b", "delta"),
        (r"\\lambda\b", "lambda"),
        (r"\\theta\b", "theta"),
        (r"\\sigma\b", "sigma"),
        (r"\\omega\b", "omega"),
        (r"\\pi\b", "pi"),
    )

    def _clean_math(m: re.Match[str]) -> str:
        inner = m.group(0)
        for pat, rep in latex_to_typst_tokens:
            inner = re.sub(pat, rep, inner)
        # Recover common stripped-escape typos like `arepsilon` (from `\v` eaten) or `ots` (from `\d` eaten)
        inner = re.sub(r"\barepsilon\b", "epsilon", inner)
        inner = re.sub(r"\bots\b", "dots", inner)
        inner = re.sub(r"\bbar\s*\(\s*([A-Za-z\\]+)\s*\)", r"overline(\1)", inner)
        # Handle `0inU_1`, `0in U_1`, `0 inU_1`, `xinV`
        inner = re.sub(r"(?<![A-Za-z])([0-9A-Za-z])\s*in([A-Z])", r"\1 in \2", inner)
        inner = re.sub(r"(?<![A-Za-z])([0-9A-Za-z])in\s+([A-Z])", r"\1 in \2", inner)
        inner = re.sub(r'"in"', " in ", inner)
        return inner

    s = re.sub(r"\$[^$]+\$", _clean_math, src)

    # Wrap accidental bare `frac(a, b)` outside `$...$` in `$...$`
    parts = re.split(r"(\$[^$]+\$)", s)
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        if "frac(" in seg:
            seg = re.sub(r"(?<![A-Za-z0-9#])frac\(([^()]+,\s*[^()]+)\)", r"$frac(\1)$", seg)
            parts[idx] = seg
    return "".join(parts)


def enforce_page_hierarchy_constraints(
    src: str,
    *,
    period_char: str | None = None,
) -> tuple[str, int, str | None]:
    """Hard-enforce Book-Wide Style Constraints on a single page's Typst body!

    Returns `(cleaned_typst, style_violations_stripped, fatal_error)`.
    """
    s = _strip_code_fence(src)
    if not s:
        return "", 0, "Empty Typst output"
    for bad in (r"#\s*read\b", r"#\s*include\b", r"#\s*import\b", r"#\s*sys\b", r"#\s*plugin\b"):
        if re.search(bad, s):
            return "", 0, f"Forbidden directive matching {bad}"

    violations = 0

    # 1. Strip any page-level overrides of `#set page/par/text` or `#pagebreak`
    cleaned_lines: list[str] = []
    for ln in s.splitlines():
        st = ln.strip()
        if st.startswith(("#set page(", "#set par(", "#set text(", "#pagebreak(")):
            violations += 1
            continue
        # Strip negative `#v(-...)` spacing reward-hacking!
        if re.fullmatch(r"#?v\s*\(\s*-[^)]+\)", st):
            violations += 1
            continue
        cleaned_lines.append(ln)
    s = "\n".join(cleaned_lines)

    # Strip inline negative `#v(-...)`
    s, n_neg = re.subn(r"#v\s*\(\s*-[^)]+\)", "", s)
    violations += n_neg

    # Clamp `spacing: 0pt` if any slipped into a `#grid`/`#par` call
    s, n_sp0 = re.subn(r"(\bspacing\s*:\s*)0(?:pt|em)?(?=\s*[,)])", r"\1BODY_LEADING", s)
    violations += n_sp0

    # 2. Repair accidental Chinese fullwidth punctuation inside macro parens `(...)`
    def _fix_code_args(m: re.Match[str]) -> str:
        inner = m.group(2)
        if "[" in inner or '"' in inner:
            return m.group(0)
        fixed = inner.replace("，", ",").replace("：", ":").replace("；", ";")
        return f"{m.group(1)}({fixed})"

    s = re.sub(r"(#?[A-Za-z][A-Za-z0-9_-]*)\(([^()\[\]\"]{1,240})\)", _fix_code_args, s)
    # Also fix fullwidth comma directly between a `[...]` content arg and a named keyword arg (e.g. `[Title]， is_odd:`)
    s = re.sub(r"(\])\s*，(?=\s*[A-Za-z_][A-Za-z0-9_-]*\s*:)", r"\1,", s)

    # 3. Convert LaTeX math delimiters and fix Typst math slips
    s = re.sub(r"\\\((.+?)\\\)", r"$\1$", s)
    s = re.sub(r"\\\[(.+?)\\\]", r"$ \1 $", s, flags=re.DOTALL)
    s = _fix_math_and_bare_frac(s)

    # 3B. Strip accidental decorative dots inside `#page-footer([· 55 ·], ...)` and duplicate markers inside `#fn[① ...]`
    s = re.sub(r"(#page-footer\s*\(\s*\[)\s*[·•\-\s]*([0-9A-Za-z]+)[·•\-\s]*(\])", r"\1\2\3", s)
    s = re.sub(r"(#fn\s*\[\s*)[①②③④⑤⑥⑦⑧⑨⑩]\s*", r"\1", s)

    # 4. Enforce locked book-wide period glyph (`．` vs `。`) on prose lines
    if period_char in ("。", "．"):
        p_lines: list[str] = []
        for ln in s.splitlines():
            st = ln.strip()
            if st.startswith(("//", "#let ", "#set ", "#show ")):
                p_lines.append(ln)
            else:
                p_lines.append(normalize_text_period_style(ln, period_char))
        s = "\n".join(p_lines)

    return s.strip(), violations, None


def _page_setup_block(
    pw: float,
    ph: float,
    m_l: float,
    m_r: float,
    m_top: float,
    m_bot: float,
    *,
    is_odd: bool,
    header_content: str | None,
    footer_content: str | None,
    header_ascent: float,
    footer_descent: float,
    micro_scale: float = 1.0,
    text_scale: float = 1.0,
) -> str:
    odd_s = "true" if is_odd else "false"
    hdr_arg = f"header: [{header_content}], " if header_content else "header: none, "
    ftr_arg = f"footer: [{footer_content}], " if footer_content else "footer: none, "
    fit_lines = ""
    if micro_scale < 0.995:
        fit_lines += f"#set par(leading: BODY_LEADING * {micro_scale:.3f}, spacing: PAR_SPACING * {micro_scale:.3f})\n"
    if text_scale < 0.995:
        fit_lines += f"#set text(size: BODY_SIZE * {text_scale:.3f})\n"
    return (
        f"#let IS_ODD_PAGE = {odd_s}\n"
        f"#set page(width: {pw:.2f}pt, height: {ph:.2f}pt, "
        f"margin: (left: {m_l:.2f}pt, right: {m_r:.2f}pt, top: {m_top:.2f}pt, bottom: {m_bot:.2f}pt), "
        f"header-ascent: {header_ascent:.2f}pt, footer-descent: {footer_descent:.2f}pt, "
        f"{hdr_arg}{ftr_arg})\n"
        f"{fit_lines}"
    )


def infer_book_hierarchy_spec(
    program: BookProgram,
    scan_grays: dict[int, np.ndarray],
    template: BookTemplate,
    inferred_fonts: InferredFontPalette,
    vlm_config: VLMConfig,
    trace_file: Path,
) -> BookHierarchySpec:
    """Stage 1: Cross-Page Global VLM Book Hierarchy Inversion -> Locked `BookHierarchySpec`."""
    period_style, period_char, period_votes = infer_book_period_style(program, scan_grays)
    has_circled_fn = _detect_circled_footnotes(program)

    default_spec = BookHierarchySpec(
        period_style=period_style,
        period_char=period_char,  # type: ignore[arg-type]
        bold_vector_style=inferred_fonts.math_bold_vector_style,  # type: ignore[arg-type]
        footnote=FootnoteSpec(marker_style="circled" if has_circled_fn else "arabic"),
    )

    sheet = _build_contact_sheet(scan_grays, max_pages=4)
    hf_sheet = _build_header_footer_zoom_sheet(scan_grays, max_pages=4)
    if sheet is None or not vlm_is_configured(vlm_config):
        return default_spec

    imgs = [sheet] + ([hf_sheet] if hf_sheet is not None else [])
    prompt = (
        "You are a Master Book Designer & Typographic Architect.\n"
        "Inspect Image 1 (sampled pages across the WHOLE BOOK) and Image 2 (high-res TOP/BOTTOM header & footer zoom strips).\n"
        "Your ONLY job is to infer the BOOK-WIDE LOCKED HIERARCHY & STYLE CONTRACT so EVERY page in the book obeys the EXACT SAME rules!\n\n"
        f"Measured Objective Facts (DO NOT contradict):\n"
        f"- Body size: {template.body_size_pt:.1f}pt, pitch: {template.body_leading_pt:.1f}pt\n"
        f"- Period topology (2D verified {period_votes}): `{period_style}` (`{period_char}`)\n"
        f"- Footnote markers detected: `{'circled (①②③)' if has_circled_fn else 'arabic (123)'}`\n"
        f"- Math bold vectors: `{inferred_fonts.math_bold_vector_style}`\n\n"
        "Carefully observe ALL pages jointly and return ONLY ONE strict JSON object with these exact fields:\n"
        "{\n"
        '  "book_genre": "<concise genre>",\n'
        '  "body_indent_em": 2.0,\n'
        '  "body_justify": true,\n'
        '  "body_leading_scale": 1.0,\n'
        '  "paragraph_gap_em": 0.0,\n'
        '  "header": {\n'
        '    "present": true,\n'
        '    "has_folio": false,\n'
        '    "odd_align": "left|center|right|split",\n'
        '    "even_align": "left|center|right|split",\n'
        '    "rule_style": "none|full_below|flanking_short|double_below",\n'
        '    "font_role": "body|heading",\n'
        '    "size_pt": 9.0\n'
        "  },\n"
        '  "footer": {\n'
        '    "present": false,\n'
        '    "odd_align": "left|center|right",\n'
        '    "even_align": "left|center|right",\n'
        '    "decoration": "plain|dots",\n'
        '    "size_pt": 9.0\n'
        "  },\n"
        '  "h1": {"font_role": "heading", "bold": true, "size_pt": 14.0, "align": "center|left", "space_above_em": 1.2, "space_below_em": 0.8, "tracking_em": 0.2},\n'
        '  "h2": {"font_role": "heading", "bold": true, "size_pt": 11.5, "align": "left|center", "space_above_em": 0.85, "space_below_em": 0.4, "tracking_em": 0.0},\n'
        '  "theorem_box": {"stroke_pt": 0.65, "fill_luma": 255, "radius_pt": 0.0, "inset_x_pt": 9.5, "inset_y_pt": 7.5, "title_font_role": "heading", "title_bold": true, "space_v_em": 0.45},\n'
        '  "theorem_inline": {"whole_bold": true, "font_role": "heading", "space_above_em": 0.45, "space_below_em": 0.35},\n'
        '  "example_block": {"has_top_rule": false, "has_bottom_rule": false, "rule_pt": 0.5, "lead_font_role": "heading", "lead_bold": true, "space_v_em": 0.45},\n'
        '  "proof_block": {"lead_font_role": "heading", "lead_bold": true, "qed_style": "solid_square|hollow_square|none"},\n'
        '  "sidebar_wrap": {"stroke_pt": 0.65, "shadow_pt": 4.2, "fill_luma": 255, "font_role": "body", "size_pt": 8.8, "default_width_pct": 38.0},\n'
        '  "quote_box": {"stroke_pt": 0.65, "fill_luma": 255, "font_role": "secondary", "size_pt": 9.5, "inset_pt": 9.0},\n'
        '  "exercise_block": {"font_role": "body", "size_pt": 9.2, "leading_scale": 0.92, "spacing_em": 0.45},\n'
        '  "footnote": {"separator_pct": 30.0, "font_role": "body", "size_pt": 8.2, "indent_em": 2.0, "marker_style": "circled|arabic"},\n'
        '  "notes": "<1-2 concise sentences summarizing key cross-page layout patterns>"\n'
        "}\n"
        "IMPORTANT: Inspect odd vs even page headers/footers VERY CAREFULLY on Image 2!\n"
        "- Look at whether page numbers sit in the HEADER (`has_folio: true, footer.present: false`) or BOTTOM FOOTER (`footer.present: true`, e.g. `· 25 ·` -> `decoration: dots`, or `045` -> `decoration: plain`), and which side (left vs right) on ODD vs EVEN pages!\n"
        "- Look at whether example blocks (`1.41 例`, `9.18 例`) have thin full-width horizontal rules above and below (`has_top_rule: true, has_bottom_rule: true`).\n"
        "- Look at whether proof ends have a SOLID black square (`solid_square`), hollow square, or none.\n"
        "- Look at whether sidebar boxes have thick right/bottom drop-shadows (`shadow_pt: 4.2`)."
    )
    raw = call_mllm_vision(prompt, imgs, vlm_config, max_tokens=1600, temperature=0.0)
    if not raw:
        return default_spec
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return default_spec
    try:
        data = json.loads(m.group(0))
        # Always enforce objectively measured period topology, circled footnotes, and bold vector style!
        data["period_style"] = period_style
        data["period_char"] = period_char
        data["bold_vector_style"] = inferred_fonts.math_bold_vector_style
        if isinstance(data.get("footnote"), dict):
            data["footnote"]["marker_style"] = "circled" if has_circled_fn else data["footnote"].get("marker_style", "arabic")
        spec = BookHierarchySpec.model_validate(data)
        _append_trace(
            trace_file,
            {
                "stage": "hierarchy_spec_inferred",
                "genre": spec.book_genre,
                "header": spec.header.model_dump(),
                "footer": spec.footer.model_dump(),
                "qed": spec.proof_block.qed_style,
                "example_rules": (spec.example_block.has_top_rule, spec.example_block.has_bottom_rule),
                "period": spec.period_char,
                "footnote_marker": spec.footnote.marker_style,
            },
        )
        return spec
    except Exception as exc:  # noqa: BLE001
        _append_trace(trace_file, {"stage": "hierarchy_spec_parse_fallback", "error": str(exc)[:300]})
        return default_spec


def _build_clean_side_by_side(scan_gray: np.ndarray, ren_gray: np.ndarray, target_h: int = 1240) -> np.ndarray:
    """Build a CLEAN 2-panel `[ORIGINAL SCAN | CURRENT RENDER]` image (ZERO Red/Blue pixel soup!)."""
    rh, rw = ren_gray.shape[:2]
    sc_rs = cv2.resize(scan_gray, (rw, rh), interpolation=cv2.INTER_AREA)
    scale = min(1.0, target_h / max(rh, 1))
    nh, nw = max(260, round(rh * scale)), max(180, round(rw * scale))
    sc_b = cv2.cvtColor(cv2.resize(sc_rs, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    rn_b = cv2.cvtColor(cv2.resize(ren_gray, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    sep = np.full((nh, 8, 3), 205, dtype=np.uint8)
    body = np.hstack([sc_b, sep, rn_b])
    hdr = np.full((26, body.shape[1], 3), 238, dtype=np.uint8)
    cv2.putText(hdr, "LEFT: ORIGINAL SCAN (GROUND TRUTH)", (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(hdr, "RIGHT: CURRENT SEMANTIC TYPST RENDER", (nw + 20, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (25, 25, 25), 1, cv2.LINE_AA)
    return np.vstack([hdr, body])


def _verify_page_structural(
    pdf_path: Path,
    page_number: int,
    ref_cjk: str,
    ref_lines: list[str],
    ref_formulas: list[str],
    expected_figures: list[str],
    composed_typst: str,
    actual_pages: int,
    image_xobjects: int,
    violations_stripped: int,
) -> RelationalPageTelemetry:
    """Objective non-pixel structural & content verifier (recall, overflow, collisions, figure & formula presence)."""
    from ..bench.strict_eval import _count_char_overlap_collisions

    with pdfplumber.open(pdf_path) as pdf:
        ext_all = "\n".join(pg.extract_text() or "" for pg in pdf.pages)
        collisions = sum(_count_char_overlap_collisions(pg.chars or []) for pg in pdf.pages)

    ext_cjk_stream = "".join(_RE_CJK.findall(ext_all))
    ext_compact = re.sub(r"\s+", "", ext_all)
    literal_dollars = ext_all.count("$")
    bare_math_leaks = len(re.findall(r"\b(?:quad|qquad|frac\(|overline\(|limits\(|plus\.o)\b", ext_all))

    # CJK & bigram recall
    if ref_cjk:
        rc, ec = _cjk_bigrams(ref_cjk), _cjk_bigrams(ext_cjk_stream)
        bigram_recall = round(sum(min(v, ec[k]) for k, v in rc.items()) / max(sum(rc.values()), 1), 4)
        c_ref = {ch: ref_cjk.count(ch) for ch in set(ref_cjk)}
        cjk_recall = round(sum(min(v, ext_cjk_stream.count(ch)) for ch, v in c_ref.items()) / max(len(ref_cjk), 1), 4)
    else:
        cjk_recall = bigram_recall = 1.0

    missing_lines: list[str] = []
    ref_num_tags: list[str] = []
    ext_bg = _cjk_bigrams(ext_cjk_stream)
    for rl in ref_lines:
        ref_num_tags.extend(_RE_NUM_TAG.findall(rl))
        rl_cjk = "".join(_RE_CJK.findall(rl))
        if len(rl_cjk) >= 4:
            rl_bg = _cjk_bigrams(rl_cjk)
            hit_bg = sum(min(cnt, ext_bg[bg]) for bg, cnt in rl_bg.items())
            if (hit_bg / max(sum(rl_bg.values()), 1)) < 0.55 and rl_cjk[:6] not in ext_cjk_stream:
                missing_lines.append(rl[:95])
        else:
            toks = _RE_NUM_TAG.findall(rl)
            if toks and all(t not in ext_compact for t in toks):
                missing_lines.append(rl[:95])

    num_token_recall = (
        round(sum(1 for t in ref_num_tags if t in ext_compact) / len(ref_num_tags), 4)
        if ref_num_tags
        else 1.0
    )

    missing_formulas: list[str] = []
    formula_recall = 1.0
    if ref_formulas:
        disp_blocks = re.findall(r"\$\s+[^$]+?\s+\$", composed_typst)
        all_math = re.findall(r"\$[^$]+\$", composed_typst)
        if len(ref_formulas) >= 2 and len(all_math) < max(1, len(ref_formulas) - 1):
            formula_recall = round(min(1.0, len(all_math) / max(len(ref_formulas), 1)), 4)
            missing_formulas = [rf[:95] for rf in ref_formulas[:5]]
        elif len(ref_formulas) >= 2 and len(disp_blocks) == 0 and any(len(rf) >= 18 for rf in ref_formulas):
            formula_recall = 0.75
            missing_formulas = [rf[:95] for rf in ref_formulas[:4]]

    missing_figures = [f for f in expected_figures if f not in composed_typst]
    figure_recall = (
        round((len(expected_figures) - len(missing_figures)) / len(expected_figures), 4)
        if expected_figures
        else 1.0
    )

    return RelationalPageTelemetry(
        page_number=page_number,
        compiled=True,
        page_count=actual_pages,
        image_xobjects=image_xobjects,
        char_overlap_collisions=collisions,
        cjk_recall=cjk_recall,
        bigram_recall=bigram_recall,
        num_token_recall=num_token_recall,
        formula_recall=formula_recall,
        figure_recall=figure_recall,
        bare_math_leaks=bare_math_leaks,
        literal_dollar_leaks=literal_dollars,
        style_violations_stripped=violations_stripped,
        missing_lines=missing_lines[:8],
        missing_formulas=missing_formulas[:5],
        missing_figures=missing_figures,
    )


def _structural_score(tel: RelationalPageTelemetry) -> float:
    """Pure structural/content/relational quality score (NO pixel-overlap reward hacking!)."""
    if not tel.compiled:
        return -1e6
    sc = 0.0
    sc -= 200.0 * max(0, tel.page_count - 1)
    sc -= 80.0 * len(tel.missing_figures)
    sc -= 25.0 * tel.bare_math_leaks
    sc -= 25.0 * tel.literal_dollar_leaks
    sc -= 8.0 * tel.char_overlap_collisions
    sc -= 12.0 * len(tel.missing_lines)
    sc -= 15.0 * len(tel.missing_formulas)
    sc -= 3.0 * tel.qa_defects_found
    sc += 60.0 * tel.cjk_recall
    sc += 40.0 * tel.bigram_recall
    sc += 25.0 * tel.formula_recall
    sc += 20.0 * tel.figure_recall
    return sc


def _calibrate_global_hierarchy_across_pages(
    spec: BookHierarchySpec,
    page_panels: list[tuple[int, np.ndarray]],
    vlm_config: VLMConfig,
    trace_file: Path,
) -> BookHierarchySpec:
    """Tier A Global Calibration: inspect clean `[Scan | Render]` across pages -> tune ONLY book-wide `BookHierarchySpec`!"""
    if not page_panels or not vlm_is_configured(vlm_config):
        return spec

    # Stack up to 3 clean `[Scan | Render]` comparisons vertically (compact width)
    strips: list[np.ndarray] = []
    target_w = 1100
    for pnum, panel in page_panels[:3]:
        ph_i, pw_i = panel.shape[:2]
        sc = target_w / max(pw_i, 1)
        rs = cv2.resize(panel, (target_w, max(200, round(ph_i * sc))), interpolation=cv2.INTER_AREA)
        bar = np.full((24, target_w, 3), 220, dtype=np.uint8)
        cv2.putText(bar, f"BOOK GLOBAL AUDIT — PDF Page {pnum}", (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 140), 1, cv2.LINE_AA)
        strips.extend([bar, rs])
    sheet = np.vstack(strips)

    prompt = (
        "You are performing a BOOK-WIDE GLOBAL STYLE CALIBRATION across multiple rendered pages of the SAME book.\n"
        "Each panel shows LEFT = Original Scan, RIGHT = Current Render.\n"
        "DO NOT comment on single-page typos here! Look ONLY for SYSTEMATIC book-wide layout mismatches across pages:\n"
        "1. Running header or bottom footer/folio left/right alignment on odd vs even pages, or rule style (`none|full_below|flanking_short|double_below`).\n"
        "2. Systematic vertical tightness/looseness across ALL pages (`body_leading_scale` in `[0.84, 1.20]`).\n"
        "3. Book-wide example top/bottom rules (`example_block.has_top_rule`, `has_bottom_rule`) and heading alignment (`h1.align`, `h2.align`).\n"
        "(Do NOT weaken bold theorem titles or flip a solid QED square to hollow based on downscaled pages!)\n\n"
        f"Current `BookHierarchySpec`:\n```json\n{spec.model_dump_json(indent=2)}\n```\n\n"
        "Return ONLY a JSON object with keys to update (or `{}` if book-wide styling already matches cleanly!). "
        "You may include ONLY top-level keys from `body_leading_scale`, `header`, `footer`, `example_block`, `h1`, `h2`."
    )
    raw = call_mllm_vision(prompt, [sheet], vlm_config, max_tokens=1000, temperature=0.0)
    if not raw:
        return spec
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return spec
    try:
        patch = json.loads(m.group(0))
        if not isinstance(patch, dict) or not patch:
            return spec
        cur = spec.model_dump()
        allowed = {
            "body_leading_scale",
            "header",
            "footer",
            "example_block",
            "h1",
            "h2",
        }
        changed: dict[str, Any] = {}
        for k, v in patch.items():
            if k not in allowed or v is None:
                continue
            if k == "body_leading_scale":
                fv = max(0.82, min(1.25, float(v)))
                cur[k] = fv
                changed[k] = fv
            elif isinstance(v, dict) and isinstance(cur.get(k), dict):
                cur[k].update({sk: sv for sk, sv in v.items() if sv is not None})
                changed[k] = v
        if not changed:
            return spec
        new_spec = BookHierarchySpec.model_validate(cur)
        _append_trace(trace_file, {"stage": "global_theme_calibrated", "changes": changed})
        return new_spec
    except Exception as exc:  # noqa: BLE001
        _append_trace(trace_file, {"stage": "global_theme_calibration_skip", "error": str(exc)[:250]})
        return spec


def run_hierarchical_vlm_harness(
    program: BookProgram,
    template: BookTemplate,
    scan_grays: dict[int, np.ndarray],
    output_dir: str | Path,
    *,
    vlm_config: VLMConfig,
    max_rounds: int = 3,
    ppi: float = 144.0,
) -> HierarchicalVLMResult:
    """Execute the BookRecon v14 Global Book-Hierarchy Constrained VLM Engine end-to-end (ZERO Red/Blue Diff!)."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    asset_dir = out / "assets"
    asset_dir.mkdir(exist_ok=True)
    trace_file = out / "trace.jsonl"
    if trace_file.exists():
        trace_file.unlink()

    # Stage 0: Multi-Script Font Catalog + S4/Visual Font Arbitration
    base_palette = build_typst_palette(template)
    s4_hint: dict[str, Any] = {
        "family": base_palette.songti_family,
        "tracking_em": float(program.spec.styles["body"].tracking_em) if "body" in program.spec.styles else 0.0,
    }
    inferred_fonts, catalog = infer_book_font_palette_mllm(
        program,
        scan_grays,
        out,
        vlm_config=vlm_config,
        s4_hint=s4_hint,
    )
    palette = _merge_inferred_fonts_into_palette(base_palette, inferred_fonts, catalog)
    (out / "font_palette.json").write_text(inferred_fonts.model_dump_json(indent=2), encoding="utf-8")

    # Stage 1: Cross-Page Global Book Hierarchy Inversion -> Locked `BookHierarchySpec` + `book_theme.typ`
    spec = infer_book_hierarchy_spec(program, scan_grays, template, inferred_fonts, vlm_config, trace_file)
    spec_path = out / "hierarchy_spec.json"
    spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    theme_typ = compile_book_theme_typst(spec, palette, template, program, inferred_fonts=inferred_fonts)
    theme_path = out / "book_theme.typ"
    theme_path.write_text(theme_typ, encoding="utf-8")

    pw_def = float(template.trim_width_bp)
    ph_def = float(template.trim_height_bp)

    bold_vec_hint = (
        "Use solid bold upright math letters (`bold(upright(R))`, `bold(upright(F))`, `bold(upright(C))`) — NOT blackboard `RR`/`CC`."
        if spec.bold_vector_style == "bold_upright"
        else "Use blackboard double-struck math letters (`RR`, `CC`, `NN`, `ZZ`) where shown in the scan."
    )
    period_hint = (
        f"Book Period Convention (2D verified): ALWAYS use `{spec.period_char}` for Chinese sentence-ending periods "
        "(keep decimal points like `3.14` intact)."
    )

    # Prepare per-page state so we can run Round 1 -> Tier-A Global Calibration -> Round 2..N Relational Spatial QA!
    page_states: list[dict[str, Any]] = []
    for prog_page in program.content.get("pages", []):
        pnum = int(prog_page["page_number"])
        scan_g = scan_grays.get(pnum)
        if scan_g is None:
            continue
        pw = float(prog_page.get("width_bp", pw_def))
        ph = float(prog_page.get("height_bp", ph_def))
        m_l, m_r = _measure_page_horizontal_margins(prog_page, program, template, pw, pnum)
        m_top, m_bot, hdr_asc, ftr_desc = _measure_page_vertical_bands(prog_page, template, ph)
        is_odd = _detect_printed_parity(prog_page, pnum, ph)
        body_h = max(120.0, ph - m_top - m_bot)

        manifest_txt, ref_cjk, ref_lines = _build_page_reference_manifest(prog_page, palette, asset_dir, body_h)
        ref_formulas = [
            str(ln.get("text", "")).strip()
            for ln in (prog_page.get("lines", []) or [])
            if len(str(ln.get("text", "")).strip()) >= 6
            and (
                ln.get("is_formula")
                or len(re.findall(r"(?:\\frac|\\lim|\\int|\\sum|=|->|~|β|α|λ|≤|≥|⩽|⩾|\$)", str(ln.get("text", "")))) >= 2
            )
        ]
        # Collect staged pure-vector figure relative paths expected on this page
        expected_figs = re.findall(r'"(assets/[^"]+\.(?:pdf|png))"', manifest_txt)

        p_work = out / f"_work_p{pnum:04d}"
        p_work.mkdir(exist_ok=True)
        if (p_work / "assets").exists():
            shutil.rmtree(p_work / "assets")
        if any(asset_dir.iterdir()):
            shutil.copytree(asset_dir, p_work / "assets")

        # Clean high-res scan (NO noisy coordinate ruler!)
        sh_i, sw_i = scan_g.shape[:2]
        sc_img = min(1.0, 1480.0 / max(sh_i, 1))
        scan_clean_bgr = cv2.cvtColor(
            cv2.resize(scan_g, (max(200, round(sw_i * sc_img)), max(280, round(sh_i * sc_img))), interpolation=cv2.INTER_AREA),
            cv2.COLOR_GRAY2BGR,
        )
        page_states.append(
            {
                "pnum": pnum,
                "scan_g": scan_g,
                "scan_clean_bgr": scan_clean_bgr,
                "pw": pw,
                "ph": ph,
                "m_l": m_l,
                "m_r": m_r,
                "m_top": m_top,
                "m_bot": m_bot,
                "hdr_asc": hdr_asc,
                "ftr_desc": ftr_desc,
                "is_odd": is_odd,
                "manifest_txt": manifest_txt,
                "ref_cjk": ref_cjk,
                "ref_lines": ref_lines,
                "ref_formulas": ref_formulas,
                "expected_figs": expected_figs,
                "p_work": p_work,
                "best_body": None,
                "best_setup": None,
                "best_tel": None,
                "best_score": -1e9,
                "best_panel": None,
                "cur_body": None,
                "cur_tel": None,
                "cur_panel": None,
            }
        )

    def _compile_page_candidate(
        st: dict[str, Any],
        cand_raw: str,
        cur_theme_typ: str,
        rnd: int,
        allow_micro_fit: bool = False,
    ) -> tuple[str | None, str | None, TypstCompileResult | None, int]:
        cand_body, violations, s_err = enforce_page_hierarchy_constraints(cand_raw, period_char=spec.period_char)
        if s_err or not cand_body:
            _append_trace(trace_file, {"stage": "page_rejected", "page": st["pnum"], "round": rnd, "error": s_err})
            return None, None, None, violations

        for c_try in range(3):
            hdr_c, ftr_c, clean_body = _split_page_slots(cand_body)
            setup = _page_setup_block(
                st["pw"],
                st["ph"],
                st["m_l"],
                st["m_r"],
                st["m_top"],
                st["m_bot"],
                is_odd=st["is_odd"],
                header_content=hdr_c,
                footer_content=ftr_c,
                header_ascent=st["hdr_asc"],
                footer_descent=st["ftr_desc"],
            )
            full_doc = cur_theme_typ + "\n" + setup + "\n" + clean_body + "\n"
            try:
                res = compile_book_typst(full_doc, palette, st["p_work"], ppi=ppi)
                if res.page_count > 1 and allow_micro_fit:
                    for m_sc, t_sc in ((0.93, 1.0), (0.87, 1.0), (0.80, 1.0), (0.80, 0.96), (0.75, 0.93), (0.70, 0.90)):
                        setup_f = _page_setup_block(
                            st["pw"],
                            st["ph"],
                            st["m_l"],
                            st["m_r"],
                            st["m_top"],
                            st["m_bot"],
                            is_odd=st["is_odd"],
                            header_content=hdr_c,
                            footer_content=ftr_c,
                            header_ascent=st["hdr_asc"],
                            footer_descent=st["ftr_desc"],
                            micro_scale=m_sc,
                            text_scale=t_sc,
                        )
                        try:
                            res_f = compile_book_typst(cur_theme_typ + "\n" + setup_f + "\n" + clean_body + "\n", palette, st["p_work"], ppi=ppi)
                            if res_f.page_count == 1:
                                res = res_f
                                setup = setup_f
                                _append_trace(trace_file, {"stage": "micro_leading_fit", "page": st["pnum"], "scale": m_sc, "text_scale": t_sc})
                                break
                        except Exception:  # noqa: BLE001, S112
                            continue
                return cand_body, setup, res, violations
            except Exception as exc:  # noqa: BLE001
                err_msg = str(exc)[:500]
                _append_trace(trace_file, {"stage": "compile_error", "page": st["pnum"], "round": rnd, "try": c_try + 1, "error": err_msg})
                if c_try == 2:
                    return None, None, None, violations
                fix_p = (
                    f"Your constrained Typst 0.15 page code for PDF page {st['pnum']} failed to compile:\n```\n{err_msg}\n```\n\n"
                    f"Code:\n```typst\n{cand_body}\n```\n\n"
                    f"{_THEME_API_DOC}\n\n"
                    "Fix ONLY the Typst syntax error cleanly while preserving all text, math, figures, and hierarchy calls. "
                    "Return ONLY the fixed ```typst ... ``` block."
                )
                fixed = call_mllm_vision(fix_p, [], vlm_config, max_tokens=4096, temperature=0.0)
                if not fixed:
                    return None, None, None, violations
                cand_body, v_fix, s_err = enforce_page_hierarchy_constraints(fixed, period_char=spec.period_char)
                violations += v_fix
                if s_err or not cand_body:
                    return None, None, None, violations
        return None, None, None, violations

    def _evaluate_and_update_state(
        st: dict[str, Any],
        cand_body: str,
        setup: str,
        comp_res: TypstCompileResult,
        violations: int,
        rnd: int,
        qa_defects: int = 0,
    ) -> None:
        ren_g = cv2.imread(comp_res.page_images[0], cv2.IMREAD_GRAYSCALE)
        if ren_g is None:
            return
        tel = _verify_page_structural(
            Path(comp_res.pdf_path),
            st["pnum"],
            st["ref_cjk"],
            st["ref_lines"],
            st["ref_formulas"],
            st["expected_figs"],
            cand_body,
            comp_res.page_count,
            comp_res.total_image_xobjects,
            violations,
        )
        tel.rounds_executed = rnd
        tel.qa_defects_found = qa_defects
        panel = _build_clean_side_by_side(st["scan_g"], ren_g)
        sc = _structural_score(tel)
        st["cur_body"] = cand_body
        st["cur_tel"] = tel
        st["cur_panel"] = panel
        _append_trace(
            trace_file,
            {
                "stage": "page_verified",
                "page": st["pnum"],
                "round": rnd,
                "pages": tel.page_count,
                "cjk_recall": tel.cjk_recall,
                "formula_recall": tel.formula_recall,
                "figure_recall": tel.figure_recall,
                "collisions": tel.char_overlap_collisions,
                "bare_math": tel.bare_math_leaks,
                "violations_stripped": tel.style_violations_stripped,
                "score": round(sc, 2),
            },
        )
        if sc > st["best_score"]:
            st["best_score"] = sc
            st["best_body"] = cand_body
            st["best_setup"] = setup
            st["best_tel"] = tel
            st["best_panel"] = panel

    # === ROUND 1: Constrained Semantic & Spatial Composition across ALL pages ===
    for st in page_states:
        fig_note = (
            f"REQUIRED VECTOR FIGURE ASSETS ON THIS PAGE (MUST place with `#side-figure` or `#block-figure` matching exact relative position on scan!): {st['expected_figs']}\n"
            if st["expected_figs"]
            else ""
        )
        prompt_r1 = (
            f"You are a Master Book Typesetter reconstructing PDF page {st['pnum']} "
            f"(printed parity: {'ODD' if st['is_odd'] else 'EVEN'}) under a LOCKED BOOK HIERARCHY CONTRACT.\n"
            "Inspect the clean ORIGINAL SCAN image carefully.\n"
            "Your job is NOT to invent fonts/margins/spacing — all typography is ALREADY LOCKED in `book_theme.typ`!\n"
            "Your job is strictly THREE things:\n"
            "  A. Classify EVERY block into its exact book-wide hierarchy macro (`#h1`, `#h2`, `#theorem-box`, `#theorem-inline`, `#example-block`, `#lead`, `#quote-box`, `#exercise-block`, `#qed`, `#fn`, `#uwave`).\n"
            "  B. Determine EXACT RELATIVE SPATIAL TOPOLOGY: where every figure, table, or sidebar box sits relative to text (use `#wrap-box(side: ..., width: ..., note: [...], beside: [...], below: [...])` with the EXACT wrap-back word in `below:`, and `#side-figure(side: ..., width: ..., fig: \"assets/...\")[...]` aligned beside its exact equations/prose!).\n"
            "  C. Transcribe 100% of text, formulas, matrices, subscripts, and footnotes accurately (fix OCR typos you see in the scan!).\n\n"
            f"Book Spec Summary: header={spec.header.model_dump()}, footer={spec.footer.model_dump()}, "
            f"qed={spec.proof_block.qed_style}, example_rules=({spec.example_block.has_top_rule}, {spec.example_block.has_bottom_rule}).\n"
            f"{bold_vec_hint}\n{period_hint}\n{fig_note}\n"
            f"{_THEME_API_DOC}\n\n"
            f"{st['manifest_txt']}\n\n"
            "Return ONLY the clean constrained Typst body (starting with `#header-slot[...]` / `#footer-slot[...]`) inside a ```typst ... ``` block."
        )
        raw = call_mllm_vision(prompt_r1, [st["scan_clean_bgr"]], vlm_config, max_tokens=4096, temperature=0.0)
        if not raw:
            continue
        cb, setup, cres, viol = _compile_page_candidate(st, raw, theme_typ, rnd=1, allow_micro_fit=False)
        if cb and setup and cres and cres.page_images:
            _evaluate_and_update_state(st, cb, setup, cres, viol, rnd=1)

    # === TIER A: Cross-Page Global Book Theme Calibration (ONCE for entire book — NO Red/Blue Diff!) ===
    r1_panels = [(st["pnum"], st["cur_panel"]) for st in page_states if st["cur_panel"] is not None]
    if max_rounds >= 2 and r1_panels:
        new_spec = _calibrate_global_hierarchy_across_pages(spec, r1_panels, vlm_config, trace_file)
        if new_spec.model_dump() != spec.model_dump():
            spec = new_spec
            spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
            theme_typ = compile_book_theme_typst(spec, palette, template, program, inferred_fonts=inferred_fonts)
            theme_path.write_text(theme_typ, encoding="utf-8")
            # Re-compile all Round 1 pages under the updated global theme so EVERY page stays 100% uniform!
            for st in page_states:
                if st["cur_body"]:
                    cb, setup, cres, viol = _compile_page_candidate(st, st["cur_body"], theme_typ, rnd=1, allow_micro_fit=False)
                    if cb and setup and cres and cres.page_images:
                        _evaluate_and_update_state(st, cb, setup, cres, viol, rnd=1)

    # === TIER B (Rounds 2..N): Per-Page Relational & Spatial Visual QA (ZERO Red/Blue Diff!) ===
    for rnd in range(2, max(1, max_rounds) + 1):
        is_final = rnd == max(1, max_rounds)
        for st in page_states:
            if st["cur_body"] is None or st["cur_panel"] is None or st["cur_tel"] is None:
                continue
            tel: RelationalPageTelemetry = st["cur_tel"]

            # Build objective non-pixel structural checklist (ZERO pixel-drift pt instructions!)
            hard_issues: list[str] = []
            if tel.page_count > 1:
                hard_issues.append(
                    f"OVERFLOW: page spilled onto {tel.page_count} pages! Remove redundant blank lines or unnecessary nested blocks so content fits cleanly on 1 page (NEVER add negative #v!)."
                )
            if tel.missing_figures:
                hard_issues.append(
                    f"MISSING VECTOR FIGURE(S): {tel.missing_figures} MUST be embedded using `#side-figure(...)` or `#block-figure(...)` matching its exact relative side & width on the scan!"
                )
            if tel.char_overlap_collisions > 0:
                hard_issues.append(
                    f"PHYSICAL OVERLAP: {tel.char_overlap_collisions} glyph overlap collision(s) detected — separate crowded/colliding blocks cleanly."
                )
            if tel.bare_math_leaks > 0 or tel.literal_dollar_leaks > 0:
                hard_issues.append(
                    f"MATH SYNTAX LEAK (bare_math={tel.bare_math_leaks}, literal_dollar={tel.literal_dollar_leaks}): wrap ALL math expressions (`frac(...)`, `sec x - 1 ~ ...`, `overline(...)`) inside `$...$`!"
                )
            if tel.missing_formulas or tel.formula_recall < 0.85:
                mf_s = "; ".join(tel.missing_formulas) if tel.missing_formulas else "(check all display/proof equations in scan)"
                hard_issues.append(f"DROPPED FORMULAS: restore EVERY missing equation from scan: {mf_s}")
            if tel.missing_lines or tel.cjk_recall < 0.96 or tel.bigram_recall < 0.93:
                ml_s = "; ".join(tel.missing_lines) if tel.missing_lines else "(compare against scan)"
                hard_issues.append(f"MISSING TEXT (cjk_recall={tel.cjk_recall:.3f}): restore dropped lines: {ml_s}")

            qa_prompt = (
                f"RELATIONAL & SPATIAL VISUAL QA — Round {rnd} for PDF page {st['pnum']}.\n"
                "Inspect the attached CLEAN side-by-side comparison: LEFT = Original Scan, RIGHT = Your Current Render.\n"
                "DO NOT try to micro-hack spacing! Check strictly these 4 RELATIONAL & STRUCTURAL QUESTIONS:\n"
                "  1. WHERE EVERY WORD SITS (Wrap & Column Boundaries): If there is a sidebar box (`#wrap-box`), check if continuation text wraps back to FULL WIDTH beneath the box in the scan — if so, split the exact full-width lines into `below: [...]`! For footnotes (`#fn[...]`), check that each `#fn[...]` is placed INLINE right where the marker belongs (replacing literal `①`–`⑧`, NEVER dumped at the bottom!).\n"
                "  2. RELATIVE POSITION OF EVERY FIGURE/BOX/TABLE: Is every diagram (`#side-figure` / `#block-figure`) on the exact same side, right relative width % (e.g. `30%`–`36%` if it currently looks too tall/large!), with ALL adjacent prose/equation lines from the scan placed INSIDE `#side-figure[...]`? Are theorem boxes, example separator rules, and header/folio aligned identically to the scan?\n"
                "  3. HIERARCHY CONSISTENCY: Does every theorem, subheading, bold lead-in (`证明`/`证`/`解`/`例 N`/`注意`), quote box, wavy underline (`#uwave`), and exercise use the right locked `book_theme.typ` macro?\n"
                "  4. CONTENT & MATH ACCURACY: Any typo, broken subscript/exponent, missing proof equation, missing `$` around `frac(...)`, or `0inU_1` missing space?\n\n"
                + (
                    "MANDATORY MECHANICAL FIXES:\n" + "\n".join(f"  - {x}" for x in hard_issues) + "\n\n"
                    if hard_issues
                    else "Mechanical checks: 0 overflow, 0 missing figures, high recall. Focus purely on visual relational & hierarchy polish!\n\n"
                )
                + f"Your Current Constrained Typst Body:\n```typst\n{st['cur_body']}\n```\n\n"
                f"{_THEME_API_DOC}\n\n"
                "First write 2-4 concise bullet lines listing the EXACT spatial/hierarchy/content defects you spot (or `NO DEFECTS`), "
                "then output the COMPLETE improved Typst body inside a ```typst ... ``` block."
            )
            raw_qa = call_mllm_vision(qa_prompt, [st["cur_panel"]], vlm_config, max_tokens=4096, temperature=0.0)
            if not raw_qa:
                continue
            # Count defect bullets before code fence for telemetry
            pre_fence = raw_qa.split("```")[0]
            qa_def_cnt = 0 if "NO DEFECTS" in pre_fence.upper() else len(re.findall(r"(?m)^\s*[-*•\d]+[.)]?\s+", pre_fence))
            cb, setup, cres, viol = _compile_page_candidate(
                st,
                raw_qa,
                theme_typ,
                rnd=rnd,
                allow_micro_fit=is_final,
            )
            if cb and setup and cres and cres.page_images:
                _evaluate_and_update_state(st, cb, setup, cres, viol, rnd=rnd, qa_defects=qa_def_cnt)
            elif is_final and st["cur_tel"].page_count > 1:
                # Last-resort gentle book-leading micro-fit on existing body to prevent page spill
                cb_f, setup_f, cres_f, viol_f = _compile_page_candidate(
                    st, st["cur_body"], theme_typ, rnd=rnd, allow_micro_fit=True
                )
                if cb_f and setup_f and cres_f and cres_f.page_images:
                    _evaluate_and_update_state(st, cb_f, setup_f, cres_f, viol_f, rnd=rnd, qa_defects=qa_def_cnt)

    # === FINAL ASSEMBLY: Single Book PDF under ONE Locked `book_theme.typ` ===
    book_parts: list[str] = [theme_typ, "\n// === Constrained Semantic Pages (BookRecon v14) ===\n"]
    compare_images: list[str] = []
    page_tels: list[RelationalPageTelemetry] = []

    for idx, st in enumerate(page_states):
        if st["best_body"] is None or st["best_setup"] is None or st["best_tel"] is None:
            continue
        if idx > 0:
            book_parts.append("\n#pagebreak(weak: true)\n")
        _hdr, _ftr, clean_b = _split_page_slots(st["best_body"])
        book_parts.append(f"// --- PDF Page {st['pnum']} ---\n" + st["best_setup"] + "\n" + clean_b + "\n")
        page_tels.append(st["best_tel"])
        if st["best_panel"] is not None:
            cmp_p = out / f"compare-p{st['pnum']:04d}.png"
            cv2.imwrite(str(cmp_p), st["best_panel"])
            compare_images.append(str(cmp_p))

    book_typ_path = out / "book.typ"
    book_typ_path.write_text("\n".join(book_parts), encoding="utf-8")
    final_compile = compile_book_typst(book_typ_path.read_text(encoding="utf-8"), palette, out, ppi=ppi)

    n_ok = max(len(page_tels), 1)
    result = HierarchicalVLMResult(
        book_typ_path=str(book_typ_path),
        book_pdf_path=str(final_compile.pdf_path),
        hierarchy_spec_path=str(spec_path),
        theme_typ_path=str(theme_path),
        trace_path=str(trace_file),
        report_path=str(out / "hierarchy_report.json"),
        pages=final_compile.page_count,
        overflow_pages=sum(1 for t in page_tels if t.page_count > 1),
        total_image_xobjects=final_compile.total_image_xobjects,
        total_collisions=sum(t.char_overlap_collisions for t in page_tels),
        mean_cjk_recall=round(sum(t.cjk_recall for t in page_tels) / n_ok, 4),
        total_style_violations_stripped=sum(t.style_violations_stripped for t in page_tels),
        compare_images=compare_images,
        page_telemetry=page_tels,
    )
    (out / "hierarchy_report.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    _append_trace(
        trace_file,
        {
            "stage": "done",
            "pages": result.pages,
            "overflow_pages": result.overflow_pages,
            "mean_cjk_recall": result.mean_cjk_recall,
            "total_collisions": result.total_collisions,
            "violations_stripped": result.total_style_violations_stripped,
            "ts": round(time.time(), 3),
        },
    )
    return result
