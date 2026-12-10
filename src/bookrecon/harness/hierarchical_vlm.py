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
from ..glyphs.font_catalog import (
    InferredFontPalette,
    discover_multiscript_catalog,
    infer_book_font_palette_mllm,
)
from ..program import BookProgram
from ..spec.book_census import (
    WholeBookCensus,
    build_whole_book_detail_crops,
    build_whole_book_visual_boards,
    probe_exemplar_period_style,
    render_whole_book_exemplars,
    scan_whole_book_census,
)
from ..spec.template import BookTemplate
from ..typst_engine.compiler import TypstCompileResult, compile_book_typst
from ..typst_engine.palette import BookTypstPalette, build_typst_palette
from ..vlm_client import call_mllm_vision, vlm_is_configured
from .page_metrology import (
    _RE_CJK,
    _RE_NUM_TAG,
    _analyze_book_rule_geometry,
    _append_trace,
    _build_contact_sheet,
    _build_header_footer_zoom_sheet,
    _build_page_reference_manifest,
    _cjk_bigrams,
    _infer_book_printed_parities,
    _merge_inferred_fonts_into_palette,
    _split_page_slots,
    _strip_code_fence,
)
from .table_builder import emit_complex_table_typst, extract_complex_table_from_scan

FontRole = Literal["body", "heading", "secondary", "fangsong", "mono"]
AlignRole = Literal["left", "center", "right"]


class PageGeometrySpec(BaseModel):
    """Book-wide locked master page geometry (applied identically across EVERY page, mirrored for odd/even)."""

    margin_inner_pt: float = 52.0  # gutter/binding side: LEFT on printed ODD, RIGHT on printed EVEN
    margin_outer_pt: float = 48.0  # fore-edge side: RIGHT on printed ODD, LEFT on printed EVEN
    margin_top_pt: float = 64.0
    margin_bottom_pt: float = 56.0
    header_ascent_pt: float = 18.0
    footer_descent_pt: float = 16.0


class HeaderMasterSpec(BaseModel):
    present: bool = True
    has_folio: bool = False
    odd_align: Literal["left", "center", "right", "split"] = "right"
    even_align: Literal["left", "center", "right", "split"] = "left"
    rule_style: Literal["none", "full_below", "flanking_short", "double_below", "box_frame"] = "none"
    font_role: FontRole = "body"
    size_pt: float = 8.0


class FooterMasterSpec(BaseModel):
    present: bool = False
    odd_align: AlignRole = "right"
    even_align: AlignRole = "left"
    decoration: Literal["plain", "dots", "dashes", "brackets"] = "plain"
    size_pt: float = 9.0


class HeadingLevelSpec(BaseModel):
    font_role: FontRole = "heading"
    bold: bool = True
    size_pt: float = 13.0
    align: AlignRole = "left"
    indent_em: float = 0.0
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
    indent_em: float = 2.0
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


class IndentQuoteSpec(BaseModel):
    """Unbordered indented secondary-font blockquote (standard in humanities/history/social monographs)."""

    font_role: FontRole = "secondary"
    size_pt: float = 9.8
    left_indent_em: float = 2.0
    right_indent_em: float = 0.0
    first_line_indent_em: float = 2.0
    space_v_em: float = 0.45


class CalloutBoxSpec(BaseModel):
    """Shaded / accent-bar callout or algorithm/code box (modern textbooks & journals)."""

    fill_luma: int = 246
    stroke_pt: float = 0.5
    accent_left_pt: float = 0.0
    radius_pt: float = 0.0
    font_role: FontRole = "body"
    size_pt: float = 9.2
    inset_x_pt: float = 9.0
    inset_y_pt: float = 6.5


class TableBlockSpec(BaseModel):
    """Locked book-wide table, caption, and source-note styling."""

    font_role: FontRole = "body"
    size_pt: float = 8.4
    caption_font_role: FontRole = "heading"
    caption_size_pt: float = 9.0
    note_font_role: FontRole = "body"
    note_size_pt: float = 8.0
    note_align: AlignRole = "left"
    note_indent_em: float = 2.0
    space_v_em: float = 0.50


class ExerciseBlockSpec(BaseModel):
    font_role: FontRole = "body"
    size_pt: float = 9.2
    indent_em: float = 2.0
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
    ineq_style: Literal["slanted", "flat"] = "flat"
    bold_vector_style: Literal["bold_upright", "blackboard"] = "bold_upright"
    figure_caption_font_role: FontRole = "heading"
    figure_caption_bold: bool = False
    page_geometry: PageGeometrySpec = Field(default_factory=PageGeometrySpec)
    header: HeaderMasterSpec = Field(default_factory=HeaderMasterSpec)
    footer: FooterMasterSpec = Field(default_factory=FooterMasterSpec)
    h1: HeadingLevelSpec = Field(
        default_factory=lambda: HeadingLevelSpec(size_pt=14.0, align="center", space_above_em=1.2, space_below_em=0.8)
    )
    h2: HeadingLevelSpec = Field(
        default_factory=lambda: HeadingLevelSpec(size_pt=11.5, align="left", space_above_em=0.85, space_below_em=0.4)
    )
    h3: HeadingLevelSpec = Field(
        default_factory=lambda: HeadingLevelSpec(size_pt=10.5, align="left", space_above_em=0.6, space_below_em=0.3)
    )
    theorem_box: TheoremBoxSpec = Field(default_factory=TheoremBoxSpec)
    theorem_inline: TheoremInlineSpec = Field(default_factory=TheoremInlineSpec)
    example_block: ExampleBlockSpec = Field(default_factory=ExampleBlockSpec)
    proof_block: ProofBlockSpec = Field(default_factory=ProofBlockSpec)
    sidebar_wrap: SidebarWrapSpec = Field(default_factory=SidebarWrapSpec)
    quote_box: QuoteBoxSpec = Field(default_factory=QuoteBoxSpec)
    indent_quote: IndentQuoteSpec = Field(default_factory=IndentQuoteSpec)
    callout_box: CalloutBoxSpec = Field(default_factory=CalloutBoxSpec)
    table_block: TableBlockSpec = Field(default_factory=TableBlockSpec)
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
    whole_book_census_path: str | None = None
    whole_book_pages_scanned: int = 0
    whole_book_total_pages: int = 0
    spec_cache_hit: bool = False
    tables_subinspected: int = 0


_THEME_API_DOC = """\
LOCKED BOOK THEME API (`book_theme.typ`) — USE ONLY THESE SEMANTIC MACROS!
(Single pages are FORBIDDEN from writing top-level `#set page/par/text`, negative `#v(-...)`, or ad-hoc box styles!)

1. Page Master Slots (place at the very top of your page output, NEVER inside body flow):
   - `#header-slot[#page-header([Header Title], folio: [213], is_odd: IS_ODD_PAGE)]` (omit `folio:` if folio is in footer; omit `#header-slot` on headerless chapter openers!)
   - `#footer-slot[#page-footer([25], is_odd: IS_ODD_PAGE)]` (pass ONLY the bare page number — NEVER include `·` or `-` decorations!)

2. Book-Wide Locked Hierarchy Levels (identical typography across ALL pages — ALWAYS match CENTER vs FLUSH-LEFT vs 2em-INDENT to the scan!):
   - `#h1[Chapter / Major Opener Title]` (supports optional `align: center | left`, e.g. `#h1(align: center)[第七章 微分方程]`)
   - `#h2[Section / Subheading]` (uses book-wide locked align & indent, e.g. 2em-indented `三、平面曲线的弧长`; pass `align: center` whenever a specific section/exercise title is CENTERED on the scan, e.g. `#h2(align: center)[习 题 6-2]`!)
   - `#h3[Subsection / Exercise Group]` (supports optional `align: center | left`, e.g. `#h3[（一）任务的逐级扩大]`)
   - `#center-line[...]` / `#right-line[...]` — Centered or flush-right standalone line (e.g. centered subtitle/caption note, flush-right date/signature)
   - `#theorem-box(title: [1.39 子空间的和...])[Body of theorem/definition...]` — Bordered theorem/definition box
   - `#theorem-inline[定理 4（...） 如果 ...]` — Unboxed theorem/corollary paragraph (ONLY if the scan visibly prints a literal `*` before the title, escape it as `\\*`; NEVER invent `*`!)
   - `#example-block[...]` — Example block (automatically applies book-wide top/bottom rules; pass `top-rule: false` or `bottom-rule: false` ONLY when a specific example lacks that rule on the scan!)
   - `#lead[证明]` / `#lead[证]` / `#lead[解]` / `#lead[注意]` / `#lead[1.41 例]` / `#lead[例 3]` — Locked bold/Heiti lead-in
   - `#qed` — Flush-right QED marker (auto-styled solid/hollow per book spec!)
   - `#indent-quote[...]` — Unbordered left-indented SECONDARY-FONT (Kaiti/Fangsong) blockquote ONLY for `[QUOTE-CONT]` / `[QUOTE-NEW-PAR]` archival/literary quotes! NEVER use `#indent-quote` for normal prose or math exercise sub-items `(1)(2)(3)` (write math sub-items as normal paragraphs inside `#exercise-block`!)
   - `#quote-box[...]` — Bordered secondary-font callout/quotation box (use ONLY when a visible border box surrounds the quote!)
   - `#callout-box(title: [算法 1])[...]` — Shaded / accent-bar callout, tip, abstract, or algorithm/code box
   - `#table-block(caption: [表 1-1 ...], note: [资料来源：...])[#table(...)]` — Locked book-wide table container (reuse prebuilt `#table-block(...)` verbatim! Supports optional `size: 6.4pt, compact: true` for dense multi-table pages and `#vcell("竖排表头")` for vertical CJK column headers!)
   - `#exercise-block[...]` — Numbered exercise / answer-key list container (locked book-wide exercise font size & leading!)
   - `#uwave[子数列]` — Pure-vector baseline wavy underline
   - `#fn[Footnote text...]` — Inline footnote (auto-styled `①②③` or `123` per book spec!). Place `#fn[...]` INLINE right where the marker belongs, REPLACING literal `①`–`⑧` (NEVER keep both `①` and `#fn[...]`, NEVER dump `#fn[...]` at the bottom, NEVER repeat `①` inside `#fn[...]`)!

3. Mixed Text-Figure, Equation-Tag & Multi-Column Primitives (1:1 Expressive Power with InDesign / LaTeX):
   - Centered Display Equation with Flush-Right Number Tag:
     `#eq-tag(tag: [(6-11)])[$ y_1 v'_1 + y_2 v'_2 = 0, $]`
   - Rectangular Sidebar / Callout Wrap-Around (text flows BESIDE a box, then wraps FULL-WIDTH BELOW):
     `#wrap-box(side: left, width: 38%, note: [Sidebar text...], beside: [ONLY lines beside box...], below: [Remaining lines returning to FULL PAGE WIDTH beneath box!])`
   - Side-by-Side Text + Prebuilt Pure-Vector Figure (PASS EXACT 1:1 physical `width: 127pt` from manifest! Put ALL lines vertically BESIDE the figure inside `[...]`; use optional `below:` ONLY for lines strictly BELOW the bottom edge of the figure!):
     `#side-figure(side: right, width: 127pt, fig: "assets/fig-p0300-01.pdf", caption: [图 6-17], below: [Optional lines strictly BELOW figure...])[ALL equations & prose lines sitting BESIDE the figure!]`
   - Two or Three Figures Side-by-Side (PASS EXACT 1:1 physical `width: 133pt` inside EACH item tuple from manifest so figures NEVER shrink to tiny stamps! For a 2x2 grid of 4 figures, stack TWO 2-item `#figure-row` calls vertically — NEVER squeeze a 2x2 grid into one 1x4 row!):
     `#figure-row(items: ((fig: "assets/fig-p0298-01.pdf", width: 133pt, caption: [图 6-13]), (fig: "assets/fig-p0298-02.pdf", width: 114pt, caption: [图 6-14])))`
   - Centered Standalone Figure (PASS EXACT 1:1 physical `width: 250pt` from manifest! Use optional `note: [资料来源：...]` whenever a centered source note sits right under the figure caption!):
     `#block-figure(fig: "assets/fig-p0103-01.pdf", width: 250pt, caption: [图 3-2 ...], note: [资料来源：...])`
   - 2-Column / 3-Column Sub-Items & True Multi-Column Flow:
     `#two-col[(1) ...][(2) ...]`  |  `#three-col[(1) ...][(2) ...][(3) ...]`  |  `#multi-col(cols: 2)[...]`
   - Flush-Left Unindented Continuation Paragraph (`[FLUSH-LEFT]`):
     `#noindent[于是所求弧长为]` — MANDATORY for EVERY page-top continuation line from the previous page (including the first continuation paragraph inside `#indent-quote[#noindent[...] ...]`) AND EVERY post-equation continuation line (`给出，其中...`, `从而所求的弧长为`, `因此，所求弧长为`) that starts flush-left on the scan!

4. Typst 0.15 Math Essentials (ZERO syntax errors!):
   - Inline math `$...$`, display math `$ ... $` (spaces inside `$`). ALWAYS wrap EVERY formula inside `$...$`!
   - Fractions `frac(a, b)`, roots `sqrt(x)`, centered dots `dots.c` (between `+`/`-`/`times`/`plus.o`), baseline dots `dots`, circled plus `plus.o`, angle brackets `chevron.l u, v chevron.r`, norms `|| u ||`, calligraphy `cal(L)`.
   - Conjugate overbar & Arc over-curve: `overline(lambda)` (NEVER `bar(lambda)`!), arc over chord `$arc(A B)$` / `$arc(M_(i-1) M_i)$`!
   - Set membership: ALWAYS spaces around `in`: `$0 in U_1$` (NEVER `$0inU_1$`).
   - Limits, integrals & inequalities: `limits(lim)_(n -> infinity)`, `integral_a^b f(x) dif x` (NEVER `diff`!), `⩽`, `⩾`, `!=`.
   - Matrices & Determinants: `mat(delim: "(", gap: #0.6em, 2, 0, 0; 0, 1, -1; 0, 1, 1)` | determinant: `mat(delim: "|", y_1, y_2; y'_1, y'_2)`.
   - Piecewise: `cases(x^2 "," & x >= 0, -x "," & x < 0)`.
   - Escape leading list/emphasis markers in prose: `1\\. `, `\\*定理 4`, `\\<`.
   - NEVER put Chinese fullwidth commas `，` inside macro parentheses `(...)` — use ASCII `,`!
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


def _detect_slanted_inequalities(program: BookProgram) -> bool:
    """Detect Chinese GB slanted inequalities (`⩽` / `⩾`) vs flat (`≤` / `≥`) from decoded lines."""
    slanted = 0
    flat = 0
    for pg in program.content.get("pages", []):
        for ln in pg.get("lines", []) or []:
            t = str(ln.get("text", ""))
            slanted += t.count("⩽") + t.count("⩾") + t.count(r"\leqslant") + t.count(r"\geqslant")
            flat += t.count("≤") + t.count("≥")
    return slanted >= 2 and slanted >= flat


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
    # Typst 0.15 measured CJK line box height for FZShuSong/Songti is ~0.863 * body_pt.
    # Clamp `body_leading_scale` tightly around 1.0 because `raw_pitch` is ALREADY exact S2 optical pitch!
    base_lead = max(2.2, round((raw_pitch - 0.863 * body_pt) * max(0.92, min(1.06, spec.body_leading_scale)), 2))
    par_spacing = round(max(base_lead, base_lead + max(0.0, spec.paragraph_gap_em) * body_pt), 2)
    body_tracking = round(
        max(0.0, min(0.18, float(program.spec.styles["body"].tracking_em) if "body" in program.spec.styles else 0.0)),
        4,
    )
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
    elif hdr.rule_style == "box_frame":
        hdr_body = (
            "  align(if is_odd { right } else { left })["
            "box(stroke: 0.5pt + black, inset: (x: 7pt, y: 2.5pt))[#content_line]]"
        )
    elif hdr.rule_style == "flanking_short":
        def _flank_cols(al: str) -> str:
            if al == "center":
                return "(1fr, auto, 1fr)"
            if al == "left":
                return "(26pt, auto, 1fr)"
            return "(1fr, auto, 26pt)"

        hdr_body = (
            "  let fl_rule = box(width: 100%, move(dy: -2.2pt, line(length: 100%, stroke: 0.45pt + luma(80))))\n"
            f"  if is_odd {{\n"
            f"    grid(columns: {_flank_cols(hdr.odd_align)}, column-gutter: 5pt, align: bottom, fl_rule, title, fl_rule)\n"
            "  } else {\n"
            f"    grid(columns: {_flank_cols(hdr.even_align)}, column-gutter: 5pt, align: bottom, fl_rule, title, fl_rule)\n"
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
    ftr_txt = {
        "dots": "[· #num ·]",
        "dashes": "[- #num -]",
        "brackets": "[\\[#num\\]]",
    }.get(ftr.decoration, "[#num]")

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

    iq = spec.indent_quote
    cb = spec.callout_box
    cb_fill = f"luma({cb.fill_luma})" if cb.fill_luma < 252 else "none"
    cb_stroke = (
        f"(left: {cb.accent_left_pt:.2f}pt + black, top: {cb.stroke_pt:.2f}pt + luma(140), "
        f"right: {cb.stroke_pt:.2f}pt + luma(140), bottom: {cb.stroke_pt:.2f}pt + luma(140))"
        if cb.accent_left_pt > 0.5
        else f"{cb.stroke_pt:.2f}pt + luma(130)"
    )
    tbl = spec.table_block

    fn = spec.footnote
    fn_num = '"①"' if fn.marker_style == "circled" else '"1"'
    fn_fvar = _font_role_var(fn.font_role)
    if fn.marker_style == "circled":
        fn_rules = [
            f"#set footnote(numbering: {fn_num})",
            "#show footnote: set super(size: 0.62em, baseline: -0.35em)",
            f"#set footnote.entry(gap: 0.42em, separator: line(length: {fn.separator_pct:.0f}%, stroke: 0.5pt))",
            "#show footnote.entry: it => {",
            "  let loc = it.note.location()",
            "  let num = numbering(it.note.numbering, ..counter(footnote).at(loc))",
            f"  set text(font: {fn_fvar}, size: {fn.size_pt:.2f}pt)",
            "  set par(first-line-indent: 0pt, hanging-indent: 0pt)",
            f"  [#h({fn.indent_em:.2f}em)#num#h(0.65em)#it.note.body]",
            "}",
        ]
    else:
        fn_rules = [
            f"#set footnote(numbering: {fn_num})",
            f"#set footnote.entry(indent: {fn.indent_em:.2f}em, gap: 0.42em, separator: line(length: {fn.separator_pct:.0f}%, stroke: 0.5pt))",
            f"#show footnote.entry: set text(font: {fn_fvar}, size: {fn.size_pt:.2f}pt)",
        ]

    h1 = spec.h1
    h2 = spec.h2
    h3 = spec.h3
    h1_wt = '"bold"' if h1.bold else '"regular"'
    h2_wt = '"bold"' if h2.bold else '"regular"'
    h3_wt = '"bold"' if h3.bold else '"regular"'

    exl = spec.exercise_block
    exl_lead = max(2.0, round(base_lead * min(0.86, exl.leading_scale), 2))
    pg_geom = spec.page_geometry

    def _emit_heading_macro(name: str, hs: HeadingLevelSpec, wt_str: str) -> list[str]:
        fvar = _font_role_var(hs.font_role)
        return [
            f"#let {name}(align: auto, indent: auto, body) = {{",
            f"  v({hs.space_above_em:.2f}em)",
            "  set par(first-line-indent: 0pt)",
            f"  let al = if align == auto {{ if indent != auto and indent != 0em and indent != 0pt {{ left }} else {{ {hs.align} }} }} else {{ align }}",
            f"  let ind = if indent == auto {{ if al == left {{ {hs.indent_em:.2f}em }} else {{ 0em }} }} else {{ indent }}",
            f"  let styled = text(font: {fvar}, weight: {wt_str}, size: {hs.size_pt:.2f}pt, tracking: {hs.tracking_em:.2f}em)[#body]",
            "  if al == left and ind != 0em and ind != 0pt { pad(left: ind)[#std.align(left)[#styled]] } else { std.align(al)[#styled] }",
            f"  v({hs.space_below_em:.2f}em)",
            "}",
        ]

    tbl_note_fvar = _font_role_var(tbl.note_font_role)
    tbl_note_expr = (
        f"align(center)[#text(font: {tbl_note_fvar}, size: nt_sz)[#note]]"
        if tbl.note_align == "center"
        else f"block(width: 100%)[#set par(first-line-indent: 0pt, justify: true); #text(font: {tbl_note_fvar}, size: nt_sz)[#h({tbl.note_indent_em:.2f}em)#note]]"
    )
    slanted_ineq_rules = (
        ["#show sym.lt.eq: sym.lt.eq.slant", "#show sym.gt.eq: sym.gt.eq.slant"]
        if spec.ineq_style == "slanted"
        else []
    )
    fig_cap_fvar = _font_role_var(spec.figure_caption_font_role)
    fig_cap_wt = '"bold"' if (spec.figure_caption_bold or spec.figure_caption_font_role == "heading") else '"regular"'
    fig_cap_expr = f"text(font: {fig_cap_fvar}, weight: {fig_cap_wt}, size: 8.8pt)[#caption]"
    fig_row_cap_expr = f"text(font: {fig_cap_fvar}, weight: {fig_cap_wt}, size: 8.8pt)[#it.caption]"
    fig_note_expr = f"text(font: {tbl_note_fvar}, size: 8.0pt)[#note]"

    lines = [
        "// =============================================================================",
        "// BookRecon v15.2 LOCKED Global Book Hierarchy Theme (`book_theme.typ`)",
        "// Compiled deterministically from `BookHierarchySpec` — identical across ALL pages!",
        "// =============================================================================",
        f'#let FONT_BODY = ((name: "{lat_primary}", covers: "latin-in-cjk"), "{body_cjk}", "FZShuSong-Z01", "Songti SC")',
        f'#let FONT_HEADING = ((name: "{palette.latin_sans_family}", covers: "latin-in-cjk"), "{head_cjk}", "Heiti SC")',
        f'#let FONT_SECONDARY = ((name: "{lat_primary}", covers: "latin-in-cjk"), "{sec_cjk}", "Kaiti SC")',
        f'#let FONT_FANGSONG = ((name: "{lat_primary}", covers: "latin-in-cjk"), "{fang_cjk}", "STFangsong")',
        f'#let FONT_MONO = "{palette.latin_mono_family}"',
        f'#let FONT_MATH = "{palette.math_family}"',
        f"#let PAGE_W = {pw:.2f}pt",
        f"#let PAGE_H = {ph:.2f}pt",
        f"#let MARGIN_INNER = {pg_geom.margin_inner_pt:.2f}pt",
        f"#let MARGIN_OUTER = {pg_geom.margin_outer_pt:.2f}pt",
        f"#let MARGIN_TOP = {pg_geom.margin_top_pt:.2f}pt",
        f"#let MARGIN_BOTTOM = {pg_geom.margin_bottom_pt:.2f}pt",
        f"#let HEADER_ASCENT = {pg_geom.header_ascent_pt:.2f}pt",
        f"#let FOOTER_DESCENT = {pg_geom.footer_descent_pt:.2f}pt",
        f"#let BODY_SIZE = {body_pt:.2f}pt",
        f"#let BODY_TRACKING = {body_tracking:.4f}em",
        f"#let BODY_LEADING = {base_lead:.2f}pt",
        f"#let PAR_SPACING = {par_spacing:.2f}pt",
        "#let IS_ODD_PAGE = true",
        '#let FIG_SCALE_STATE = state("bookrecon-fig-scale", 1.0)',
        "#let arc(body) = context {",
        "  let m = measure($#body$)",
        "  let w = m.width",
        "  let bow = calc.min(2.6pt, calc.max(1.5pt, w * 0.08))",
        "  math.attach(math.limits($#body$), t: move(dy: 1.5pt, curve(",
        "    stroke: 0.55pt + black,",
        "    curve.move((0.5pt, bow)),",
        "    curve.quad((w * 0.5, -bow * 0.65), (w - 0.5pt, bow)),",
        "  )))",
        "}",
        "",
        f'#set text(font: FONT_BODY, size: BODY_SIZE, weight: "{body_wt}", tracking: BODY_TRACKING, lang: "zh", region: "cn", cjk-latin-spacing: auto)',
        f"#set par(leading: BODY_LEADING, spacing: PAR_SPACING, justify: {justify_str}, first-line-indent: (amount: {spec.body_indent_em:.2f}em, all: true))",
        "#show math.equation: set text(font: FONT_MATH)",
        *slanted_ineq_rules,
        "#show math.equation.where(block: true): set block(above: 0.44em, below: 0.44em)",
        "#set math.cases(gap: 0.16em)",
        *fn_rules,
        "",
        "// --- Page Master: Running Header & Footer (Odd/Even Mirrored) ---",
        "#let page-header(title, folio: none, is_odd: true) = {",
        "  set par(first-line-indent: 0pt)",
        f"  set text(font: {hdr_fvar}, size: {hdr.size_pt:.2f}pt, weight: \"regular\")",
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
        *_emit_heading_macro("h1", h1, h1_wt),
        "",
        *_emit_heading_macro("h2", h2, h2_wt),
        "",
        *_emit_heading_macro("h3", h3, h3_wt),
        "",
        "#let center-line(body) = { set par(first-line-indent: 0pt); align(center)[#body] }",
        "#let right-line(body) = { set par(first-line-indent: 0pt); align(right)[#body] }",
        "",
        "#let lead(body) = text(font: "
        + f"{_font_role_var(pr.lead_font_role)}, weight: {pr_wt}"
        + ")[#body]",
        qed_def,
        "",
        "#let noindent(body) = { set par(first-line-indent: 0pt); body }",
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
        f"  block(width: 100%, breakable: true)[#set par(first-line-indent: 0pt, justify: true); #text(font: {_font_role_var(ti.font_role)}, weight: {ti_wt})[#h({ti.indent_em:.2f}em)#body]]",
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
        "#let indent-quote(body) = {",
        f"  v({iq.space_v_em:.2f}em)",
        f"  pad(left: {iq.left_indent_em:.2f}em, right: {iq.right_indent_em:.2f}em)[",
        f"    #set text(font: {_font_role_var(iq.font_role)}, size: {body_pt if abs(iq.size_pt - body_pt) <= 0.6 else iq.size_pt:.2f}pt, tracking: BODY_TRACKING)",
        f"    #set par(first-line-indent: (amount: {iq.first_line_indent_em:.2f}em, all: true), justify: true)",
        "    #body",
        "  ]",
        f"  v({iq.space_v_em:.2f}em)",
        "}",
        "",
        "#let indent-body(body) = { body }",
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
        "#let callout-box(title: none, body) = {",
        "  v(0.40em)",
        f"  block(width: 100%, stroke: {cb_stroke}, fill: {cb_fill}, radius: {cb.radius_pt:.2f}pt, inset: (x: {cb.inset_x_pt:.1f}pt, y: {cb.inset_y_pt:.1f}pt), breakable: false)[",
        f"    #set text(font: {_font_role_var(cb.font_role)}, size: {cb.size_pt:.2f}pt)",
        "    #set par(first-line-indent: 0pt)",
        "    #if title != none { [#text(font: FONT_HEADING, weight: \"bold\")[#title]#v(0.25em)] }",
        "    #body",
        "  ]",
        "  v(0.40em)",
        "}",
        "",
        "#let vcell(body) = {",
        "  set par(first-line-indent: 0pt, leading: 0.16em)",
        "  if type(body) == str {",
        "    align(center + horizon)[#body.clusters().join(linebreak())]",
        "  } else {",
        "    align(center + horizon)[#body]",
        "  }",
        "}",
        "",
        "#let table-block(caption: none, note: none, size: none, compact: false, body) = {",
        f"  let v_sp = if compact {{ 0.22em }} else {{ {tbl.space_v_em:.2f}em }}",
        f"  let t_sz = if size != none {{ size }} else if compact {{ {max(5.8, tbl.size_pt - 1.6):.2f}pt }} else {{ {tbl.size_pt:.2f}pt }}",
        f"  let cap_sz = if compact {{ {max(7.2, tbl.caption_size_pt - 1.0):.2f}pt }} else {{ {tbl.caption_size_pt:.2f}pt }}",
        f"  let nt_sz = if compact {{ {max(6.4, tbl.note_size_pt - 1.0):.2f}pt }} else {{ {tbl.note_size_pt:.2f}pt }}",
        "  v(v_sp)",
        "  block(width: 100%, breakable: true)[",
        "    #set par(first-line-indent: 0pt)",
        f"    #if caption != none {{ align(center)[#text(font: {_font_role_var(tbl.caption_font_role)}, weight: \"bold\", size: cap_sz)[#caption]]; v(if compact {{ 0.14em }} else {{ 0.28em }}) }}",
        f"    #set text(font: {_font_role_var(tbl.font_role)}, size: t_sz)",
        "    #align(center)[#body]",
        f"    #if note != none {{ v(if compact {{ 0.12em }} else {{ 0.25em }}); {tbl_note_expr} }}",
        "  ]",
        "  v(v_sp)",
        "}",
        "",
        "#let exercise-block(body) = {",
        f"  set text(font: {_font_role_var(exl.font_role)}, size: {exl.size_pt:.2f}pt)",
        f"  show math.equation: set text(font: FONT_MATH, size: {exl.size_pt:.2f}pt)",
        f"  set par(first-line-indent: (amount: {exl.indent_em:.2f}em, all: true), leading: {exl_lead:.2f}pt, spacing: {max(exl_lead, round(exl.spacing_em * exl.size_pt, 2)):.2f}pt)",
        "  body",
        "}",
        "",
        "// --- 1:1 Mixed Text-Figure, Equation-Tag & Wrap-Around Primitives ---",
        "#let eq-tag(tag: none, body) = {",
        "  v(0.20em)",
        "  grid(columns: (1fr, auto, 1fr), align: horizon, [], [#body], align(right)[#if tag != none { tag }])",
        "  v(0.20em)",
        "}",
        "",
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
        "    block(width: 100%, breakable: true)[#set par(first-line-indent: 0pt); #below]",
        "  }",
        "}",
        "",
        "#let side-figure(side: right, width: 38%, fig: none, caption: none, below: none, body) = {",
        "  let img_blk = block(width: 100%)[",
        "    #set par(first-line-indent: 0pt)",
        "    #if fig != none { align(center)[#image(fig, width: 100%)] }",
        f"    #if caption != none {{ v(0.2em); align(center)[#{fig_cap_expr}] }}",
        "  ]",
        "  let txt_blk = [#set par(justify: true); #body]",
        "  if side == right {",
        "    grid(columns: (1fr, width), column-gutter: 12pt, align: horizon, txt_blk, img_blk)",
        "  } else {",
        "    grid(columns: (width, 1fr), column-gutter: 12pt, align: horizon, img_blk, txt_blk)",
        "  }",
        "  if below != none {",
        "    v(0.20em)",
        "    block(width: 100%, breakable: true)[#below]",
        "  }",
        "}",
        "",
        "#let figure-row(items: (), fig-width: 86%, max-height: none) = context {",
        "  let fs = FIG_SCALE_STATE.get()",
        "  v(0.18em)",
        "  let n = calc.max(1, items.len())",
        "  grid(",
        "    columns: (1fr,) * n,",
        "    column-gutter: 12pt,",
        "    align: bottom + center,",
        "    ..items.map(it => block(width: 100%)[",
        "      #set par(first-line-indent: 0pt)",
        '      #if "fig" in it {',
        '        let w_eff = (if "width" in it { it.width } else { fig-width }) * fs',
        '        if max-height != none { align(center)[#image(it.fig, width: w_eff, height: max-height * fs, fit: "contain")] } else { align(center)[#image(it.fig, width: w_eff)] }',
        "      }",
        f'      #if "caption" in it and it.caption != none {{ v(0.18em); align(center)[#{fig_row_cap_expr}] }}',
        "    ]),",
        "  )",
        "  v(0.18em)",
        "}",
        "",
        "#let block-figure(fig: none, width: 60%, caption: none, note: none) = context {",
        "  let fs = FIG_SCALE_STATE.get()",
        "  v(0.30em)",
        "  align(center)[",
        "    #set par(first-line-indent: 0pt)",
        "    #if fig != none { image(fig, width: width * fs) }",
        f"    #if caption != none {{ v(0.22em); {fig_cap_expr} }}",
        f"    #if note != none {{ v(0.14em); {fig_note_expr} }}",
        "  ]",
        "  v(0.30em)",
        "}",
        "",
        "#let two-col(left_item, right_item) = {",
        "  grid(columns: (1fr, 1fr), column-gutter: 12pt, [#set par(first-line-indent: 0pt); #left_item], [#set par(first-line-indent: 0pt); #right_item])",
        "}",
        "",
        "#let three-col(a, b, c) = {",
        "  grid(columns: (1fr, 1fr, 1fr), column-gutter: 10pt, [#set par(first-line-indent: 0pt); #a], [#set par(first-line-indent: 0pt); #b], [#set par(first-line-indent: 0pt); #c])",
        "}",
        "",
        "#let multi-col(cols: 2, body) = {",
        "  columns(cols, gutter: 14pt)[#body]",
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
        "  box(width: w)[#set par(first-line-indent: 0pt);#body#place(bottom + left, dx: 0pt, dy: 3.1pt, curve(",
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


def _fix_math_and_bare_frac(src: str, *, slanted_ineq: bool = False) -> str:
    """Fix VLM Typst math slips strictly (LaTeX escapes inside `$...$`, `bar(lambda)`, `0inU_1`, `dots.c`, `<=`->`⩽`, bare `frac(...)`)."""
    latex_to_typst_tokens = (
        (r"\\varepsilon\b", "epsilon"),
        (r"\\epsilon\b", "epsilon"),
        (r"\\varphi\b", "phi"),
        (r"\\phi\b", "phi.alt"),
        (r"\\psi\b", "psi"),
        (r"\\xi\b", "xi"),
        (r"\\eta\b", "eta"),
        (r"\\mu\b", "mu"),
        (r"\\rho\b", "rho"),
        (r"\\tau\b", "tau"),
        (r"\\Delta\b", "Delta"),
        (r"\\Gamma\b", "Gamma"),
        (r"\\Sigma\b", "Sigma"),
        (r"\\Omega\b", "Omega"),
        (r"\\leqslant\b", "⩽"),
        (r"\\geqslant\b", "⩾"),
        (r"\\leq\b", "<="),
        (r"\\geq\b", ">="),
        (r"\\neq\b", "!="),
        (r"\\ne\b", "!="),
        (r"\\pm\b", "plus.minus"),
        (r"\\mp\b", "minus.plus"),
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
        (r"\\cup\b", "union"),
        (r"\\cap\b", "sect"),
        (r"\\subseteq\b", "subset.eq"),
        (r"\\subset\b", "subset"),
        (r"\\sim\b", "tilde"),
        (r"\\in\b", " in "),
        (r"\\notin\b", " in.not "),
        (r"\\int\b", "integral"),
        (r"\\sum\b", "sum"),
        (r"\\lim\b", "lim"),
        (r"\\mathrm\{d\}", "dif"),
        (r"\\text\{d\}", "dif"),
        (r"\\diff\b", "dif"),
        (r"\\alpha\b", "alpha"),
        (r"\\beta\b", "beta"),
        (r"\\gamma\b", "gamma"),
        (r"\\delta\b", "delta"),
        (r"\\lambda\b", "lambda"),
        (r"\\theta\b", "theta"),
        (r"\\sigma\b", "sigma"),
        (r"\\omega\b", "omega"),
        (r"\\pi\b", "pi"),
        (r"\\(sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|ln|log|exp|max|min|sup|inf|det|dim)\b", r"\1"),
    )

    def _clean_math(m: re.Match[str]) -> str:
        inner = m.group(0)
        for pat, rep in latex_to_typst_tokens:
            inner = re.sub(pat, rep, inner)
        # Recover common stripped-escape typos and bare LaTeX Greek/symbol names in Typst math
        inner = re.sub(r"\b(?:varphi|arepsilon)\b", lambda mm: "phi" if mm.group(0) == "varphi" else "epsilon", inner)
        inner = re.sub(r"\bvarepsilon\b", "epsilon", inner)
        inner = re.sub(r"\bvartheta\b", "theta.alt", inner)
        inner = re.sub(r"\bvarrho\b", "rho.alt", inner)
        inner = re.sub(r"\bcdots\b", "dots.c", inner)
        inner = re.sub(r"\b(?:ldots|ots)\b", "dots", inner)
        inner = re.sub(r"\binfty\b", "infinity", inner)
        inner = re.sub(r"\bleqslant\b", "⩽", inner)
        inner = re.sub(r"\bgeqslant\b", "⩾", inner)
        inner = re.sub(r"\bdiff\b", "dif", inner)
        inner = re.sub(r"\\(?:widehat|overparen|wideparen)\s*\{([^{}]+)\}", r"arc(\1)", inner)
        inner = re.sub(r"\bbar\s*\(\s*([A-Za-z\\]+)\s*\)", r"overline(\1)", inner)
        if slanted_ineq:
            inner = inner.replace("<=", "⩽").replace(">=", "⩾").replace("≤", "⩽").replace("≥", "⩾")
        # Upgrade baseline `dots` between binary operators (`+ dots +`, `- dots -`, `times dots times`, `plus.o dots plus.o`) to centered `dots.c`
        inner = re.sub(
            r"((?:\+|-|times|plus\.o|=)\s*)dots(?![.\w])(\s*(?:\+|-|times|plus\.o|=))",
            r"\1dots.c\2",
            inner,
        )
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
    slanted_ineq: bool = False,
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

    # 1. Strip any top-level overrides of `#set page/par/text` or `#pagebreak` (preserve cell-level `#set` inside `#table(...)`!)
    cleaned_lines: list[str] = []
    in_table_depth = 0
    for ln in s.splitlines():
        st = ln.strip()
        is_inside_table = in_table_depth > 0
        if not is_inside_table and st.startswith(("#set page(", "#set par(", "#set text(", "#pagebreak(")):
            violations += 1
            continue
        if st.startswith(("#set page(", "#pagebreak(")):
            violations += 1
            continue
        # Strip negative `#v(-...)` spacing reward-hacking!
        if re.fullmatch(r"#?v\s*\(\s*-[^)]+\)", st):
            violations += 1
            continue
        cleaned_lines.append(ln)
        if "#table(" in st or in_table_depth > 0:
            in_table_depth += st.count("(") - st.count(")")
            in_table_depth = max(0, in_table_depth)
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
    s = re.sub(r"(\])\s*，(?=\s*[A-Za-z_][A-Za-z0-9_-]*\s*:)", r"\1,", s)

    # 2B. Auto-escape unmatched leading `*` before CJK optional headings/theorems (e.g. `#theorem-inline[*定理 4` -> `\*定理 4`)
    def _escape_opt_star(m: re.Match[str]) -> str:
        prefix, body = m.group(1), m.group(2)
        # Only escape if `*` is unmatched inside that content block (NOT balanced `*bold*`)
        if body.count("*") == 0:
            return f"{prefix}\\*{body}"
        return m.group(0)

    s = re.sub(
        r"(#(?:theorem-inline|h1|h2|h3|lead)\[\s*)\*([\u4e00-\u9fff§][^\]\n]*)",
        _escape_opt_star,
        s,
    )

    # 3. Convert LaTeX math delimiters and fix Typst math slips
    s = re.sub(r"\\\((.+?)\\\)", r"$\1$", s)
    s = re.sub(r"\\\[(.+?)\\\]", r"$ \1 $", s, flags=re.DOTALL)
    s = _fix_math_and_bare_frac(s, slanted_ineq=slanted_ineq)

    # 3B. Strip accidental decorative dots/dashes inside `#page-footer([· 55 ·], ...)`, duplicate markers inside `#fn[① ...]`,
    # convert LaTeX-style uncalled `#noindent <line>` into `#noindent[<line>]`, and escape numbered CJK exercise items
    # (`1. 求...`, `6. 求...`) as `1\. ` so Typst does NOT parse them as `#enum` (which ignores `first-line-indent: 2em`!).
    s = re.sub(r"(#page-footer\s*\(\s*\[)\s*[·•\-—–\[\(【\s]*([0-9A-Za-z]+)[·•\-—–\]\)】\s]*(\])", r"\1\2\3", s)
    s = re.sub(r"(#fn\s*\[\s*)[①②③④⑤⑥⑦⑧⑨⑩]\s*", r"\1", s)
    s = re.sub(r"(?m)^([ \t]*)#noindent[ \t]+(?![\[\(])(.+)$", r"\1#noindent[\2]", s)
    s = re.sub(r'(?m)^[^\n]*#(?:image|block-figure|side-figure)\([^)]*"None"[^)]*\)\s*$', "", s)
    s = re.sub(r"(?m)^([ \t]*)(\d{1,2})\.([ \t]+(?=[\u4e00-\u9fff（(\[$#]))", r"\1\2\\.\3", s)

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
    fig_scale: float = 1.0,
) -> str:
    odd_s = "true" if is_odd else "false"
    hdr_arg = f"header: [{header_content}], " if header_content else "header: none, "
    ftr_arg = f"footer: [{footer_content}], " if footer_content else "footer: none, "
    fit_lines = ""
    if micro_scale < 0.995:
        eq_gap = round(0.44 * micro_scale * micro_scale, 3)
        fit_lines += (
            f"#set par(leading: BODY_LEADING * {micro_scale:.3f}, spacing: PAR_SPACING * {micro_scale:.3f})\n"
            f"#show math.equation.where(block: true): set block(above: {eq_gap:.3f}em, below: {eq_gap:.3f}em)\n"
        )
    if text_scale < 0.995:
        fit_lines += f"#set text(size: BODY_SIZE * {text_scale:.3f})\n"
    return (
        f"#let IS_ODD_PAGE = {odd_s}\n"
        f"#FIG_SCALE_STATE.update({fig_scale:.3f})\n"
        f"#set page(width: {pw:.2f}pt, height: {ph:.2f}pt, "
        f"margin: (left: {m_l:.2f}pt, right: {m_r:.2f}pt, top: {m_top:.2f}pt, bottom: {m_bot:.2f}pt), "
        f"header-ascent: {header_ascent:.2f}pt, footer-descent: {footer_descent:.2f}pt, "
        f"{hdr_arg}{ftr_arg})\n"
        f"{fit_lines}"
    )


_LATEX_BARE_MATH_ALIASES: dict[str, str] = {
    "varphi": "phi",
    "varepsilon": "epsilon",
    "vartheta": "theta.alt",
    "varrho": "rho.alt",
    "varsigma": "sigma.alt",
    "varpi": "pi.alt",
    "cdots": "dots.c",
    "ldots": "dots",
    "infty": "infinity",
    "cdot": "dot.c",
    "leqslant": "⩽",
    "geqslant": "⩾",
    "leq": "<=",
    "geq": ">=",
    "neq": "!=",
    "pm": "plus.minus",
    "mp": "minus.plus",
}


def _auto_fix_unknown_math_var(typst_src: str, err_msg: str) -> str | None:
    """Deterministically repair Typst 0.15 `unknown variable` & `unclosed delimiter` slips (0ms, 0 tokens)."""
    if "unclosed delimiter" in err_msg.lower():
        in_str = False
        in_math = False
        esc = False
        depth = 0
        for ch in typst_src:
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"' and not in_math:
                in_str = not in_str
            elif ch == "$" and not in_str:
                in_math = not in_math
            elif not in_str and not in_math:
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
        if 1 <= depth <= 3:
            return typst_src.rstrip() + ("\n" + "]" * depth)
        return None
    m_var = re.search(r"unknown variable:\s*([A-Za-z]{2,10})\b", err_msg)
    if not m_var:
        return None
    ident = m_var.group(1)
    if ident in _LATEX_BARE_MATH_ALIASES:
        repl = _LATEX_BARE_MATH_ALIASES[ident]
    elif len(ident) == 2 and ident[0] == "d" and ident[1].islower():
        repl = f"dif {ident[1]}"
    else:
        repl = " ".join(ident)
    pat = re.compile(rf"(?<![A-Za-z]){re.escape(ident)}(?![A-Za-z])")
    changed = False

    def _fix_math_span(mm: re.Match[str]) -> str:
        nonlocal changed
        span = mm.group(0)
        new_span, n = pat.subn(repl, span)
        if n > 0:
            changed = True
        return new_span

    fixed = re.sub(r"\$[^$]+\$", _fix_math_span, typst_src)
    return fixed if changed else None


def _clamp_page_geometry(pg: PageGeometrySpec, pw: float, ph: float) -> PageGeometrySpec:
    """Keep VLM-chosen book-wide margins within clean, readable publishing bounds."""
    max_h = max(60.0, 0.28 * pw)
    max_v = max(68.0, 0.22 * ph)
    m_in = round(max(26.0, min(max_h, float(pg.margin_inner_pt))), 2)
    m_out = round(max(26.0, min(max_h, float(pg.margin_outer_pt))), 2)
    m_top = round(max(38.0, min(max_v, float(pg.margin_top_pt))), 2)
    m_bot = round(max(36.0, min(max_v, float(pg.margin_bottom_pt))), 2)
    h_asc = round(max(8.0, min(m_top - 14.0, float(pg.header_ascent_pt))), 2)
    f_des = round(max(8.0, min(m_bot - 14.0, float(pg.footer_descent_pt))), 2)
    return PageGeometrySpec(
        margin_inner_pt=m_in,
        margin_outer_pt=m_out,
        margin_top_pt=m_top,
        margin_bottom_pt=m_bot,
        header_ascent_pt=h_asc,
        footer_descent_pt=f_des,
    )


def _book_default_page_geometry(
    template: BookTemplate,
    geom: dict[str, Any],
    program: BookProgram | None = None,
) -> PageGeometrySpec:
    """Derive an exact book-wide mirrored page geometry from S2/S3 body grid + whole-book census."""
    pw = float(template.trim_width_bp)
    ph = float(template.trim_height_bp)
    in_f = geom.get("margin_inner_frac")
    out_f = geom.get("margin_outer_frac")
    top_f = geom.get("margin_top_frac")
    bot_f = geom.get("margin_bottom_frac")
    hdr_bot_f = geom.get("header_bottom_frac")
    ftr_top_f = geom.get("footer_top_frac")

    m_in = float(in_f) * pw if isinstance(in_f, (int, float)) else float(template.margin_inner_bp or 50.0)
    m_out = float(out_f) * pw if isinstance(out_f, (int, float)) else float(template.margin_outer_bp or 48.0)

    # Anchor total horizontal margin to S3 measured `n_chars * char_pitch_pt` so chars/line matches original book 1:1!
    if program is not None and "body" in program.spec.styles:
        st_b = program.spec.styles["body"]
        char_pitch = float(st_b.size.size_pt) * (1.0 + float(st_b.tracking_em))
        s3_body_w = float(program.spec.grid.n_chars) * char_pitch
        if 0.62 * pw <= s3_body_w <= 0.88 * pw:
            target_lr = pw - s3_body_w
            cur_lr = max(m_in + m_out, 1.0)
            ratio_in = max(0.38, min(0.65, m_in / cur_lr))
            m_in = target_lr * ratio_in
            m_out = target_lr * (1.0 - ratio_in)

    m_top = float(top_f) * ph if isinstance(top_f, (int, float)) else float(template.margin_top_bp or 64.0)
    m_bot = float(bot_f) * ph if isinstance(bot_f, (int, float)) else float(template.margin_bottom_bp or 56.0)

    # Place header & footer at exact physical y measured on the whole-book scans (not hugging the body!)
    if isinstance(hdr_bot_f, (int, float)) and 0.02 <= hdr_bot_f <= 0.14:
        hdr_asc = max(12.0, m_top - float(hdr_bot_f) * ph)
    else:
        hdr_asc = max(12.0, min(28.0, m_top * 0.34))
    if isinstance(ftr_top_f, (int, float)) and 0.86 <= ftr_top_f <= 0.98:
        ftr_des = max(12.0, float(ftr_top_f) * ph - (ph - m_bot))
    else:
        ftr_des = max(12.0, min(28.0, m_bot * 0.34))

    return _clamp_page_geometry(
        PageGeometrySpec(
            margin_inner_pt=m_in,
            margin_outer_pt=m_out,
            margin_top_pt=m_top,
            margin_bottom_pt=m_bot,
            header_ascent_pt=hdr_asc,
            footer_descent_pt=ftr_des,
        ),
        pw,
        ph,
    )


def infer_book_hierarchy_spec(
    program: BookProgram,
    scan_grays: dict[int, np.ndarray],
    template: BookTemplate,
    inferred_fonts: InferredFontPalette,
    vlm_config: VLMConfig,
    trace_file: Path,
    *,
    printed_parity: dict[int, bool] | None = None,
    rule_geom: dict[str, Any] | None = None,
    whole_book_census: WholeBookCensus | None = None,
    exemplar_grays: dict[int, np.ndarray] | None = None,
    boards_output_dir: Path | None = None,
) -> BookHierarchySpec:
    """Stage 1: Whole-Book Cross-Page VLM Hierarchy Inversion -> Locked `BookHierarchySpec`."""
    period_style, period_char, period_votes = infer_book_period_style(program, scan_grays)
    # Upgrade period detection with whole-book exemplar 2D topology when target-page sample has low votes!
    if whole_book_census is not None and exemplar_grays:
        local_votes = sum(int(v) for v in period_votes.values()) if isinstance(period_votes, dict) else 0
        if local_votes < 5:
            wb_period = probe_exemplar_period_style(exemplar_grays, whole_book_census)
            if wb_period is not None:
                period_style, period_char, period_votes = wb_period
    has_circled_fn = _detect_circled_footnotes(program) or (
        whole_book_census is not None and whole_book_census.footnote_marker_style == "circled"
    )
    parities = (
        printed_parity
        if printed_parity is not None
        else _infer_book_printed_parities(program, float(template.trim_height_bp))
    )
    geom = (
        rule_geom
        if rule_geom is not None
        else _analyze_book_rule_geometry(program, scan_grays, parities)
    )

    # Seed defaults directly from objective pixel-measured header/footer/divider geometry!
    hdr_rule_default = str(geom.get("header_rule_style") or "none")
    hdr_odd_default = str(geom.get("header_odd_align") or "right")
    hdr_even_default = str(geom.get("header_even_align") or "left")
    ftr_present_default = bool(geom.get("footer_present", False))
    ftr_odd_default = str(geom.get("footer_odd_align") or "right")
    ftr_even_default = str(geom.get("footer_even_align") or "left")
    ftr_dec_default = str(geom.get("footer_decoration") or "plain")
    if geom.get("source") == "whole_book_census":
        has_body_dividers = float(geom.get("body_divider_rule_frac", 0.0)) >= 0.35
    else:
        has_body_dividers = int(geom.get("body_divider_rule_pages", 0)) >= max(
            2, (int(geom.get("pages_analyzed", 1)) + 1) // 2
        )

    has_slanted_ineq = _detect_slanted_inequalities(program)
    default_pg = _book_default_page_geometry(template, geom, program=program)

    default_spec = BookHierarchySpec(
        period_style=period_style,
        period_char=period_char,  # type: ignore[arg-type]
        ineq_style="slanted" if has_slanted_ineq else "flat",
        bold_vector_style=inferred_fonts.math_bold_vector_style,  # type: ignore[arg-type]
        figure_caption_font_role=inferred_fonts.caption_cjk_role,  # type: ignore[arg-type]
        figure_caption_bold=(inferred_fonts.caption_cjk_role == "heading"),
        page_geometry=default_pg,
        header=HeaderMasterSpec(
            present=True,
            has_folio=not ftr_present_default,
            odd_align=hdr_odd_default,  # type: ignore[arg-type]
            even_align=hdr_even_default,  # type: ignore[arg-type]
            rule_style=hdr_rule_default,  # type: ignore[arg-type]
            font_role=inferred_fonts.header_cjk_role,  # type: ignore[arg-type]
        ),
        footer=FooterMasterSpec(
            present=ftr_present_default,
            odd_align=ftr_odd_default,  # type: ignore[arg-type]
            even_align=ftr_even_default,  # type: ignore[arg-type]
            decoration=ftr_dec_default,  # type: ignore[arg-type]
        ),
        example_block=ExampleBlockSpec(
            has_top_rule=has_body_dividers,
            has_bottom_rule=has_body_dividers,
        ),
        indent_quote=IndentQuoteSpec(font_role=inferred_fonts.quote_cjk_role),  # type: ignore[arg-type]
        table_block=TableBlockSpec(
            caption_font_role=inferred_fonts.caption_cjk_role,  # type: ignore[arg-type]
            note_font_role=inferred_fonts.footnote_cjk_role,  # type: ignore[arg-type]
        ),
        footnote=FootnoteSpec(
            font_role=inferred_fonts.footnote_cjk_role,  # type: ignore[arg-type]
            marker_style="circled" if has_circled_fn else "arabic",
        ),
    )

    detail_sheet: np.ndarray | None = None
    if whole_book_census is not None and exemplar_grays:
        sheet, hf_sheet = build_whole_book_visual_boards(exemplar_grays, whole_book_census)
        detail_sheet = build_whole_book_detail_crops(exemplar_grays, whole_book_census)
        if boards_output_dir is not None:
            if sheet is not None:
                cv2.imwrite(str(boards_output_dir / "whole_book_contact.png"), sheet)
            if hf_sheet is not None:
                cv2.imwrite(str(boards_output_dir / "whole_book_hf.png"), hf_sheet)
            if detail_sheet is not None:
                cv2.imwrite(str(boards_output_dir / "whole_book_details.png"), detail_sheet)
    else:
        sheet = _build_contact_sheet(scan_grays, max_pages=4, printed_parity=parities)
        hf_sheet = _build_header_footer_zoom_sheet(scan_grays, max_pages=4, printed_parity=parities)

    if sheet is None or not vlm_is_configured(vlm_config):
        return default_spec

    imgs = [sheet]
    if hf_sheet is not None:
        imgs.append(hf_sheet)
    if detail_sheet is not None:
        imgs.append(detail_sheet)

    census_banner = ""
    if whole_book_census is not None:
        census_banner = (
            f"WHOLE-BOOK CENSUS COVERAGE: scanned {whole_book_census.pages_scanned} strided odd/even spread pages "
            f"across the ENTIRE {whole_book_census.total_pages}-page book ({whole_book_census.scan_seconds:.1f}s)!\n"
            f"- Whole-book archetype distribution: {whole_book_census.archetype_counts}\n"
            f"- Selected diverse whole-book exemplar pages shown in Image 1: {whole_book_census.exemplar_roles}\n"
            f"- Image 3 (when present) shows crisp native-resolution zoomed details of tables, footnotes, quotes, openers, and theorems!\n"
        )

    prompt = (
        "You are a Master Book Designer & Typographic Architect.\n"
        "Inspect Image 1 (stratified exemplar pages sampled across the ENTIRE BOOK, labeled with TRUE PRINTED ODD/EVEN parity & archetype role), "
        "Image 2 (high-res mirrored ODD/EVEN TOP/BOTTOM header & footer zoom strips)"
        + (", and Image 3 (crisp native-res fine-detail crops of tables, footnotes, indented quotes, openers & theorems).\n" if detail_sheet is not None else ".\n")
        + "Your ONLY job is to infer ONE BOOK-WIDE LOCKED HIERARCHY & STYLE CONTRACT so EVERY page in the book obeys the EXACT SAME typographic system!\n\n"
        + census_banner
        + f"Measured Objective Facts (pixel-verified across {geom.get('pages_analyzed')} pages — DO NOT contradict!):\n"
        f"- Trim size: {template.trim_width_bp:.1f}pt x {template.trim_height_bp:.1f}pt | Body size: {template.body_size_pt:.1f}pt, pitch: {template.body_leading_pt:.1f}pt\n"
        f"- Book-wide mirrored margin reference (measured median across odd/even pages): "
        f"inner(gutter)={default_pg.margin_inner_pt:.1f}pt, outer(fore-edge)={default_pg.margin_outer_pt:.1f}pt, "
        f"top={default_pg.margin_top_pt:.1f}pt, bottom={default_pg.margin_bottom_pt:.1f}pt "
        f"(choose ONE visually harmonious book-wide `page_geometry` applied to EVERY page; keep `margin_inner_pt != margin_outer_pt` whenever odd/even pages visibly differ in left/right binding margins!)\n"
        f"- Period topology (2D verified {period_votes}): `{period_style}` (`{period_char}`)\n"
        f"- Footnote markers detected: `{'circled (①②③)' if has_circled_fn else 'arabic (123)'}`\n"
        f"- Math bold vectors: `{inferred_fonts.math_bold_vector_style}`\n"
        f"- Header rule geometry (pixel-measured {geom.get('header_rule_votes')}, conf={geom.get('header_rule_confidence')}): `{hdr_rule_default}` "
        f"(odd_align={geom.get('header_odd_align')}, even_align={geom.get('header_even_align')})\n"
        f"- Bottom footer folio (pixel-measured): present=`{ftr_present_default}`, "
        f"odd_align={geom.get('footer_odd_align')}, even_align={geom.get('footer_even_align')}, "
        f"decoration_hint=`{ftr_dec_default}` (votes={geom.get('footer_decoration_votes')}; verify flanking dots `· 25 ·` / dashes `- 25 -` directly on Image 2!)\n"
        f"- Body full-width open horizontal divider rules detected on {geom.get('body_divider_rule_pages')}/{geom.get('pages_analyzed')} pages "
        f"({'LIKELY top/bottom rules around examples!' if has_body_dividers else 'no recurring full-width body divider rules'})\n\n"
        "Carefully observe ALL pages jointly and return ONLY ONE strict JSON object with these exact fields:\n"
        "{\n"
        '  "book_genre": "<concise genre>",\n'
        '  "body_indent_em": 2.0,\n'
        '  "body_justify": true,\n'
        '  "body_leading_scale": 1.0,\n'
        '  "paragraph_gap_em": 0.0,\n'
        '  "ineq_style": "slanted|flat",\n'
        '  "figure_caption_bold": false,\n'
        '  "page_geometry": {\n'
        f'    "margin_inner_pt": {default_pg.margin_inner_pt:.1f},\n'
        f'    "margin_outer_pt": {default_pg.margin_outer_pt:.1f},\n'
        f'    "margin_top_pt": {default_pg.margin_top_pt:.1f},\n'
        f'    "margin_bottom_pt": {default_pg.margin_bottom_pt:.1f},\n'
        f'    "header_ascent_pt": {default_pg.header_ascent_pt:.1f},\n'
        f'    "footer_descent_pt": {default_pg.footer_descent_pt:.1f}\n'
        "  },\n"
        '  "header": {\n'
        '    "present": true,\n'
        '    "has_folio": false,\n'
        '    "odd_align": "left|center|right|split",\n'
        '    "even_align": "left|center|right|split",\n'
        '    "rule_style": "none|full_below|flanking_short|double_below|box_frame",\n'
        '    "font_role": "body|heading",\n'
        '    "size_pt": 8.0\n'
        "  },\n"
        '  "footer": {\n'
        '    "present": false,\n'
        '    "odd_align": "left|center|right",\n'
        '    "even_align": "left|center|right",\n'
        '    "decoration": "plain|dots|dashes|brackets",\n'
        '    "size_pt": 9.0\n'
        "  },\n"
        '  "h1": {"font_role": "heading", "bold": true, "size_pt": 14.0, "align": "center|left", "indent_em": 0.0, "space_above_em": 1.2, "space_below_em": 0.8, "tracking_em": 0.2},\n'
        '  "h2": {"font_role": "heading", "bold": true, "size_pt": 11.5, "align": "left|center", "indent_em": 2.0, "space_above_em": 0.85, "space_below_em": 0.4, "tracking_em": 0.0},\n'
        '  "h3": {"font_role": "heading", "bold": true, "size_pt": 10.5, "align": "left|center", "indent_em": 2.0, "space_above_em": 0.6, "space_below_em": 0.3, "tracking_em": 0.0},\n'
        '  "theorem_box": {"stroke_pt": 0.65, "fill_luma": 255, "radius_pt": 0.0, "inset_x_pt": 9.5, "inset_y_pt": 7.5, "title_font_role": "heading", "title_bold": true, "space_v_em": 0.45},\n'
        '  "theorem_inline": {"whole_bold": true, "font_role": "heading", "indent_em": 2.0, "space_above_em": 0.45, "space_below_em": 0.35},\n'
        '  "example_block": {"has_top_rule": false, "has_bottom_rule": false, "rule_pt": 0.5, "lead_font_role": "heading", "lead_bold": true, "space_v_em": 0.45},\n'
        '  "proof_block": {"lead_font_role": "heading", "lead_bold": true, "qed_style": "solid_square|hollow_square|none"},\n'
        '  "sidebar_wrap": {"stroke_pt": 0.65, "shadow_pt": 4.2, "fill_luma": 255, "font_role": "body", "size_pt": 8.8, "default_width_pct": 38.0},\n'
        '  "quote_box": {"stroke_pt": 0.65, "fill_luma": 255, "font_role": "secondary", "size_pt": 9.5, "inset_pt": 9.0},\n'
        '  "indent_quote": {"font_role": "secondary", "size_pt": 9.8, "left_indent_em": 2.0, "right_indent_em": 0.0, "first_line_indent_em": 2.0, "space_v_em": 0.45},\n'
        '  "callout_box": {"fill_luma": 246, "stroke_pt": 0.5, "accent_left_pt": 0.0, "radius_pt": 0.0, "font_role": "body", "size_pt": 9.2, "inset_x_pt": 9.0, "inset_y_pt": 6.5},\n'
        '  "table_block": {"font_role": "body", "size_pt": 8.4, "caption_font_role": "heading|body", "caption_size_pt": 9.0, "note_font_role": "body|fangsong|secondary", "note_size_pt": 8.0, "note_align": "left|center", "note_indent_em": 2.0, "space_v_em": 0.5},\n'
        '  "exercise_block": {"font_role": "body", "size_pt": 9.2, "indent_em": 2.0, "leading_scale": 0.92, "spacing_em": 0.45},\n'
        '  "footnote": {"separator_pct": 30.0, "font_role": "body|fangsong|secondary", "size_pt": 8.2, "indent_em": 2.0, "marker_style": "circled|arabic"},\n'
        '  "notes": "<1-2 concise sentences summarizing key cross-page layout patterns>"\n'
        "}\n"
        "IMPORTANT:\n"
        "- Set ONE visually balanced book-wide `page_geometry` (applied identically to EVERY page with odd/even `margin_inner_pt` <-> `margin_outer_pt` mirroring; keep `header_ascent_pt` & `footer_descent_pt` close to the measured reference so headers sit high near the top edge and folios sit low near the bottom edge!).\n"
        f"- 300-DPI Font Forensic Arbiter ALREADY measured per-role scripts on zoomed crops: header=`{inferred_fonts.header_cjk_role}`, footnote/source-note=`{inferred_fonts.footnote_cjk_role}`, fig/table caption=`{inferred_fonts.caption_cjk_role}`, blockquote=`{inferred_fonts.quote_cjk_role}`! Honor these exact per-role scripts (`header.font_role`, `footnote.font_role`, `table_block.note_font_role`, `table_block.caption_font_role`, `figure_caption_font_role`, `indent_quote.font_role`) unless Image 2/3 unmistakably contradicts them!\n"
        "- Pay close attention to ALIGNMENT & INDENTATION across Image 1 & Image 3: check whether `h1`/`h2`/`h3` headings are CENTERED (`align: \"center\"`), 2em-INDENTED (`align: \"left\", indent_em: 2.0`, common for Chinese `三、...` / `（一）...`), or FLUSH-LEFT (`align: \"left\", indent_em: 0.0`); also check `theorem_inline.indent_em` (`2.0` if theorems start indented like Chinese textbooks, `0.0` if flush-left) and `exercise_block.indent_em` (`2.0` if numbered exercises start indented, `0.0` if flush-left)!\n"
        "- Honor the pixel-verified header `rule_style` (`flanking_short` means thin lines on the LEFT and RIGHT of the header text on the SAME baseline; `full_below` means a single continuous rule UNDERNEATH the text; `none` means no rule!).\n"
        "- Honor true PRINTED ODD vs PRINTED EVEN alignment! If only PRINTED ODD pages are sampled and they are right-aligned (outer margin), mirror EVEN to `left`!\n"
        "- Look at whether example blocks (`1.41 例`, `3.80 例`) have thin full-width horizontal rules above and below (`has_top_rule: true, has_bottom_rule: true`).\n"
        "- Inspect math inequalities on Image 1 & Image 3 for `ineq_style`: Chinese GB math/science textbooks use slanted `⩽`/`⩾` (`\"slanted\"`), while Western/US/horizontal-bar textbooks use flat `≤`/`≥` (`\"flat\"`)!\n"
        "- Keep `body_leading_scale` at `1.0` (exact line pitch is ALREADY optically measured from the scan; do NOT inflate it!).\n"
        "- Look at whether proof ends have a SOLID black square (`solid_square`), hollow square, or none."
    )
    raw = call_mllm_vision(prompt, imgs, vlm_config, max_tokens=1800, temperature=0.0)
    if not raw:
        return default_spec
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return default_spec
    try:
        data = json.loads(m.group(0))
        # Always enforce objectively pixel-measured physical facts!
        data["period_style"] = period_style
        data["period_char"] = period_char
        data["ineq_style"] = "slanted" if (has_slanted_ineq or data.get("ineq_style") == "slanted") else "flat"
        data["bold_vector_style"] = inferred_fonts.math_bold_vector_style
        # Honor 300-DPI Font Forensic Arbiter's zoomed role-font classifications!
        if inferred_fonts.source == "mllm_arbitrated":
            data["figure_caption_font_role"] = inferred_fonts.caption_cjk_role
            data["figure_caption_bold"] = inferred_fonts.caption_cjk_role == "heading"
            if isinstance(data.get("header"), dict):
                data["header"]["font_role"] = inferred_fonts.header_cjk_role
            if isinstance(data.get("footnote"), dict):
                data["footnote"]["font_role"] = inferred_fonts.footnote_cjk_role
            if isinstance(data.get("table_block"), dict):
                data["table_block"]["note_font_role"] = inferred_fonts.footnote_cjk_role
                data["table_block"]["caption_font_role"] = inferred_fonts.caption_cjk_role
            if isinstance(data.get("indent_quote"), dict):
                data["indent_quote"]["font_role"] = inferred_fonts.quote_cjk_role
        if isinstance(data.get("footnote"), dict):
            data["footnote"]["marker_style"] = (
                "circled" if has_circled_fn else data["footnote"].get("marker_style", "arabic")
            )
        if isinstance(data.get("header"), dict):
            if float(geom.get("header_rule_confidence", 0.0)) >= 0.80:
                data["header"]["rule_style"] = hdr_rule_default
            if geom.get("header_odd_align") and geom.get("header_even_align"):
                data["header"]["odd_align"] = geom["header_odd_align"]
                data["header"]["even_align"] = geom["header_even_align"]
            elif geom.get("header_odd_align") == "right" and not geom.get("header_even_align"):
                data["header"]["odd_align"] = "right"
                if data["header"].get("even_align") == "right":
                    data["header"]["even_align"] = "left"
        if isinstance(data.get("footer"), dict):
            if geom.get("source") == "whole_book_census":
                data["footer"]["present"] = ftr_present_default
            if geom.get("footer_odd_align") and geom.get("footer_even_align"):
                data["footer"]["odd_align"] = geom["footer_odd_align"]
                data["footer"]["even_align"] = geom["footer_even_align"]
            elif geom.get("footer_odd_align") == "right" and not geom.get("footer_even_align"):
                data["footer"]["odd_align"] = "right"
                if data["footer"].get("even_align") == "right":
                    data["footer"]["even_align"] = "left"
            if ftr_dec_default in ("dots", "dashes", "brackets"):
                data["footer"]["decoration"] = ftr_dec_default
        if isinstance(data.get("example_block"), dict) and has_body_dividers:
            # Objectively detected recurring full-width open horizontal rules in body -> enable top/bottom example rules!
            data["example_block"]["has_top_rule"] = True
            data["example_block"]["has_bottom_rule"] = True
        spec = BookHierarchySpec.model_validate(data)
        spec = spec.model_copy(
            update={
                "page_geometry": _clamp_page_geometry(
                    spec.page_geometry, float(template.trim_width_bp), float(template.trim_height_bp)
                )
            }
        )
        _append_trace(
            trace_file,
            {
                "stage": "hierarchy_spec_inferred",
                "genre": spec.book_genre,
                "page_geometry": spec.page_geometry.model_dump(),
                "rule_geom": geom,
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
    bare_math_leaks = len(re.findall(r"\b(?:quad|qquad|frac\(|overline\(|limits\(|plus\.o|noindent)\b", ext_all))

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
    sc -= 1.5 * tel.char_overlap_collisions
    sc -= 12.0 * len(tel.missing_lines)
    sc -= 15.0 * len(tel.missing_formulas)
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
    *,
    rule_geom: dict[str, Any] | None = None,
    trim_w_bp: float = 455.0,
    trim_h_bp: float = 650.0,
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
        "2. Systematic vertical tightness/looseness across ALL pages (`body_leading_scale` in `[0.84, 1.22]`) or systematic page margin balance (`page_geometry`: `margin_inner_pt`, `margin_outer_pt`, `margin_top_pt`, `margin_bottom_pt`).\n"
        "3. Book-wide heading/theorem/exercise alignment & indentation (`h1`/`h2`/`h3` `align` & `indent_em`, `theorem_inline.indent_em`, `exercise_block.indent_em`) and example top/bottom rules.\n"
        "(Do NOT weaken bold theorem titles or flip a solid QED square to hollow based on downscaled pages!)\n\n"
        f"Current `BookHierarchySpec`:\n```json\n{spec.model_dump_json(indent=2)}\n```\n\n"
        "Return ONLY a JSON object with keys to update (or `{}` if book-wide styling already matches cleanly!). "
        "You may include ONLY top-level keys from `body_leading_scale`, `page_geometry`, `header`, `footer`, `example_block`, `h1`, `h2`, `h3`, `theorem_inline`, `exercise_block`."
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
            "page_geometry",
            "header",
            "footer",
            "example_block",
            "h1",
            "h2",
            "h3",
            "theorem_inline",
            "exercise_block",
        }
        changed: dict[str, Any] = {}
        for k, v in patch.items():
            if k not in allowed or v is None:
                continue
            if k == "body_leading_scale":
                fv = max(0.90, min(1.06, float(v)))
                cur[k] = fv
                changed[k] = fv
            elif isinstance(v, dict) and isinstance(cur.get(k), dict):
                v_clean = {sk: sv for sk, sv in v.items() if sv is not None}
                # Never overwrite high-confidence pixel-verified header/footer geometry on downscaled sheets!
                if k == "header" and rule_geom is not None:
                    v_clean.pop("font_role", None)
                    if float(rule_geom.get("header_rule_confidence", 0.0)) >= 0.80:
                        v_clean.pop("rule_style", None)
                    if rule_geom.get("header_odd_align") and rule_geom.get("header_even_align"):
                        v_clean.pop("odd_align", None)
                        v_clean.pop("even_align", None)
                if k == "footer" and rule_geom is not None:
                    if rule_geom.get("source") == "whole_book_census":
                        v_clean.pop("present", None)
                    if rule_geom.get("footer_odd_align") and rule_geom.get("footer_even_align"):
                        v_clean.pop("odd_align", None)
                        v_clean.pop("even_align", None)
                    if rule_geom.get("footer_decoration") in ("dots", "dashes", "brackets"):
                        v_clean.pop("decoration", None)
                if v_clean:
                    cur[k].update(v_clean)
                    changed[k] = v_clean
        if not changed:
            return spec
        new_spec = BookHierarchySpec.model_validate(cur)
        new_spec = new_spec.model_copy(
            update={"page_geometry": _clamp_page_geometry(new_spec.page_geometry, trim_w_bp, trim_h_bp)}
        )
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
    source_pdf: str | Path | None = None,
    whole_book_census: WholeBookCensus | None = None,
    book_spec_cache: str | Path | None = None,
    enable_table_subinspector: bool = True,
) -> HierarchicalVLMResult:
    """Execute the BookRecon v15 Whole-Book Hierarchy Constrained VLM Engine end-to-end (ZERO Red/Blue Diff!)."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    asset_dir = out / "assets"
    asset_dir.mkdir(exist_ok=True)
    trace_file = out / "trace.jsonl"
    if trace_file.exists():
        trace_file.unlink()

    cache_dir = Path(book_spec_cache).resolve() if book_spec_cache is not None else None
    spec_cache_hit = False

    # Stage 0A: Whole-Book Layout Census (scans entire book PDF in ~2-4s -> eliminates single-page blindness!)
    census = whole_book_census
    census_path: Path | None = None
    if census is None and cache_dir is not None and (cache_dir / "whole_book_census.json").is_file():
        try:
            census = WholeBookCensus.model_validate_json(
                (cache_dir / "whole_book_census.json").read_text(encoding="utf-8")
            )
        except Exception:  # noqa: BLE001
            census = None
    if census is None and source_pdf is not None and Path(source_pdf).is_file():
        census = scan_whole_book_census(source_pdf)
    if census is not None:
        census_path = out / "whole_book_census.json"
        census_path.write_text(census.model_dump_json(indent=2), encoding="utf-8")
        _append_trace(
            trace_file,
            {
                "stage": "whole_book_census",
                "total_pages": census.total_pages,
                "pages_scanned": census.pages_scanned,
                "scan_seconds": census.scan_seconds,
                "parity_flip": census.printed_parity_flip,
                "header_rule_style": census.header_rule_style,
                "footer_decoration": census.footer_decoration,
                "footnote_marker_style": census.footnote_marker_style,
                "exemplar_roles": {str(k): v for k, v in census.exemplar_roles.items()},
            },
        )

    # Check if a locked Book Design System already exists in `book_spec_cache` (zero-drift cross-chapter reuse!)
    cached_spec: BookHierarchySpec | None = None
    cached_fonts: InferredFontPalette | None = None
    if (
        cache_dir is not None
        and (cache_dir / "hierarchy_spec.json").is_file()
        and (cache_dir / "font_palette.json").is_file()
    ):
        try:
            cached_spec = BookHierarchySpec.model_validate_json(
                (cache_dir / "hierarchy_spec.json").read_text(encoding="utf-8")
            )
            cached_fonts = InferredFontPalette.model_validate_json(
                (cache_dir / "font_palette.json").read_text(encoding="utf-8")
            )
            spec_cache_hit = True
            _append_trace(trace_file, {"stage": "book_spec_cache_hit", "cache_dir": str(cache_dir)})
        except Exception:  # noqa: BLE001
            cached_spec = None
            cached_fonts = None

    # Render 6 whole-book exemplar pages ONLY when we need to infer the design system (not on cache hit)
    exemplar_grays: dict[int, np.ndarray] = {}
    if not spec_cache_hit and census is not None and source_pdf is not None and Path(source_pdf).is_file():
        exemplar_grays = render_whole_book_exemplars(source_pdf, census, dpi=240.0)

    # Stage 0B: Multi-Script Font Catalog + S4/Visual Font Arbitration (grounded across whole-book exemplars!)
    base_palette = build_typst_palette(template)
    if cached_fonts is not None:
        inferred_fonts = cached_fonts
        catalog = discover_multiscript_catalog()
    else:
        s4_hint: dict[str, Any] = {
            "family": base_palette.songti_family,
            "tracking_em": float(program.spec.styles["body"].tracking_em) if "body" in program.spec.styles else 0.0,
        }
        font_scan_pool = {**exemplar_grays, **scan_grays} if exemplar_grays else scan_grays
        inferred_fonts, catalog = infer_book_font_palette_mllm(
            program,
            font_scan_pool,
            out,
            vlm_config=vlm_config,
            s4_hint=s4_hint,
        )
    palette = _merge_inferred_fonts_into_palette(base_palette, inferred_fonts, catalog)
    (out / "font_palette.json").write_text(inferred_fonts.model_dump_json(indent=2), encoding="utf-8")

    pw_def = float(template.trim_width_bp)
    ph_def = float(template.trim_height_bp)

    # Objective book-wide printed parity & header/footer/divider geometry metrology!
    local_parities = _infer_book_printed_parities(program, ph_def)
    if census is not None:
        all_target_pnums = set(scan_grays.keys()) | {int(pg["page_number"]) for pg in program.content.get("pages", [])}
        printed_parities = {pnum: census.is_printed_odd(pnum) for pnum in all_target_pnums}
    else:
        printed_parities = local_parities

    local_rule_geom = _analyze_book_rule_geometry(program, scan_grays, printed_parities)
    if census is not None:
        rule_geom = census.to_rule_geom_dict()
        # Preserve exact pixel-verified per-target-page `page_has_header` (catches target-page openers!)
        merged_hdr_presence = dict(rule_geom.get("page_has_header", {}))
        merged_hdr_presence.update(local_rule_geom.get("page_has_header", {}))
        rule_geom["page_has_header"] = merged_hdr_presence
    else:
        rule_geom = local_rule_geom

    # Stage 1: Whole-Book Cross-Page Hierarchy Inversion -> Locked `BookHierarchySpec` + `book_theme.typ`
    if cached_spec is not None:
        spec = cached_spec
    else:
        spec = infer_book_hierarchy_spec(
            program,
            scan_grays,
            template,
            inferred_fonts,
            vlm_config,
            trace_file,
            printed_parity=printed_parities,
            rule_geom=rule_geom,
            whole_book_census=census,
            exemplar_grays=exemplar_grays or None,
            boards_output_dir=out,
        )
    spec_path = out / "hierarchy_spec.json"
    spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    theme_typ = compile_book_theme_typst(spec, palette, template, program, inferred_fonts=inferred_fonts)
    theme_path = out / "book_theme.typ"
    theme_path.write_text(theme_typ, encoding="utf-8")

    # Persist reusable book design system to `book_spec_cache` if newly inferred
    if cache_dir is not None and not spec_cache_hit:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "hierarchy_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        (cache_dir / "font_palette.json").write_text(inferred_fonts.model_dump_json(indent=2), encoding="utf-8")
        (cache_dir / "book_theme.typ").write_text(theme_typ, encoding="utf-8")
        if census is not None:
            (cache_dir / "whole_book_census.json").write_text(census.model_dump_json(indent=2), encoding="utf-8")

    bold_vec_hint = (
        "Use solid bold upright math letters (`bold(upright(R))`, `bold(upright(F))`, `bold(upright(C))`) — NOT blackboard `RR`/`CC`."
        if spec.bold_vector_style == "bold_upright"
        else "Use blackboard double-struck math letters (`RR`, `CC`, `NN`, `ZZ`) where shown in the scan."
    )
    period_hint = (
        f"Book Period Convention (2D verified): ALWAYS use `{spec.period_char}` for Chinese sentence-ending periods "
        "(keep decimal points like `3.14` intact)."
    )

    # Prepare per-page state using ONE locked book-wide `spec.page_geometry` (mirrored for ODD vs EVEN — zero per-page margin jitter!)
    def _apply_book_master_margins(st_dict: dict[str, Any], pg_spec: PageGeometrySpec) -> None:
        is_o = bool(st_dict["is_odd"])
        st_dict["m_l"] = pg_spec.margin_inner_pt if is_o else pg_spec.margin_outer_pt
        st_dict["m_r"] = pg_spec.margin_outer_pt if is_o else pg_spec.margin_inner_pt
        st_dict["m_top"] = pg_spec.margin_top_pt
        st_dict["m_bot"] = pg_spec.margin_bottom_pt
        st_dict["hdr_asc"] = pg_spec.header_ascent_pt
        st_dict["ftr_desc"] = pg_spec.footer_descent_pt

    tables_subinspected = 0
    page_states: list[dict[str, Any]] = []
    for prog_page in program.content.get("pages", []):
        pnum = int(prog_page["page_number"])
        scan_g = scan_grays.get(pnum)
        if scan_g is None:
            continue
        pw = float(prog_page.get("width_bp", pw_def))
        ph = float(prog_page.get("height_bp", ph_def))
        is_odd = printed_parities.get(pnum, (pnum % 2) == 1)
        pg_locked = _clamp_page_geometry(spec.page_geometry, pw, ph)
        m_l = pg_locked.margin_inner_pt if is_odd else pg_locked.margin_outer_pt
        m_r = pg_locked.margin_outer_pt if is_odd else pg_locked.margin_inner_pt
        m_top = pg_locked.margin_top_pt
        m_bot = pg_locked.margin_bottom_pt
        hdr_asc = pg_locked.header_ascent_pt
        ftr_desc = pg_locked.footer_descent_pt
        body_h = max(120.0, ph - m_top - m_bot)

        # Stage 1.5: Dedicated 300-DPI Complex Table Sub-Inspector (triggers on empty or >=8-column tables!)
        prebuilt_tables: dict[int, tuple[str, list[str]]] = {}
        nt_blocks = prog_page.get("nontext_blocks", []) or []
        n_tbls_on_page = sum(1 for nt in nt_blocks if nt.get("kind") == "table")
        if enable_table_subinspector and n_tbls_on_page > 0 and vlm_is_configured(vlm_config):
            for nt_idx, nt in enumerate(nt_blocks):
                if nt.get("kind") != "table":
                    continue
                t_rows = nt.get("table_rows") or []
                max_cols = max((sum(int(c.get("colspan", 1) or 1) for c in r) for r in t_rows), default=0)
                if not t_rows or max_cols >= 8:
                    bx0, by0, bx1, by1 = (float(v) for v in nt["bbox_bp"])
                    tbl_spec = extract_complex_table_from_scan(
                        scan_g,
                        (bx0, by0, bx1, by1),
                        pw,
                        ph,
                        vlm_config,
                        caption_hint=str(nt.get("caption", "") or ""),
                        note_hint=str(nt.get("note", "") or ""),
                    )
                    if tbl_spec is not None and tbl_spec.rows:
                        snippet, plain_txts = emit_complex_table_typst(
                            tbl_spec,
                            n_tables_on_page=n_tbls_on_page,
                            box_height_bp=max(0.0, by1 - by0),
                        )
                        prebuilt_tables[nt_idx] = (snippet, plain_txts)
                        tables_subinspected += 1
                        _append_trace(
                            trace_file,
                            {
                                "stage": "complex_table_subinspected",
                                "page": pnum,
                                "table_index": nt_idx,
                                "n_cols": tbl_spec.n_cols,
                                "n_rows": len(tbl_spec.rows),
                                "n_header_rows": tbl_spec.n_header_rows,
                                "style": tbl_spec.table_style,
                                "caption": tbl_spec.caption[:60],
                            },
                        )

        manifest_txt, ref_cjk, ref_lines = _build_page_reference_manifest(
            prog_page,
            palette,
            asset_dir,
            body_h,
            prebuilt_tables=prebuilt_tables or None,
            expected_body_x0=m_l,
        )
        ref_formulas = [
            str(ln.get("text", "")).strip()
            for ln in (prog_page.get("lines", []) or [])
            if len(str(ln.get("text", "")).strip()) >= 6
            and (
                ln.get("is_formula")
                or len(re.findall(r"(?:\\frac|\\lim|\\int|\\sum|=|->|~|β|α|λ|≤|≥|⩽|⩾|\$)", str(ln.get("text", "")))) >= 2
            )
        ]
        expected_figs = re.findall(r'"(assets/[^"]+\.(?:pdf|png))"', manifest_txt)
        expected_tables = len(re.findall(r"\[TABLE #\d+\]", manifest_txt))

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
                "expected_tables": expected_tables,
                "p_work": p_work,
                "best_body": None,
                "best_setup": None,
                "best_tel": None,
                "best_score": -1e9,
                "best_panel": None,
                "cur_body": None,
                "cur_tel": None,
                "cur_panel": None,
                "done": False,
            }
        )

    def _compile_page_candidate(
        st: dict[str, Any],
        cand_raw: str,
        cur_theme_typ: str,
        rnd: int,
        allow_micro_fit: bool = False,
    ) -> tuple[str | None, str | None, TypstCompileResult | None, int]:
        cand_body, violations, s_err = enforce_page_hierarchy_constraints(
            cand_raw,
            period_char=spec.period_char,
            slanted_ineq=(spec.ineq_style == "slanted"),
        )
        if s_err or not cand_body:
            _append_trace(trace_file, {"stage": "page_rejected", "page": st["pnum"], "round": rnd, "error": s_err})
            return None, None, None, violations

        for c_try in range(3):
            # Deterministic zero-token loop for Typst `unknown variable: px/ax/xOy` math adjacency errors
            for _det_try in range(6):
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
                        for m_sc, t_sc, f_sc in (
                            (0.93, 1.0, 1.0),
                            (0.86, 1.0, 0.92),
                            (0.80, 1.0, 0.85),
                            (0.80, 0.96, 0.78),
                            (0.75, 0.93, 0.68),
                            (0.70, 0.90, 0.56),
                        ):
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
                                fig_scale=f_sc,
                            )
                            try:
                                res_f = compile_book_typst(
                                    cur_theme_typ + "\n" + setup_f + "\n" + clean_body + "\n",
                                    palette,
                                    st["p_work"],
                                    ppi=ppi,
                                )
                                if res_f.page_count == 1:
                                    res = res_f
                                    setup = setup_f
                                    _append_trace(
                                        trace_file,
                                        {
                                            "stage": "micro_leading_fit",
                                            "page": st["pnum"],
                                            "scale": m_sc,
                                            "text_scale": t_sc,
                                            "fig_scale": f_sc,
                                        },
                                    )
                                    break
                            except Exception:  # noqa: BLE001, S112
                                continue
                    return cand_body, setup, res, violations
                except Exception as exc:  # noqa: BLE001
                    err_msg = str(exc)[:500]
                    det_fixed = _auto_fix_unknown_math_var(cand_body, err_msg)
                    if det_fixed is not None and det_fixed != cand_body:
                        _append_trace(
                            trace_file,
                            {"stage": "auto_fixed_math_var", "page": st["pnum"], "error": err_msg[:120]},
                        )
                        cand_body = det_fixed
                        continue
                    _append_trace(
                        trace_file,
                        {"stage": "compile_error", "page": st["pnum"], "round": rnd, "try": c_try + 1, "error": err_msg},
                    )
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
                    cand_body, v_fix, s_err = enforce_page_hierarchy_constraints(
                        fixed,
                        period_char=spec.period_char,
                        slanted_ineq=(spec.ineq_style == "slanted"),
                    )
                    violations += v_fix
                    if s_err or not cand_body:
                        return None, None, None, violations
                    break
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
        prev_best: RelationalPageTelemetry | None = st["best_tel"]
        qa_improved_no_regress = (
            rnd >= 2
            and prev_best is not None
            and qa_defects > 0
            and sc >= st["best_score"] - 4.0
            and tel.page_count <= prev_best.page_count
            and len(tel.missing_figures) <= len(prev_best.missing_figures)
            and tel.bare_math_leaks <= prev_best.bare_math_leaks
            and tel.literal_dollar_leaks <= prev_best.literal_dollar_leaks
            and tel.cjk_recall >= prev_best.cjk_recall - 0.008
            and tel.formula_recall >= prev_best.formula_recall - 0.02
        )
        if sc > st["best_score"] or qa_improved_no_regress:
            st["best_score"] = max(sc, st["best_score"]) if qa_improved_no_regress else sc
            st["best_body"] = cand_body
            st["best_setup"] = setup
            st["best_tel"] = tel
            st["best_panel"] = panel

    # === ROUND 1: Constrained Semantic & Spatial Composition across ALL pages ===
    for st in page_states:
        fig_note = (
            f"REQUIRED VECTOR FIGURE ASSETS ON THIS PAGE (MUST place with `#side-figure`, `#figure-row`, or `#block-figure` matching exact relative position on scan!): {st['expected_figs']}\n"
            if st["expected_figs"]
            else ""
        )
        tbl_note = (
            f"REQUIRED TABLES ON THIS PAGE: {st['expected_tables']} prebuilt `#table-block` snippet(s) provided below — REUSE VERBATIM!\n"
            if st["expected_tables"] > 0
            else ""
        )
        hdr_presence_note = (
            "IMPORTANT: Pixel inspection confirmed THIS PAGE HAS NO RUNNING HEADER (chapter/section opener) -> DO NOT emit `#header-slot[...]`!\n"
            if rule_geom.get("page_has_header", {}).get(st["pnum"]) is False
            else ""
        )
        prompt_r1 = (
            f"You are a Master Book Typesetter reconstructing PDF page {st['pnum']} "
            f"(TRUE printed parity: {'ODD' if st['is_odd'] else 'EVEN'}) under a LOCKED BOOK HIERARCHY CONTRACT.\n"
            "Inspect the clean ORIGINAL SCAN image carefully.\n"
            "Your job is NOT to invent fonts/margins/spacing — all typography is ALREADY LOCKED in `book_theme.typ`!\n"
            "Your job is strictly FOUR things:\n"
            "  A. Classify EVERY block into its exact book-wide hierarchy macro (`#h1`, `#h2`, `#h3`, `#theorem-box`, `#theorem-inline`, `#example-block`, `#lead`, `#indent-quote`, `#quote-box`, `#callout-box`, `#table-block`, `#exercise-block`, `#qed`, `#fn`, `#uwave`).\n"
            "     - CRITICAL FONT DISCIPLINE: `#indent-quote[...]` switches font to SECONDARY (Kaiti/Fangsong) — use it STRICTLY for `[QUOTE-CONT]` / `[QUOTE-NEW-PAR]` archival/literary block quotations! NEVER wrap normal Songti prose or math exercise sub-items `(1)(2)(3)` in `#indent-quote` (write math sub-items as ordinary paragraphs inside `#exercise-block` — they automatically get 2em first-line indent in Songti!).\n"
            "  B. STRICT PARAGRAPH-LEVEL INDENTATION & ALIGNMENT (honor the measured paragraph-start tags below — ZERO exceptions!):\n"
            "     - `[PAR-INDENT-2em]` -> NORMAL 2em-indented paragraph/example/proof/exercise start (`#lead[例 9] ...`, `#lead[解] ...`, `我们知道…`, `设 A, B…`, `据图 3-2 可知…`, `第一，…`, `1. …`–`14. …`). NEVER wrap `[PAR-INDENT-2em]` paragraphs in `#noindent[...]`! Just write them as plain paragraphs (separated by blank lines) and Typst applies the locked 2em first-line indent automatically! For `[PAR-INDENT-2em]` headings (`三、平面曲线的弧长`, `三、扩军任务的分配`, `（一）…`), pass `align: left, indent: 2em` (e.g. `#h2(align: left, indent: 2em)[...]`, `#h3(indent: 2em)[...]`)!\n"
            "     - `[PAR-FLUSH-0em]` -> TRUE flush-left 0em paragraph/continuation start (page-top continuation OR post-equation continuation like `给出，其中…`, `从而所求的弧长为`, `因此，所求弧长为`, `由此可知…`, `所以，…`). Wrap ONLY `[PAR-FLUSH-0em]` paragraphs (merging any untagged wrapped lines below them) in ONE `#noindent[...]`! Remember: in Typst a display equation `$ ... $` starts a NEW paragraph, so ANY `[PAR-FLUSH-0em]` prose line immediately after `$ ... $` MUST be wrapped in `#noindent[...]`!\n"
            "     - `[QUOTE-CONT]` -> Page-top continuation of an indented secondary-font (Kaiti) blockquote -> MUST sit INSIDE `#indent-quote[#noindent[...] ...]` so it renders in Kaiti at the 2em left edge (NOT outside in Songti, and NOT 4em!). `[QUOTE-NEW-PAR]` -> normal new paragraph INSIDE `#indent-quote[...]` (NO `#noindent`, so it gets 2em block + 2em first-line = 4em!).\n"
            "     - `[CENTER]` -> centered heading/exercise title (`#h2(align: center)[习#h(0.6em)题#h(0.8em)6-2]`) or `#center-line[...]`! `[RIGHT]` -> `#right-line[...]`!\n"
            "     - Untagged lines -> wrapped continuation lines 2..N of the paragraph above; merge them smoothly into the SAME paragraph!\n"
            "  C. Determine EXACT 1:1 SPATIAL TOPOLOGY & FIGURE SIZES: ALWAYS pass the EXACT physical `width: <bw>pt` from `[VECTOR FIGURE #...]` into `#figure-row`, `#side-figure`, and `#block-figure` so every figure matches its original printed millimeter size 1:1 (NEVER shrink figures to tiny 50% thumbnails!). Use `#wrap-box`, `#eq-tag` (ONLY when an equation actually has a right-side tag like `(1)`!), `#two-col`/`#three-col` where present. Wrap ALL numbered exercises (`1.`–`14.` and their `(1)(2)(3)` sub-items) inside `#exercise-block[...]`!\n"
            "  D. Transcribe 100% of text, formulas, arc accents (`$arc(A B)$`, `$arc(M_(i-1) M_i)$`), upright differentials (`dif x`, `dif y`, `dif t`, `dif s`, `dif theta` — NEVER italic `d x` or `d s`!), matrices, determinants, subscripts, exact folio digits (preserve leading zeros like `094`, `097`, `098`!), and footnotes accurately (fix OCR typos you see in the scan! NEVER copy decorative header logo/stamp OCR garbles like `当代`/`晋察冀` into `#page-header[...]`; preserve wide spacing in centered titles like `习#h(0.6em)题#h(0.8em)6-2`!).\n\n"
            f"Book Spec Summary: header={spec.header.model_dump()}, footer={spec.footer.model_dump()}, "
            f"qed={spec.proof_block.qed_style}, example_rules=({spec.example_block.has_top_rule}, {spec.example_block.has_bottom_rule}).\n"
            f"{bold_vec_hint}\n{period_hint}\n{hdr_presence_note}{fig_note}{tbl_note}\n"
            f"{_THEME_API_DOC}\n\n"
            f"{st['manifest_txt']}\n\n"
            "Return ONLY the clean constrained Typst body (starting with `#header-slot[...]` / `#footer-slot[...]`, omitting `#header-slot` if the scan page has no running header) inside a ```typst ... ``` block."
        )
        raw = call_mllm_vision(prompt_r1, [st["scan_clean_bgr"]], vlm_config, max_tokens=4096, temperature=0.0)
        if not raw:
            continue
        cb, setup, cres, viol = _compile_page_candidate(st, raw, theme_typ, rnd=1, allow_micro_fit=(max_rounds <= 1))
        if cb and setup and cres and cres.page_images:
            _evaluate_and_update_state(st, cb, setup, cres, viol, rnd=1)

    # === TIER A: Cross-Page Global Book Theme Calibration (ONCE for entire book — skipped when locked cache hit!) ===
    r1_panels = [(st["pnum"], st["cur_panel"]) for st in page_states if st["cur_panel"] is not None]
    if max_rounds >= 2 and r1_panels and not spec_cache_hit:
        new_spec = _calibrate_global_hierarchy_across_pages(
            spec,
            r1_panels,
            vlm_config,
            trace_file,
            rule_geom=rule_geom,
            trim_w_bp=pw_def,
            trim_h_bp=ph_def,
        )
        if new_spec.model_dump() != spec.model_dump():
            spec = new_spec
            spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
            theme_typ = compile_book_theme_typst(spec, palette, template, program, inferred_fonts=inferred_fonts)
            theme_path.write_text(theme_typ, encoding="utf-8")
            if cache_dir is not None:
                (cache_dir / "hierarchy_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
                (cache_dir / "book_theme.typ").write_text(theme_typ, encoding="utf-8")
            for st in page_states:
                _apply_book_master_margins(st, _clamp_page_geometry(spec.page_geometry, st["pw"], st["ph"]))
                if st["cur_body"]:
                    cb, setup, cres, viol = _compile_page_candidate(st, st["cur_body"], theme_typ, rnd=1, allow_micro_fit=False)
                    if cb and setup and cres and cres.page_images:
                        # Force refresh best_score under updated global theme
                        st["best_score"] = -1e9
                        _evaluate_and_update_state(st, cb, setup, cres, viol, rnd=1)

    # === TIER B (Rounds 2..N): Per-Page Relational & Spatial Visual QA (ZERO Red/Blue Diff!) ===
    for rnd in range(2, max(1, max_rounds) + 1):
        is_final = rnd == max(1, max_rounds)
        for st in page_states:
            if st["done"] or st["cur_body"] is None or st["cur_panel"] is None or st["cur_tel"] is None:
                continue
            tel: RelationalPageTelemetry = st["cur_tel"]

            hard_issues: list[str] = []
            if tel.page_count > 1:
                hard_issues.append(
                    f"OVERFLOW: page spilled onto {tel.page_count} pages! Fit cleanly on 1 page by: (a) putting ALL equations/lines sitting beside a `#side-figure` inside its `[...]` body (not below!), (b) setting compact `fig-width: 52%` on `#figure-row` when subfigures are oversized, and (c) removing redundant blank lines (NEVER add negative #v!)."
                )
            if tel.missing_figures:
                hard_issues.append(
                    f"MISSING VECTOR FIGURE(S): {tel.missing_figures} MUST be embedded using `#side-figure(...)`, `#figure-row(...)`, or `#block-figure(...)` matching its exact relative side & width on the scan!"
                )
            if st["expected_tables"] > 0 and "#table(" not in st["cur_body"]:
                hard_issues.append(
                    f"MISSING TABLE: this page has {st['expected_tables']} prebuilt `#table-block` table(s) — embed them verbatim!"
                )
            if tel.char_overlap_collisions >= 15:
                hard_issues.append(
                    f"PHYSICAL OVERLAP: {tel.char_overlap_collisions} glyph overlap collisions detected — separate crowded/colliding blocks cleanly."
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
                "  1. HORIZONTAL ALIGNMENT & INDENTATION (CENTER vs FLUSH-LEFT vs 2em-INDENT — CHECK LINE BY LINE!): Is ANY centered heading/exercise title (like `习 题 6-2`) or centered figure source note (`资料来源：...`) wrongly left-aligned? Fix with `#h2(align: center)[...]` or `#block-figure(..., note: [...])` or `#center-line[...]`! Conversely, is ANY left-indented subheading (like `三、平面曲线的弧长`) wrongly centered? Fix with `#h2(align: left, indent: 2em)[...]` or `#h3[...]`! Is ANY page-top continuation line (including first line inside `#indent-quote`) or post-equation continuation line (`于是所求弧长为`, `给出，其中...`, `从而所求的弧长为`, `因此，所求弧长为`) wrongly indented 2em when it sits FLUSH-LEFT on the scan? Fix with `#noindent[...]`! Check that 2x2 quad figures use TWO 2-item `#figure-row` rows rather than a cramped 1x4 row!\n"
                "  2. EXACT 1:1 FIGURE SIZE & RELATIVE POSITION: Compare EVERY diagram's printed size on RIGHT vs LEFT — if a figure looks noticeably smaller than on the scan, pass its EXACT physical `width: <bw>pt` (e.g. `width: 133pt`) inside `#figure-row` / `#side-figure` / `#block-figure`! Verify `#wrap-box`, `#eq-tag`, `#two-col`/`#three-col`, and clean running header text (remove any logo OCR garble like `当代`!).\n"
                "  3. HIERARCHY CONSISTENCY: Are unbordered indented Kaiti/secondary-font block quotations using `#indent-quote[...]` (NOT normal body or bordered box)? Does every theorem (including leading `\\*定理`), subheading, bold lead-in, wavy underline (`#uwave`), and exercise use the right locked `book_theme.typ` macro?\n"
                "  4. CONTENT & MATH ACCURACY: Any typo, missing leading `\\*`, broken subscript/determinant/exponent, missing proof equation, baseline `dots` instead of centered `dots.c`, or missing `$` around `frac(...)`?\n\n"
                + (
                    "MANDATORY MECHANICAL FIXES:\n" + "\n".join(f"  - {x}" for x in hard_issues) + "\n\n"
                    if hard_issues
                    else "Mechanical checks: 0 overflow, 0 missing figures/tables, high recall. Focus purely on visual relational & hierarchy polish!\n\n"
                )
                + f"Your Current Constrained Typst Body:\n```typst\n{st['cur_body']}\n```\n\n"
                f"{_THEME_API_DOC}\n\n"
                "First write 2-4 concise bullet lines listing the EXACT spatial/hierarchy/content defects you spot (or `NO DEFECTS` if the render already matches cleanly), "
                "then output the COMPLETE improved Typst body inside a ```typst ... ``` block (if `NO DEFECTS`, you may stop after writing `NO DEFECTS`)."
            )
            raw_qa = call_mllm_vision(qa_prompt, [st["cur_panel"]], vlm_config, max_tokens=4096, temperature=0.0)
            if not raw_qa:
                continue
            pre_fence = raw_qa.split("```")[0]
            no_defects = "NO DEFECTS" in pre_fence.upper()
            if no_defects and not hard_issues:
                st["done"] = True
                _append_trace(trace_file, {"stage": "qa_early_stop", "page": st["pnum"], "round": rnd})
                continue
            qa_def_cnt = 0 if no_defects else max(1, len(re.findall(r"(?m)^\s*[-*•\d]+[.)]?\s+", pre_fence)))
            if "```" not in raw_qa:
                continue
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
        whole_book_census_path=str(census_path) if census_path is not None else None,
        whole_book_pages_scanned=census.pages_scanned if census is not None else 0,
        whole_book_total_pages=census.total_pages if census is not None else 0,
        spec_cache_hit=spec_cache_hit,
        tables_subinspected=tables_subinspected,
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
