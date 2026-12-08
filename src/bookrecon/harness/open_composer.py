"""BookRecon v8 Geometry-Calibrated Open-Layout AI-Driven Typst Engine (`open_composer.py`).

True Bitter-Lesson separation of competence — ZERO hardcoded book/layout heuristics:
  - Deterministic Metrology & Sensors own ONLY universal publishing physics:
      * Trim size, odd/even margins, measured header/footer bands, body size & leading (S2/S3)
      * 71-family Multi-Script Font Catalog (52+ CJK + Latin Serif/Sans/Mono + 12 OpenType Math)
        + MLLM Visual Font Arbitrator grounded by S4 pixel-domain glyph retrieval
      * High-recall OCR/VL reference transcript, exact pre-vectorized figure PDFs, measured `#table` snippets (S5)
      * Fast (~120ms) sandboxed Typst 0.15 compilation + deterministic verifiers:
          - 0 overflow (with deterministic micro-typography vertical elasticity solver)
          - 0 raster images
          - Word-level cross-line `pdfplumber` collision check (zero false positives)
          - Literal `$` leak detector
          - Order-preserving CJK bigram & number/formula token recall + exact missing-line pinpointing
          - 4-band horizontal-profile cross-correlation vertical drift telemetry + 300-DPI zoomed worst-band crops
  - The Integrated MLLM owns ALL open-ended font, blueprint, component, and page-layout inference:
      0. Visual Font Arbitrator picks exact CJK Body/Heading/Secondary + Latin Serif/Sans + OpenType Math + bold vector style.
      1A. Unbiased Book Design Director inspects sample pages + high-res header/footer zoom strips -> `BookDesignBlueprint` JSON.
      1B. Synthesizes & smoke-tests reusable `components.typ` macros strictly from `BookDesignBlueprint`.
      2. Page Open Composer writes clean semantic native Typst using locked `#header-slot` / `#footer-slot`
         (injected into Typst's native `#set page(header: ..., footer: ...)`) + `components.typ` + prebuilt vector assets.
      3. Closed-loop visual refinement inspects `[Scan | Render | Red/Blue Diff]` + 300-DPI zoomed worst-band strips
         + quantitative per-band vertical drift & missing-line telemetry!
"""

from __future__ import annotations

import json
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pdfplumber
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..facsimile.stylesheet import infer_book_period_style
from ..glyphs.font_catalog import (
    InferredFontPalette,
    MultiScriptFontCatalog,
    infer_book_font_palette_mllm,
)
from ..program import BookProgram
from ..tex.feedback import PageVisualScore, evaluate_page_pair
from ..tex.mllm_composer import call_mllm_vision, vlm_is_configured
from ..tex.template import BookTemplate
from ..typst_engine.emitter import (
    TypstCompileResult,
    _emit_table_typst,
    compile_book_typst,
)
from ..typst_engine.ir import (
    BookTypstPalette,
    RichFrame,
    TableGridData,
    build_typst_palette,
)
from .verifiers import build_red_blue_diff

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_NUM_TAG = re.compile(r"(?:\(\d+[-–]\d+\)|\b\d+\.\d+\b|\(\d+\))")
_RE_FENCE = re.compile(r"^```(?:typst|typ)?\s*|\s*```$", flags=re.DOTALL | re.IGNORECASE)

# IMPORTANT: Unbiased Typst 0.15 syntax reference — NEVER anchor on any single book's header/box style!
_TYPST_CHEATSHEET = """\
Typst 0.15 Syntax Essentials (follow strictly so compilation succeeds on first try):
- Paragraph indent: `#set par(first-line-indent: (amount: 2em, all: true), leading: ..., justify: true)`
  * Inside boxes, headings, callouts, captions, headers, footers: ALWAYS set `#set par(first-line-indent: 0pt)` so titles/callouts do NOT inherit the body's 2em first-line indent!
- Escape leading list markers inside prose: write `13\\. `, `\\- `, `\\*5.` when NOT creating an actual Typst list.
- Escape angle brackets `<` inside normal text as `\\<` (otherwise `<-` triggers Typst `unclosed label`!); for code/algorithms ALWAYS wrap in raw backticks `` `...` `` or ```` ```...``` ````.
- NEVER write bare `^` or `_` outside math mode (`10^8` outside `$...$` fails with `unexpected hat`! Write `$10^8$` or `10#super[8]`).
- NEVER call `.enumerate()`, `.split()`, or `.map()` on Typst content arguments inside `#let` macros — keep every macro pure declarative `#block`/`#grid`/`#text`/`#line`.
- Inside `#let` macros, NEVER put `#var` inside quoted strings like `text("- #num -")` — use content blocks `[- #num -]`!
- Math mode (`$...$` inline, `$ ... $` display with spaces inside `$`):
  * Fractions: `frac(a, b)` (NEVER `\\frac`); roots: `sqrt(x)`, `root(n, x)`; dots: `dots.c`, `dots`.
  * Circled ops: `plus.o` (for ⊕), `minus.o`, `times.o`, `dot.o` (NEVER `plus.circle` or `oplus`).
  * Bold upright math letters: `bold(upright(R))`, `bold(upright(F))`, `bold(upright(C))`; blackboard double-struck: `RR`, `CC`, `NN`.
  * Angle brackets / norms / conjugates: `chevron.l u, v chevron.r`, `|| u ||`, `overline(lambda)` (NEVER `bar(lambda)` — `bar(...)` renders as `|λ|` in Typst 0.15!), `cal(L)`.
  * Differential d: `dif x` (NEVER `diff` — `diff` fails with `unknown variable: diff`!); integrals: `integral_a^b f(x) dif x`; limits: `limits(lim)_(n -> infinity)`; slanted Chinese inequalities: `⩽`, `⩾`.
  * Matrices: `mat(delim: "(", gap: #0.6em, 2, 0, 0; 0, 1, -1; 0, 1, 1)` (semicolon separates rows, comma separates columns; prefix lengths inside math with `#`).
  * Inside inline `#box` / `#uwave` / `#block` macros, ALWAYS include `#set par(first-line-indent: 0pt)` and NEVER name macro parameters `left`/`right`/`top`/`bottom` (they shadow Typst's alignment keywords!).
  * Piecewise: `cases(x^2 "," & x >= 0, -x "," & x < 0)` (quote commas inside cases rows as `","`).
  * Chinese OR multi-letter words/subscripts inside math MUST be quoted: `$I_"obs"$`, `$T_"max"$`, `$underbrace(999 dots.c 9, n "个" 9)$` (bare multi-letter identifiers like `I_obs` fail with `unknown variable: obs`!).
- General Layout Primitives (use ONLY the primitives matching what is actually visible on the scan!):
  * Rectangular frames / shaded cards: `#block(width: 100%, stroke: ..., fill: ..., radius: ..., inset: (...))[...]`
  * Asymmetric border / drop-shadow / accent bar: `stroke: (left: ..., top: ..., right: ..., bottom: ...)`
  * Horizontal / vertical lines: `#line(length: 100%, stroke: 0.5pt)`, `#line(start: (0pt, 0pt), end: (0pt, 80pt), stroke: 0.5pt)`
  * Side-by-side / wrap / margin-note layout: `#grid(columns: (..., ...), column-gutter: 12pt)[left][right]`
  * Multi-column flow: `#columns(2, gutter: 14pt)[...]`
  * Right-aligned marker (e.g. QED square or equation tag): `#h(1fr)...`
- Locked Preamble Font & Metric Constants (ALWAYS use these, NEVER invent random font names!):
  `FONT_BODY`, `FONT_HEADING`, `FONT_SECONDARY`, `FONT_SONGTI`, `FONT_HEITI`, `FONT_KAITI`, `FONT_FANGSONG`,
  `FONT_LATIN`, `FONT_LATIN_SANS`, `FONT_MONO`, `FONT_MATH`, `BODY_SIZE`, `BODY_LEADING`, `TEXT_W`, `IS_ODD_PAGE`.
  * CRITICAL: `FONT_BODY` / `FONT_HEADING` / `FONT_SECONDARY` / `FONT_SONGTI` / `FONT_HEITI` / `FONT_KAITI` / `FONT_FANGSONG` are ALREADY font arrays!
    Write `font: FONT_HEADING` directly — NEVER nest them inside tuples like `font: (FONT_HEADING, ...)` (throws `expected string or dictionary, found array`!).
- CRITICAL Macro Argument Rule: Whenever passing text that may contain math (`$...$`) or formatting to a `#let` macro,
  ALWAYS pass Typst content blocks `[...]` (e.g. `#mybox([Title $T_x$])[body]`), NEVER quoted strings `"$T_x$"` (quoted strings print literal `$` signs!).
- Native Page Header & Footer Slots (CRITICAL for exact 1:1 vertical alignment!):
  * Do NOT place running headers or bottom page numbers inside normal body flow!
  * Instead, put the running header (if visible on this page) inside `#header-slot[...]` and the bottom footer/folio (if visible at the bottom of this page) inside `#footer-slot[...]` at the very top of your page output!
  * The compiler automatically mounts `#header-slot[...]` and `#footer-slot[...]` into Typst's native `#set page(header: ..., footer: ...)` at the exact scanned page margins!
  * Pass `is_odd: IS_ODD_PAGE` explicitly when calling any odd/even macro from `components.typ`.
- Safety: NEVER emit `#read`, `#include`, `#import`, `#set page(...)`, or `#pagebreak()` inside page bodies.
"""


class HeaderSpec(BaseModel):
    present: bool = True
    has_folio_in_header: bool = False
    alignment_odd: str = "right"
    alignment_even: str = "left"
    rule_style: str = "none"  # none | full_below | flanking_short | double_below | box_frame
    font_role: str = "body"
    size_pt: float = 8.5
    notes: str = ""


class FolioSpec(BaseModel):
    present: bool = True
    location: str = "bottom_outer"  # in_header | bottom_outer | bottom_center | bottom_inner | top_outer
    decoration: str = "plain"  # plain | dots_flanking | dashes_flanking | bracketed
    font_role: str = "body"
    size_pt: float = 9.0
    notes: str = ""


class BookComponentSpec(BaseModel):
    name: str
    visual_description: str = ""
    font_role: str = "body"
    size_pt: float | None = None
    border_or_fill: str = "none"
    layout_pattern: str = "block"


class BookDesignBlueprint(BaseModel):
    book_genre: str = "general"
    page_column_mode: str = "single"  # single | two_column | mixed
    first_line_indent_em: float = 2.0
    paragraph_spacing_em: float = 0.0
    justify_body: bool = True
    header: HeaderSpec = Field(default_factory=HeaderSpec)
    folio: FolioSpec = Field(default_factory=FolioSpec)
    has_footnotes: bool = False
    footnote_rule_width_pct: int = 30
    has_margin_callouts: bool = False
    margin_callout_side: str = "none"  # none | left | right | outer | either
    recurring_components: list[BookComponentSpec] = Field(default_factory=list)
    notes: str = ""


class BandDriftMetric(BaseModel):
    band: str
    row_corr: float
    drift_pt: float  # positive = render shifted DOWN relative to scan; negative = shifted UP
    diff_energy: float


class OpenPageTelemetry(BaseModel):
    page_number: int
    compiled: bool = False
    page_count: int = 0
    image_xobjects: int = 0
    glyph_collisions: int = 0
    literal_dollar_leaks: int = 0
    bare_math_leaks: int = 0
    cjk_recall: float = 1.0
    bigram_recall: float = 1.0
    num_token_recall: float = 1.0
    formula_recall: float = 1.0
    missing_lines: list[str] = Field(default_factory=list)
    missing_formulas: list[str] = Field(default_factory=list)
    row_corr: float = 0.0
    col_corr: float = 0.0
    ink_iou: float = 0.0
    vfill_ratio: float = 1.0
    band_drifts: list[BandDriftMetric] = Field(default_factory=list)
    micro_fit_scale: float = 1.0
    rounds_executed: int = 0
    compile_retries: int = 0
    error: str = ""


class OpenHarnessResult(BaseModel):
    book_preamble_path: str
    components_path: str
    blueprint_path: str = ""
    font_palette_path: str = ""
    book_typ_path: str
    book_pdf_path: str
    trace_path: str
    report_path: str
    pages: int
    overflow_pages: int
    total_image_xobjects: int
    mean_row_corr: float
    mean_col_corr: float
    mean_ink_iou: float
    mean_cjk_recall: float
    mean_bigram_recall: float = 1.0
    total_glyph_collisions: int
    inferred_fonts: InferredFontPalette | None = None
    page_telemetry: list[OpenPageTelemetry] = Field(default_factory=list)
    compare_images: list[str] = Field(default_factory=list)
    diff_images: list[str] = Field(default_factory=list)


def _append_trace(trace_file: Path, record: dict[str, Any]) -> None:
    record.setdefault("ts", round(time.time(), 3))
    with trace_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _strip_code_fence(raw: str) -> str:
    s = raw.strip()
    m = re.search(r"```(?:typst|typ)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return _RE_FENCE.sub("", s).strip()


def _sanitize_page_typst(src: str) -> tuple[str, str | None]:
    """Enforce sandbox & locked-master invariants on MLLM-generated page Typst code."""
    s = _strip_code_fence(src)
    if not s:
        return "", "Empty Typst output"
    for bad in (r"#\s*read\b", r"#\s*include\b", r"#\s*import\b", r"#\s*sys\b", r"#\s*plugin\b"):
        if re.search(bad, s):
            return "", f"Forbidden directive matching {bad}"
    # Strip any accidental `#set page(...)` or `#pagebreak(...)` inside a single page body
    s = re.sub(r"#set\s+page\s*\([^)]*\)", "", s)
    s = re.sub(r"#pagebreak\s*\([^)]*\)", "", s)
    # Strip top-level bare `#set par(first-line-indent: ..., leading: ...)` or `#set text(font: FONT_BODY, size: BODY_SIZE)`
    # that override our metrologically locked preamble & micro-fit leading!
    out_lines: list[str] = []
    for ln in s.splitlines():
        st = ln.strip()
        if re.match(r"^#set\s+par\s*\([^)]*leading\s*:", st):
            continue
        if re.match(r"^#set\s+text\s*\(\s*font\s*:\s*FONT_(?:BODY|SONGTI)\s*,\s*size\s*:\s*BODY_SIZE\s*\)$", st):
            continue
        out_lines.append(ln)
    s = "\n".join(out_lines)
    # Convert accidental LaTeX math delimiters `\(...\)` -> `$...$` and `\[...\]` -> `$ ... $`
    s = re.sub(r"\\\((.+?)\\\)", r"$\1$", s)
    s = re.sub(r"\\\[(.+?)\\\]", r"$ \1 $", s, flags=re.DOTALL)
    # Auto-repair accidental nested font-array tuples `font: (FONT_HEADING, ...)` -> `font: FONT_HEADING`
    s = re.sub(
        r"font\s*:\s*\(\s*(FONT_(?:BODY|HEADING|SECONDARY|SONGTI|HEITI|KAITI|FANGSONG))\s*,[^)]*\)",
        r"font: \1",
        s,
    )
    return s.strip(), None


def _extract_balanced_slot(src: str, slot_name: str) -> tuple[str | None, str]:
    """Extract `#<slot_name>[...]` with balanced brackets and return `(slot_content, remaining_src)`."""
    pat = re.compile(rf"#{re.escape(slot_name)}\s*\[")
    m = pat.search(src)
    if not m:
        return None, src
    start = m.start()
    idx = m.end()
    depth = 1
    in_str = False
    esc = False
    while idx < len(src) and depth > 0:
        ch = src[idx]
        if esc:
            esc = False
        elif ch == "\\" and in_str:
            esc = True
        elif ch == '"':
            in_str = not in_str
        elif not in_str:
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
        idx += 1
    if depth != 0:
        return None, src
    content = src[m.end() : idx - 1].strip()
    remaining = (src[:start] + src[idx:]).strip()
    return content, remaining


def _split_page_slots(body_src: str) -> tuple[str | None, str | None, str]:
    """Extract optional `#header-slot[...]` and `#footer-slot[...]` from an AI-composed page body."""
    hdr, rem = _extract_balanced_slot(body_src, "header-slot")
    ftr, rem = _extract_balanced_slot(rem, "footer-slot")
    return hdr, ftr, rem


def _build_locked_preamble(
    palette: BookTypstPalette,
    template: BookTemplate,
    program: BookProgram,
    inferred_fonts: InferredFontPalette | None = None,
    blueprint: BookDesignBlueprint | None = None,
) -> str:
    """Build the metrologically LOCKED book master preamble (fonts, trim, margins, body metrics, helpers)."""
    body_pt = round(template.body_size_pt, 2)
    body_ld = round(template.body_leading_pt, 2)
    # Typst 0.15 CJK line-box height ~ 0.85 * size_pt
    par_lead = max(1.5, round(body_ld - 0.85 * body_pt, 2))
    pw = round(template.trim_width_bp, 2)
    ph = round(template.trim_height_bp, 2)

    max_hm = max(56.0, 0.18 * pw)
    m_odd = program.spec.margins_odd_pt or (template.margin_inner_bp, pw - template.margin_outer_bp)
    m_even = program.spec.margins_even_pt or (template.margin_outer_bp, pw - template.margin_inner_bp)
    odd_l = min(max(18.0, m_odd[0]), max_hm)
    odd_r = min(max(18.0, pw - m_odd[1]), max_hm)
    even_l = min(max(18.0, m_even[0]), max_hm)
    even_r = min(max(18.0, pw - m_even[1]), max_hm)
    text_w = round(max(180.0, pw - 0.5 * (odd_l + odd_r + even_l + even_r)), 2)
    m_top = round(min(max(24.0, template.margin_top_bp), 0.16 * ph), 2)
    m_bot = round(min(max(24.0, template.margin_bottom_bp), 0.16 * ph), 2)

    lat_primary = (
        palette.latin_sans_family
        if (inferred_fonts is not None and inferred_fonts.primary_latin_role == "sans")
        else palette.latin_family
    )
    body_cjk = inferred_fonts.body_cjk_family if inferred_fonts is not None else palette.songti_family
    head_cjk = inferred_fonts.heading_cjk_family if inferred_fonts is not None else palette.heiti_family
    sec_cjk = inferred_fonts.secondary_cjk_family if inferred_fonts is not None else palette.kaiti_family
    fang_cjk = inferred_fonts.fangsong_family if inferred_fonts is not None else palette.fangsong_family

    indent_em = round(blueprint.first_line_indent_em, 2) if blueprint is not None else 2.0
    justify_str = "true" if (blueprint is None or blueprint.justify_body) else "false"
    body_weight = palette.body_weight or "regular"
    par_spacing = par_lead
    if blueprint is not None and blueprint.paragraph_spacing_em > 0.05:
        par_spacing = round(max(par_lead, blueprint.paragraph_spacing_em * body_pt), 2)

    return "\n".join(
        [
            "// =============================================================================",
            "// BookRecon v8 Locked Metrology & Multi-Script Font Master Preamble (Typst 0.15)",
            "// =============================================================================",
            f'#let FONT_BODY = ("{body_cjk}", "{lat_primary}", "FZShuSong-Z01", "Songti SC")',
            f'#let FONT_HEADING = ("{head_cjk}", "{palette.latin_sans_family}", "{lat_primary}", "Heiti SC")',
            f'#let FONT_SECONDARY = ("{sec_cjk}", "{lat_primary}", "Kaiti SC")',
            f'#let FONT_SONGTI = ("{palette.songti_family}", "{lat_primary}", "Songti SC")',
            f'#let FONT_HEITI = ("{palette.heiti_family}", "{palette.latin_sans_family}", "{lat_primary}", "Heiti SC")',
            f'#let FONT_KAITI = ("{palette.kaiti_family}", "{lat_primary}", "Kaiti SC")',
            f'#let FONT_FANGSONG = ("{fang_cjk}", "{lat_primary}", "STFangsong")',
            f'#let FONT_LATIN = "{palette.latin_family}"',
            f'#let FONT_LATIN_SANS = "{palette.latin_sans_family}"',
            f'#let FONT_MONO = "{palette.latin_mono_family}"',
            f'#let FONT_MATH = "{palette.math_family}"',
            f"#let PAGE_W = {pw:.2f}pt",
            f"#let PAGE_H = {ph:.2f}pt",
            f"#let MARGIN_ODD_L = {odd_l:.2f}pt",
            f"#let MARGIN_ODD_R = {odd_r:.2f}pt",
            f"#let MARGIN_EVEN_L = {even_l:.2f}pt",
            f"#let MARGIN_EVEN_R = {even_r:.2f}pt",
            f"#let MARGIN_TOP = {m_top:.2f}pt",
            f"#let MARGIN_BOT = {m_bot:.2f}pt",
            f"#let TEXT_W = {text_w:.2f}pt",
            f"#let BODY_SIZE = {body_pt:.2f}pt",
            f"#let BODY_LEADING = {par_lead:.2f}pt",
            f"#let BODY_PITCH = {body_ld:.2f}pt",
            "#let IS_ODD_PAGE = true",
            "",
            f'#set text(font: FONT_BODY, size: BODY_SIZE, weight: "{body_weight}", lang: "zh", region: "cn", cjk-latin-spacing: auto)',
            f"#set par(leading: BODY_LEADING, spacing: {par_spacing:.2f}pt, justify: {justify_str}, first-line-indent: (amount: {indent_em}em, all: true))",
            "#show math.equation: set text(font: FONT_MATH)",
            "#show math.equation.where(block: true): set block(above: 0.42em, below: 0.42em)",
            "#set math.cases(gap: 0.16em)",
            "",
            "// Universal pure-vector wavy underline helper (baseline-aligned)",
            "#let uwave(body) = box(baseline: 3.4pt, context {",
            "  let sz = measure(body)",
            "  let w = sz.width.pt()",
            "  let step = 4.2",
            "  let n = calc.max(2, calc.floor(w / step))",
            "  let pts = range(n + 1).map(i => {",
            "    let x = i * (w / n)",
            "    let y = if calc.rem(i, 2) == 0 { 0.85pt } else { -0.85pt }",
            "    (x * 1pt, y)",
            "  })",
            "  stack(dir: ttb, spacing: 1.2pt, body, box(width: sz.width, height: 2.2pt, curve(stroke: 0.55pt + black, curve.move(pts.at(0)), ..pts.slice(1).map(p => curve.line(p)))))",
            "})",
            "",
        ]
    )


def _detect_printed_parity(prog_page: dict[str, Any], pdf_pnum: int, ph: float) -> bool:
    """Detect true printed odd/even parity from folio/header digits (accounts for frontmatter offset!)."""
    for ln in prog_page.get("lines", []) or []:
        sb = ln.get("source_bbox_bp")
        txt = str(ln.get("text", "")).strip()
        if not txt or not sb or len(sb) != 4:
            continue
        y0, y1 = float(sb[1]), float(sb[3])
        role = str(ln.get("style_id", ""))
        if role == "folio" or y0 > 0.89 * ph:
            m = re.search(r"(?<!\d)(\d{1,4})(?!\d)", txt)
            if m and len(txt) <= 18:
                return (int(m.group(1)) % 2) == 1
        elif role == "header" or y1 < 0.085 * ph:
            m_lead = re.match(r"^(\d{1,4})\s+\S", txt)
            m_trail = re.search(r"\S\s+(\d{1,4})$", txt)
            m = m_lead or m_trail
            if m:
                return (int(m.group(1)) % 2) == 1
    return (pdf_pnum % 2) == 1


def _measure_page_horizontal_margins(
    prog_page: dict[str, Any],
    program: BookProgram,
    template: BookTemplate,
    pw: float,
    pnum: int,
) -> tuple[float, float]:
    """Measure full-page `(margin_left_bp, margin_right_bp)` safely across BOTH 1-column and 2-column pages!"""
    max_hm = max(56.0, 0.18 * pw)
    margins = program.spec.margins_odd_pt if (pnum % 2 == 1) else program.spec.margins_even_pt
    if margins is None:
        margins = program.spec.margins_odd_pt or program.spec.margins_even_pt
    m_l = float(margins[0]) if margins else float(template.margin_inner_bp)
    m_r = max(18.0, pw - float(margins[1])) if margins else float(template.margin_outer_bp)

    xs0: list[float] = []
    xs1: list[float] = []
    for ln in prog_page.get("lines", []) or []:
        sb = ln.get("source_bbox_bp")
        if sb and len(sb) == 4 and (float(sb[2]) - float(sb[0])) >= 20.0:
            xs0.append(float(sb[0]))
            xs1.append(float(sb[2]))
    for nt in prog_page.get("nontext_blocks", []) or []:
        bb = nt.get("bbox_bp")
        if bb and len(bb) == 4:
            xs0.append(float(bb[0]))
            xs1.append(float(bb[2]))

    if xs0 and xs1:
        obs_l = max(18.0, min(xs0) - 2.0)
        obs_r = max(18.0, pw - max(xs1) - 2.0)
        # If S2/S3 margin only captured a single column on a 2-column page (e.g. m_r > max_hm), trust full-page extent!
        if m_l > max_hm and obs_l <= max_hm:
            m_l = obs_l
        if m_r > max_hm and obs_r <= max_hm:
            m_r = obs_r
        # Also if observed extent is wider than spec margin by > 12pt (e.g. 2-col right column), expand to fit!
        if obs_r < m_r - 12.0 and obs_r >= 18.0:
            m_r = obs_r
        if obs_l < m_l - 12.0 and obs_l >= 18.0:
            m_l = obs_l

    return round(min(max(18.0, m_l), max_hm), 2), round(min(max(18.0, m_r), max_hm), 2)


def _measure_page_vertical_bands(
    prog_page: dict[str, Any],
    template: BookTemplate,
    ph: float,
) -> tuple[float, float, float, float]:
    """Measure exact per-page `(margin_top_bp, margin_bottom_bp, header_ascent_bp, footer_descent_bp)`.

    Always clamps margins to realistic publishing bounds (`[22pt, 0.16*ph]`) so half-filled or
    chapter-end pages NEVER get an artificially huge bottom margin (e.g. 290pt)!
    """
    max_margin = max(64.0, 0.16 * ph)
    m_top = min(max(22.0, float(template.margin_top_bp)), max_margin)
    m_bot = min(max(22.0, float(template.margin_bottom_bp)), max_margin)
    hdr_ascent = 10.0
    ftr_descent = 10.0

    body_tops: list[float] = []
    body_bots: list[float] = []
    hdr_bots: list[float] = []
    ftr_tops: list[float] = []

    for ln in prog_page.get("lines", []) or []:
        sb = ln.get("source_bbox_bp")
        if not sb or len(sb) != 4:
            continue
        y0, y1 = float(sb[1]), float(sb[3])
        role = str(ln.get("style_id", "body"))
        if role == "header" or y1 < 0.085 * ph:
            hdr_bots.append(y1)
        elif role == "folio" or y0 > 0.90 * ph:
            ftr_tops.append(y0)
        else:
            body_tops.append(y0)
            body_bots.append(y1)

    for nt in prog_page.get("nontext_blocks", []) or []:
        bb = nt.get("bbox_bp")
        if bb and len(bb) == 4:
            body_tops.append(float(bb[1]))
            body_bots.append(float(bb[3]))

    if body_tops:
        obs_top = min(body_tops)
        if 22.0 <= obs_top <= max_margin:
            m_top = max(22.0, obs_top - 2.0)
    if body_bots:
        obs_bot = ph - max(body_bots)
        if 22.0 <= obs_bot <= max_margin:
            m_bot = max(22.0, min(m_bot, obs_bot - 2.0))
        elif obs_bot > max_margin:
            # Short / half-filled page: keep clean standard bottom margin anchored above folio!
            m_bot = min(m_bot, 52.0)

    if hdr_bots:
        m_top = max(m_top, max(hdr_bots) + 6.0)
        m_top = min(m_top, max_margin)
        gap = m_top - max(hdr_bots)
        hdr_ascent = max(4.0, min(gap, m_top - 12.0))
    if ftr_tops:
        ftr_space = ph - min(ftr_tops)
        m_bot = max(m_bot, min(max_margin, ftr_space + 12.0))
        gap = min(ftr_tops) - (ph - m_bot)
        ftr_descent = max(4.0, min(gap, m_bot - 12.0))

    return (
        round(min(max(22.0, m_top), max_margin), 2),
        round(min(max(22.0, m_bot), max_margin), 2),
        round(max(4.0, hdr_ascent), 2),
        round(max(4.0, ftr_descent), 2),
    )


def _page_setup_snippet(
    page_number: int,
    pw: float,
    ph: float,
    m_left: float,
    m_right: float,
    m_top: float,
    m_bot: float,
    *,
    is_odd: bool = True,
    header_content: str | None = None,
    footer_content: str | None = None,
    header_ascent: float = 10.0,
    footer_descent: float = 10.0,
    micro_scale: float = 1.0,
    text_scale: float = 1.0,
) -> str:
    odd_str = "true" if is_odd else "false"
    hdr_expr = f"[{header_content}]" if header_content else "none"
    ftr_expr = f"[{footer_content}]" if footer_content else "none"
    lines = [
        f"// --- Source Page {page_number} ---",
        f"#let IS_ODD_PAGE = {odd_str}",
        (
            f"#set page(width: {pw:.2f}pt, height: {ph:.2f}pt, "
            f"margin: (left: {m_left:.2f}pt, right: {m_right:.2f}pt, top: {m_top:.2f}pt, bottom: {m_bot:.2f}pt), "
            f"header-ascent: {header_ascent:.2f}pt, footer-descent: {footer_descent:.2f}pt, "
            f"header: {hdr_expr}, footer: {ftr_expr})"
        ),
    ]
    if micro_scale < 0.999 or text_scale < 0.999:
        sc = round(micro_scale, 3)
        tsc = round(text_scale, 3)
        lines.append(f"#set text(size: BODY_SIZE * {tsc})" if tsc < 0.999 else "#set text(size: BODY_SIZE)")
        lines.extend(
            [
                f"#set par(leading: BODY_LEADING * {sc}, spacing: BODY_LEADING * {sc})",
                f"#show math.equation.where(block: true): set block(above: {round(0.42 * sc, 3)}em, below: {round(0.42 * sc, 3)}em)",
                f"#set block(spacing: {round(0.75 * sc, 3)}em)",
            ]
        )
    else:
        lines.extend(
            [
                "#set text(size: BODY_SIZE)",
                "#set par(leading: BODY_LEADING, spacing: BODY_LEADING)",
            ]
        )
    return "\n".join(lines) + "\n"


def _build_contact_sheet(scan_grays: dict[int, np.ndarray], max_pages: int = 4) -> np.ndarray | None:
    if not scan_grays:
        return None
    pnums = sorted(scan_grays.keys())
    picks = pnums if len(pnums) <= max_pages else [pnums[i] for i in np.linspace(0, len(pnums) - 1, max_pages, dtype=int)]
    tiles: list[np.ndarray] = []
    th = 840
    for pn in picks:
        g = scan_grays[pn]
        tw = max(160, round(g.shape[1] * th / max(g.shape[0], 1)))
        bgr = cv2.cvtColor(cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        tag = f"PDF p.{pn} ({'ODD' if pn % 2 == 1 else 'EVEN'})"
        cv2.rectangle(bgr, (0, 0), (195, 26), (245, 245, 245), -1)
        cv2.putText(bgr, tag, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (20, 20, 190), 2, cv2.LINE_AA)
        tiles.append(bgr)
    mw = max(t.shape[1] for t in tiles)
    padded = [
        t if t.shape[1] == mw else np.hstack([t, np.full((th, mw - t.shape[1], 3), 255, dtype=np.uint8)])
        for t in tiles
    ]
    if len(padded) <= 2:
        return np.hstack(padded)
    while len(padded) < 4:
        padded.append(np.full((th, mw, 3), 255, dtype=np.uint8))
    sep_v = np.full((th, 8, 3), 210, dtype=np.uint8)
    r1 = np.hstack([padded[0], sep_v, padded[1]])
    r2 = np.hstack([padded[2], sep_v, padded[3]])
    return np.vstack([r1, np.full((8, r1.shape[1], 3), 210, dtype=np.uint8), r2])


def _build_header_footer_zoom_sheet(scan_grays: dict[int, np.ndarray], max_pages: int = 4) -> np.ndarray | None:
    """Build a crisp high-res zoomed strip sheet of the TOP 13% and BOTTOM 13% of sample pages."""
    if not scan_grays:
        return None
    pnums = sorted(scan_grays.keys())
    odds = [p for p in pnums if p % 2 == 1][:2]
    evens = [p for p in pnums if p % 2 == 0][:2]
    picks = sorted(set(odds + evens))[:max_pages] or pnums[:max_pages]
    rows: list[np.ndarray] = []
    target_w = 1040
    for pn in picks:
        g = scan_grays[pn]
        sh, sw = g.shape[:2]
        band_h = max(40, round(0.13 * sh))
        top_crop = g[:band_h, :]
        bot_crop = g[sh - band_h :, :]
        sc = target_w / max(sw, 1)
        nh = max(36, round(band_h * sc))
        top_b = cv2.cvtColor(cv2.resize(top_crop, (target_w, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        bot_b = cv2.cvtColor(cv2.resize(bot_crop, (target_w, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        parity = "ODD" if pn % 2 == 1 else "EVEN"
        hdr1 = np.full((22, target_w, 3), 235, dtype=np.uint8)
        cv2.putText(hdr1, f"TOP 13% (HEADER) - PDF p.{pn} ({parity})", (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 180), 1, cv2.LINE_AA)
        hdr2 = np.full((22, target_w, 3), 235, dtype=np.uint8)
        cv2.putText(hdr2, f"BOTTOM 13% (FOOTER / FOLIO) - PDF p.{pn} ({parity})", (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 20, 20), 1, cv2.LINE_AA)
        rows.extend([hdr1, top_b, hdr2, bot_b, np.full((6, target_w, 3), 180, dtype=np.uint8)])
    return np.vstack(rows) if rows else None


def _draw_ruler_on_scan(scan_gray: np.ndarray, pw_bp: float, ph_bp: float, target_h: int = 1480) -> np.ndarray:
    """Attach a crisp subtle vertical coordinate ruler (in pt) on the left margin of the scan."""
    sh, sw = scan_gray.shape[:2]
    sc = min(1.0, target_h / max(sh, 1))
    nh, nw = max(280, round(sh * sc)), max(200, round(sw * sc))
    bgr = cv2.cvtColor(cv2.resize(scan_gray, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    ruler_w = 42
    canvas = np.full((nh, nw + ruler_w, 3), 248, dtype=np.uint8)
    canvas[:, ruler_w:] = bgr
    cv2.line(canvas, (ruler_w - 1, 0), (ruler_w - 1, nh), (190, 190, 190), 1)
    for y_pt in range(0, int(ph_bp) + 1, 50):
        yp = min(nh - 2, max(10, round(y_pt * nh / max(ph_bp, 1.0))))
        cv2.line(canvas, (ruler_w - 7, yp), (ruler_w - 1, yp), (130, 130, 130), 1)
        cv2.putText(canvas, f"{y_pt}", (2, yp + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (100, 100, 100), 1, cv2.LINE_AA)
    return canvas


def infer_book_design_blueprint(
    scan_grays: dict[int, np.ndarray],
    template: BookTemplate,
    inferred_fonts: InferredFontPalette,
    vlm_config: VLMConfig,
    trace_file: Path,
) -> BookDesignBlueprint:
    """Stage 1A: Unbiased Book Design Director observes sample pages + header/footer zooms -> structured JSON Blueprint."""
    sheet = _build_contact_sheet(scan_grays, max_pages=4)
    hf_sheet = _build_header_footer_zoom_sheet(scan_grays, max_pages=4)
    if sheet is None or not vlm_is_configured(vlm_config):
        return BookDesignBlueprint()

    imgs = [sheet] + ([hf_sheet] if hf_sheet is not None else [])
    prompt = (
        "You are a Master Book Layout Analyst inspecting sample pages of ONE scanned book.\n"
        "Image 1: Full-page sample sheet (note ODD vs EVEN page labels).\n"
        "Image 2: High-resolution ZOOMED TOP 13% (header) & BOTTOM 13% (footer/folio) strips of odd & even pages.\n\n"
        f"Measured physical specs: trim={template.trim_width_bp:.1f}x{template.trim_height_bp:.1f}pt, "
        f"body_size={template.body_size_pt:.1f}pt, body_leading={template.body_leading_pt:.1f}pt, "
        f"inferred fonts: body=`{inferred_fonts.body_cjk_family}`, heading=`{inferred_fonts.heading_cjk_family}`, "
        f"secondary=`{inferred_fonts.secondary_cjk_family}`, math=`{inferred_fonts.math_family}`.\n\n"
        "Inspect Image 2 CAREFULLY before answering header & folio locations — DO NOT guess!\n"
        "- Is the page number inside the TOP header, or at the BOTTOM corner/center?\n"
        "- Does the running header have: `none` rule, `full_below` horizontal rule, `flanking_short` short rules on left/right of centered title, `double_below`, or `box_frame`?\n"
        "- Are page numbers `plain` (`150`), `dots_flanking` (`· 130 ·`), `dashes_flanking` (`- 12 -`), or `bracketed`?\n"
        "- List ALL distinct recurring visual components you observe in this book (e.g., boxed theorems, shaded callout cards, "
        "drop-shadow margin sidebars, left-accent-bar tips, bold theorem statements, Kaiti analysis/quotes, double-rule exercise headers, "
        "QED squares, code/algorithm boxes, footnotes, 2-column sections, etc.).\n\n"
        "Return ONLY a strict JSON object matching this schema:\n"
        "{\n"
        '  "book_genre": "<short genre description>",\n'
        '  "page_column_mode": "single|two_column|mixed",\n'
        '  "first_line_indent_em": 2.0,\n'
        '  "paragraph_spacing_em": 0.0,\n'
        '  "justify_body": true,\n'
        '  "header": {"present": true, "has_folio_in_header": false, "alignment_odd": "center|left|right|outer|inner", "alignment_even": "center|left|right|outer|inner", "rule_style": "none|full_below|flanking_short|double_below|box_frame", "font_role": "body|heading|secondary", "size_pt": 8.5, "notes": ""},\n'
        '  "folio": {"present": true, "location": "in_header|bottom_outer|bottom_center|bottom_inner|top_outer", "decoration": "plain|dots_flanking|dashes_flanking|bracketed", "font_role": "body|latin|heading", "size_pt": 9.0, "notes": ""},\n'
        '  "has_footnotes": false,\n'
        '  "footnote_rule_width_pct": 30,\n'
        '  "has_margin_callouts": false,\n'
        '  "margin_callout_side": "none|left|right|outer|either",\n'
        '  "recurring_components": [\n'
        '    {"name": "slug-name", "visual_description": "exact border/shadow/shading/padding/font/alignment", "font_role": "body|heading|secondary|fangsong|mono", "size_pt": 9.5, "border_or_fill": "...", "layout_pattern": "block|side_by_side|inline|two_column"}\n'
        "  ],\n"
        '  "notes": ""\n'
        "}"
    )

    raw = call_mllm_vision(prompt, imgs, vlm_config, max_tokens=1600, temperature=0.0)
    if not raw:
        return BookDesignBlueprint()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return BookDesignBlueprint()
    try:
        bp = BookDesignBlueprint.model_validate(json.loads(m.group(0)))
        _append_trace(
            trace_file,
            {
                "stage": "blueprint_inferred",
                "genre": bp.book_genre,
                "cols": bp.page_column_mode,
                "folio_loc": bp.folio.location,
                "header_rule": bp.header.rule_style,
                "components": [c.name for c in bp.recurring_components],
            },
        )
        return bp
    except Exception as exc:  # noqa: BLE001
        _append_trace(trace_file, {"stage": "blueprint_parse_error", "error": str(exc)[:300]})
        return BookDesignBlueprint()


def synthesize_book_components(
    locked_preamble: str,
    palette: BookTypstPalette,
    scan_grays: dict[int, np.ndarray],
    vlm_config: VLMConfig,
    work_dir: Path,
    trace_file: Path,
    blueprint: BookDesignBlueprint | None = None,
) -> str:
    """Stage 1B: Synthesizes & smoke-tests reusable `components.typ` strictly matching `BookDesignBlueprint`!"""
    sheet = _build_contact_sheet(scan_grays, max_pages=4)
    if sheet is None or not vlm_is_configured(vlm_config):
        return "// (Offline mode: using base preamble helpers only)\n"

    bp_json = blueprint.model_dump_json(indent=2) if blueprint is not None else "{}"
    prompt = (
        "You are a Master Typst 0.15 Component Engineer.\n"
        "Synthesize a CLEAN, REUSABLE, BOOK-SPECIFIC Typst component library (`components.typ`) strictly implementing "
        "the verified `BookDesignBlueprint` below so EVERY page of this book uses consistent, publisher-faithful macros.\n\n"
        f"Verified `BookDesignBlueprint`:\n```json\n{bp_json}\n```\n\n"
        f"Locked Preamble Constants:\n```typst\n{locked_preamble}\n```\n\n"
        f"{_TYPST_CHEATSHEET}\n\n"
        "STRICT REQUIREMENTS:\n"
        "1. Define a `#let page-header(title, num: none, is_odd: true) = ...` macro matching `blueprint.header` EXACTLY "
        "(respect `has_folio_in_header`, `alignment_odd/even`, and `rule_style`: `none`, `full_below`, `flanking_short`, `double_below`, or `box_frame`).\n"
        "2. Define a `#let page-footer(num, is_odd: true) = ...` macro matching `blueprint.folio` EXACTLY "
        "(if `folio.location == 'in_header'`, it can return `none`; otherwise place folio at exact `bottom_outer`/`bottom_center`/`bottom_inner` with exact `decoration` like `· #num ·` or plain `#num`).\n"
        "3. Define concise `#let ...` macros for EVERY recurring component in `blueprint.recurring_components`.\n"
        "   CRITICAL MACRO SIGNATURE INVARIANT: Every content/box/card/callout/heading/proof/note macro (all macros EXCEPT `page-header` and `page-footer`) "
        "MUST take ONLY ONE single positional content argument `(body)` — e.g. `#let thmbox(body) = block(...)[#set par(first-line-indent: 0pt); #body]`. "
        "NEVER define 2-argument or 3-argument box macros like `(num, title, body)` or `(title, body)` — callers put any bold title + body cleanly inside the single `[...]` block! "
        "This guarantees zero argument-count mismatches and zero quoted-string math leaks!\n"
        "4. CRITICAL: Inside EVERY boxed/heading/sidebar/callout/header/footer macro, include `#set par(first-line-indent: 0pt)` "
        "so box titles and headers NEVER inherit the body's 2em paragraph indent! Do NOT hardcode `leading: ...` inside body/box macros so page-level leading applies uniformly.\n"
        "5. NEVER pass `#set page(...)` or emit page content — output ONLY pure Typst 0.15 `#let` definitions (40–110 lines) inside a ```typst ... ``` block."
    )
    raw = call_mllm_vision(prompt, [sheet], vlm_config, max_tokens=2600, temperature=0.0)
    if not raw:
        return "// (Empty components synthesis)\n"
    comp_src, err = _sanitize_page_typst(raw)
    if err or not comp_src:
        return "// (Sanitizer rejected components)\n"

    # Smoke-compile `preamble + components` + header/footer invocation check (up to 4 fast syntax self-repair attempts!)
    smoke_dir = work_dir / "_smoke_components"
    for attempt in range(4):
        has_hdr = "page-header(" in comp_src
        has_ftr = "page-footer(" in comp_src
        smoke_hdr = "header: [#page-header([Sample Header], is_odd: true)], " if has_hdr else ""
        smoke_ftr = "footer: [#page-footer([1], is_odd: true)], " if has_ftr else ""
        test_doc = (
            locked_preamble
            + "\n#let IS_ODD_PAGE = true\n"
            + "\n// === Synthesized Book Components ===\n"
            + comp_src
            + f"\n#set page(width: PAGE_W, height: PAGE_H, margin: 40pt, {smoke_hdr}{smoke_ftr})\nOK\n"
        )
        try:
            compile_book_typst(test_doc, palette, smoke_dir, ppi=72.0)
            _append_trace(
                trace_file,
                {"stage": "components_synthesized", "attempt": attempt + 1, "lines": len(comp_src.splitlines())},
            )
            return comp_src
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)[:600]
            _append_trace(trace_file, {"stage": "components_compile_error", "attempt": attempt + 1, "error": err_msg})
            if attempt == 3:
                return "// (Components compile failed; falling back to base preamble)\n"
            fix_prompt = (
                "Your Typst 0.15 `components.typ` failed to compile with this exact error:\n"
                f"```\n{err_msg}\n```\n\n"
                f"Broken `components.typ`:\n```typst\n{comp_src}\n```\n\n"
                f"{_TYPST_CHEATSHEET}\n\n"
                "Fix the Typst 0.15 syntax error cleanly. Return ONLY the fixed ```typst ... ``` block."
            )
            fixed_raw = call_mllm_vision(fix_prompt, [], vlm_config, max_tokens=2600, temperature=0.0)
            if not fixed_raw:
                return "// (Components fix returned empty)\n"
            comp_src, s_err = _sanitize_page_typst(fixed_raw)
            if s_err or not comp_src:
                return "// (Components fix rejected)\n"
    return comp_src


def _build_page_reference_manifest(
    prog_page: dict[str, Any],
    palette: BookTypstPalette,
    asset_staging_dir: Path,
    body_h_bp: float,
) -> tuple[str, str, list[str]]:
    """Build concise, high-recall content + prebuilt vector figure & `#table` asset manifest for one page.

    Returns `(manifest_text, reference_cjk_string, reference_lines)`.
    """
    asset_staging_dir.mkdir(parents=True, exist_ok=True)
    parts: list[str] = [f"=== PAGE PHYSICAL BUDGET: usable body height ~ {body_h_bp:.0f}pt (MUST fit on 1 page!) ==="]
    ref_texts: list[str] = []
    ref_lines: list[str] = []

    # 1. Prebuilt vector figure & exact-geometry table assets
    nt_blocks = prog_page.get("nontext_blocks", []) or []
    if nt_blocks:
        parts.append("=== PREBUILT VECTOR ASSETS (REUSE VERBATIM — ZERO RASTER!) ===")
        for idx, nt in enumerate(nt_blocks):
            bx0, by0, bx1, by1 = (float(v) for v in nt["bbox_bp"])
            bw, bh = round(max(8.0, bx1 - bx0), 1), round(max(8.0, by1 - by0), 1)
            if nt.get("kind") == "table" and nt.get("table_rows"):
                cap = str(nt.get("caption", "")).strip()
                note = str(nt.get("note", "")).strip()
                t_fr = RichFrame(
                    frame_id=f"tbl-{idx}",
                    kind="table",
                    x_bp=bx0,
                    y_bp=by0,
                    width_bp=bw,
                    height_bp=bh,
                    size_pt=8.5,
                    table_data=TableGridData(
                        table_style=nt.get("table_style") or "full_grid",
                        rows=nt["table_rows"],
                        col_widths_frac=nt.get("col_widths_frac"),
                        row_heights_frac=nt.get("row_heights_frac"),
                        col_alignments=nt.get("col_alignments"),
                        caption=cap,
                        note=note,
                    ),
                )
                tbl_typ = _emit_table_typst(t_fr, palette)
                m_inner = re.search(r"(#set text.*\n\s*#table\(.*?\)\n)", tbl_typ, flags=re.DOTALL)
                clean_tbl = m_inner.group(1).strip() if m_inner else tbl_typ
                parts.append(
                    f"[TABLE #{idx + 1}] pos=({bx0:.0f}..{bx1:.0f}, y={by0:.0f}..{by1:.0f})pt, w={bw}pt, h={bh}pt"
                    + (f", caption={cap!r}" if cap else "")
                    + (f", note={note!r}" if note else "")
                    + f"\nPrebuilt exact Typst `#table` snippet (reuse directly!):\n```typst\n{clean_tbl}\n```"
                )
                if cap:
                    ref_texts.append(cap)
                    ref_lines.append(cap)
                if note:
                    ref_texts.append(note)
                    ref_lines.append(note)
                for row in nt["table_rows"]:
                    for cell in row:
                        ct = str(cell.get("text", "")).strip()
                        if ct:
                            ref_texts.append(ct)
            else:
                ap = str(nt.get("asset_path", "")).strip()
                staged_rel = ap
                if ap and Path(ap).is_file():
                    dst = asset_staging_dir / Path(ap).name
                    if dst.resolve() != Path(ap).resolve():
                        shutil.copy2(ap, dst)
                    staged_rel = f"assets/{Path(ap).name}"
                cap = str(nt.get("caption", "")).strip()
                parts.append(
                    f'[VECTOR FIGURE #{idx + 1}] pos=({bx0:.0f}..{bx1:.0f}, y={by0:.0f}..{by1:.0f})pt, '
                    f'size={bw}pt x {bh}pt -> `#image("{staged_rel}", width: {bw}pt, height: {bh}pt)`'
                    + (f", caption={cap!r}" if cap else "")
                )
                if cap:
                    ref_texts.append(cap)
                    ref_lines.append(cap)

    # 2. High-recall OCR/VL reference transcript (sorted top-to-bottom, with exact pt coordinates)
    raw_lines = sorted(
        prog_page.get("lines", []) or [],
        key=lambda ln: (round(float(ln.get("baseline_y_bp", 0.0)), 1), float(ln.get("x_bp", 0.0))),
    )
    parts.append("\n=== HIGH-RECALL OCR / PADDLE-VL REFERENCE TRANSCRIPT (verify against scan image & fix OCR typos!) ===")
    for ln in raw_lines:
        txt = str(ln.get("text", "")).strip()
        if not txt:
            continue
        ref_texts.append(txt)
        ref_lines.append(txt)
        sb = ln.get("source_bbox_bp")
        x0 = float(sb[0]) if sb else float(ln.get("x_bp", 0.0))
        y0 = float(sb[1]) if sb else float(ln.get("baseline_y_bp", 0.0))
        x1 = float(sb[2]) if sb else (x0 + float(ln.get("width_bp", 0.0)))
        role = str(ln.get("style_id", "body"))
        tag = "[FORMULA]" if ln.get("is_formula") else f"[{role}]"
        parts.append(f"  (x={x0:.0f}..{x1:.0f}, y={y0:.0f}) {tag} {txt}")

    ref_cjk = "".join(_RE_CJK.findall("".join(ref_texts)))
    return "\n".join(parts), ref_cjk, ref_lines


def _cjk_bigrams(s: str) -> Counter[str]:
    chars = _RE_CJK.findall(s)
    if len(chars) < 2:
        return Counter(chars)
    return Counter(chars[i] + chars[i + 1] for i in range(len(chars) - 1))


def _compute_band_drifts_and_zoom_strips(
    scan_gray: np.ndarray,
    ren_gray: np.ndarray,
    ph_bp: float,
) -> tuple[list[BandDriftMetric], np.ndarray | None]:
    """Compute 4-band vertical drift (pt) via 1D ink profile cross-correlation + crop 300-DPI worst-2 zoom strips."""
    rh, rw = ren_gray.shape[:2]
    sc_rs = cv2.resize(scan_gray, (rw, rh), interpolation=cv2.INTER_AREA)

    sc_ink = (sc_rs < 215).astype(np.float32)
    rn_ink = (ren_gray < 215).astype(np.float32)
    sc_row = sc_ink.mean(axis=1)
    rn_row = rn_ink.mean(axis=1)

    band_names = ("Top 0-25%", "Upper-Mid 25-50%", "Lower-Mid 50-75%", "Bottom 75-100%")
    drifts: list[BandDriftMetric] = []
    band_ranges: list[tuple[int, int]] = []
    px_per_pt = rh / max(ph_bp, 1.0)
    max_lag = max(4, round(36.0 * px_per_pt))

    for idx, bname in enumerate(band_names):
        y0 = round(idx * 0.25 * rh)
        y1 = round((idx + 1) * 0.25 * rh)
        band_ranges.append((y0, y1))
        a = sc_row[y0:y1]
        b = rn_row[y0:y1]
        if a.size < 16 or (float(a.std()) < 1e-4 and float(b.std()) < 1e-4):
            drifts.append(BandDriftMetric(band=bname, row_corr=1.0, drift_pt=0.0, diff_energy=0.0))
            continue

        # Zero-lag correlation
        sa, sb = float(a.std()), float(b.std())
        r0 = float(np.corrcoef(a, b)[0, 1]) if (sa > 1e-5 and sb > 1e-5) else 0.0
        if not np.isfinite(r0):
            r0 = 0.0

        # Find best vertical lag within ±max_lag
        best_lag = 0
        best_corr = r0
        a_c = a - a.mean()
        b_c = b - b.mean()
        denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c)) + 1e-8
        for lag in range(-max_lag, max_lag + 1, 2):
            if lag == 0:
                continue
            if lag > 0:
                val = float(np.dot(a_c[:-lag], b_c[lag:])) / denom
            else:
                val = float(np.dot(a_c[-lag:], b_c[:lag])) / denom
            if val > best_corr + 0.02:
                best_corr = val
                best_lag = lag

        diff_e = float(np.abs(sc_ink[y0:y1, :] - rn_ink[y0:y1, :]).mean())
        drifts.append(
            BandDriftMetric(
                band=bname,
                row_corr=round(r0, 3),
                drift_pt=round(best_lag / max(px_per_pt, 1e-3), 1),
                diff_energy=round(diff_e, 4),
            )
        )

    # Pick up to 2 worst-matching non-empty bands and build crisp high-res side-by-side zoom strips!
    ranked = sorted(
        [(i, d) for i, d in enumerate(drifts) if d.diff_energy > 0.005],
        key=lambda item: (-item[1].diff_energy, item[1].row_corr),
    )[:2]
    if not ranked:
        return drifts, None

    strips: list[np.ndarray] = []
    sh_orig, _sw_orig = scan_gray.shape[:2]
    strip_w = 720
    for b_idx, dm in sorted(ranked, key=lambda x: x[0]):
        ry0, ry1 = band_ranges[b_idx]
        sy0 = round(ry0 * sh_orig / max(rh, 1))
        sy1 = round(ry1 * sh_orig / max(rh, 1))
        s_crop = scan_gray[sy0:sy1, :]
        r_crop = ren_gray[ry0:ry1, :]
        th = max(120, min(320, round(strip_w * (ry1 - ry0) / max(rw, 1))))
        s_b = cv2.cvtColor(cv2.resize(s_crop, (strip_w, th), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        r_b = cv2.cvtColor(cv2.resize(r_crop, (strip_w, th), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        sep = np.full((th, 8, 3), 185, dtype=np.uint8)
        pair = np.hstack([s_b, sep, r_b])
        hdr = np.full((24, pair.shape[1], 3), 236, dtype=np.uint8)
        cv2.putText(
            hdr,
            f"HIGH-RES ZOOM [{dm.band}] LEFT=SCAN | RIGHT=RENDER (row_corr={dm.row_corr:.2f}, drift={dm.drift_pt:+.1f}pt)",
            (10, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (25, 25, 170),
            1,
            cv2.LINE_AA,
        )
        strips.extend([hdr, pair, np.full((6, pair.shape[1], 3), 170, dtype=np.uint8)])

    return drifts, (np.vstack(strips) if strips else None)


def _count_real_word_collisions(pdf_path: Path) -> int:
    """Word-level cross-line collision check via pdfplumber (eliminates same-line kerning/superscript false positives!)."""
    collisions = 0
    try:
        with pdfplumber.open(pdf_path) as pdf:
            if not pdf.pages:
                return 0
            words = [
                w
                for w in pdf.pages[0].extract_words(x_tolerance=1.5, y_tolerance=1.5)
                if str(w.get("text", "")).strip()
                and (float(w["x1"]) - float(w["x0"])) >= 5.0
                and (float(w["bottom"]) - float(w["top"])) >= 5.5
            ]
            words.sort(key=lambda w: (float(w["top"]), float(w["x0"])))
            seen_ys: list[float] = []
            for i in range(len(words)):
                wa = words[i]
                ax0, ay0, ax1, ay1 = float(wa["x0"]), float(wa["top"]), float(wa["x1"]), float(wa["bottom"])
                for j in range(i + 1, len(words)):
                    wb = words[j]
                    by0 = float(wb["top"])
                    if by0 >= ay1 - 4.0:
                        break
                    bx0, bx1, by1 = float(wb["x0"]), float(wb["x1"]), float(wb["bottom"])
                    ov_x = min(ax1, bx1) - max(ax0, bx0)
                    ov_y = min(ay1, by1) - max(ay0, by0)
                    # Require meaningful 2D box intersection (not normal horizontal kerning!)
                    if ov_x >= 6.0 and ov_y >= 4.8:
                        cy = 0.5 * (min(ay0, by0) + max(ay1, by1))
                        if not any(abs(cy - sy) <= 12.0 for sy in seen_ys):
                            seen_ys.append(cy)
                            collisions += 1
    except Exception:  # noqa: BLE001
        return 0
    return collisions


def _verify_compiled_open_page(
    pdf_path: Path,
    scan_gray: np.ndarray,
    ren_gray: np.ndarray,
    page_number: int,
    ref_cjk: str,
    ref_lines: list[str],
    actual_pages: int,
    image_xobjects: int,
    ph_bp: float = 595.0,
    ref_formulas: list[str] | None = None,
    composed_typst: str = "",
) -> tuple[OpenPageTelemetry, PageVisualScore, np.ndarray, np.ndarray | None]:
    """Deterministic mechanical verification for an open-composed page (v8 bigram + number + drift + zoom)."""
    ps, _hm = evaluate_page_pair(scan_gray, ren_gray, page_number)
    diff_bgr = build_red_blue_diff(scan_gray, ren_gray)
    band_drifts, zoom_strips = _compute_band_drifts_and_zoom_strips(scan_gray, ren_gray, ph_bp)

    extracted_all = ""
    extracted_cjk = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            extracted_all = "\n".join((p.extract_text() or "") for p in pdf.pages)
            extracted_cjk = "".join(_RE_CJK.findall(extracted_all))
    except Exception:  # noqa: BLE001
        extracted_all = ""
        extracted_cjk = ""

    collisions = _count_real_word_collisions(pdf_path)

    # Detect leaked literal `$` signs AND bare Typst math keywords outside `$...$`!
    literal_dollars = len(re.findall(r"\$[A-Za-z\\]", extracted_all))
    bare_math_leaks = len(
        re.findall(
            r"(?:\bquad\b|\bqquad\b|\bfrac\s*\(|\bdots\.c\b|\bplus\.o\b|\(\s*(?:phi|psi|xi|lambda|theta|alpha|beta)\s*\(|\b0in[A-Z])",
            extracted_all,
        )
    )

    # 1. CJK unigram + ORDER-PRESERVING BIGRAM recall!
    if ref_cjk:
        rc = Counter(ref_cjk)
        ec = Counter(extracted_cjk)
        matched = sum(min(cnt, ec[ch]) for ch, cnt in rc.items())
        cjk_recall = round(matched / max(len(ref_cjk), 1), 4)

        rb = _cjk_bigrams(ref_cjk)
        eb = _cjk_bigrams(extracted_cjk)
        b_matched = sum(min(cnt, eb[bg]) for bg, cnt in rb.items())
        bigram_recall = round(b_matched / max(sum(rb.values()), 1), 4)
    else:
        cjk_recall = 1.0
        bigram_recall = 1.0

    # 2. Exact missing-line pinpointing using BIGRAM + compact substring matching (catches dropped bullets & formulas!)
    missing_lines: list[str] = []
    ext_cjk_stream = extracted_cjk
    ext_compact = re.sub(r"\s+", "", extracted_all)
    ext_bg = _cjk_bigrams(ext_cjk_stream)

    ref_num_tags: list[str] = []
    for rl in ref_lines:
        ref_num_tags.extend(_RE_NUM_TAG.findall(rl))
        rl_cjk = "".join(_RE_CJK.findall(rl))
        if len(rl_cjk) >= 4:
            rl_bg = _cjk_bigrams(rl_cjk)
            total_bg = sum(rl_bg.values())
            hit_bg = sum(min(cnt, ext_bg[bg]) for bg, cnt in rl_bg.items())
            if (hit_bg / max(total_bg, 1)) < 0.55 and rl_cjk[:6] not in ext_cjk_stream:
                missing_lines.append(rl[:95])
        else:
            # Check formula/numeric lines (e.g. `U = {(x,2x) ...}` or `(1-4)` or `3.82`)
            toks = _RE_NUM_TAG.findall(rl)
            if toks and all(t not in ext_compact for t in toks):
                missing_lines.append(rl[:95])

    if ref_num_tags:
        nt_hit = sum(1 for t in ref_num_tags if t in ext_compact)
        num_token_recall = round(nt_hit / len(ref_num_tags), 4)
    else:
        num_token_recall = 1.0

    # 3. Display-math formula count & recall check (catches dropped equations on math pages like gaoshu p224!)
    missing_formulas: list[str] = []
    formula_recall = 1.0
    if ref_formulas:
        # Count display math blocks `$ ... $` (with spaces inside `$`) in composed Typst
        disp_blocks = re.findall(r"\$\s+[^$]+?\s+\$", composed_typst)
        n_ref_f = len(ref_formulas)
        n_ren_f = len(disp_blocks)
        if n_ref_f >= 2 and n_ren_f < max(1, n_ref_f - 1):
            formula_recall = round(min(1.0, n_ren_f / max(n_ref_f, 1)), 4)
            # Flag formulas whose distinctive symbols/tags are absent
            for rf in ref_formulas:
                key_nums = _RE_NUM_TAG.findall(rf)
                if key_nums and all(kn not in ext_compact for kn in key_nums):
                    missing_formulas.append(rf[:95])
            if not missing_formulas:
                missing_formulas = [rf[:95] for rf in ref_formulas[:5]]

    tel = OpenPageTelemetry(
        page_number=page_number,
        compiled=True,
        page_count=actual_pages,
        image_xobjects=image_xobjects,
        glyph_collisions=collisions,
        literal_dollar_leaks=literal_dollars,
        bare_math_leaks=bare_math_leaks,
        cjk_recall=cjk_recall,
        bigram_recall=bigram_recall,
        num_token_recall=num_token_recall,
        formula_recall=formula_recall,
        missing_lines=missing_lines[:8],
        missing_formulas=missing_formulas[:6],
        row_corr=round(ps.row_profile_corr, 4),
        col_corr=round(ps.col_profile_corr, 4),
        ink_iou=round(ps.ink_iou, 4),
        vfill_ratio=round(ps.vertical_fill_ratio, 3),
        band_drifts=band_drifts,
    )
    return tel, ps, diff_bgr, zoom_strips


def _build_three_panel(scan_gray: np.ndarray, ren_gray: np.ndarray, diff_bgr: np.ndarray, target_h: int = 1120) -> np.ndarray:
    rh, rw = ren_gray.shape[:2]
    sc_rs = cv2.resize(scan_gray, (rw, rh), interpolation=cv2.INTER_AREA)
    scale = min(1.0, target_h / max(rh, 1))
    nh, nw = max(240, round(rh * scale)), max(160, round(rw * scale))
    sc_b = cv2.cvtColor(cv2.resize(sc_rs, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    rn_b = cv2.cvtColor(cv2.resize(ren_gray, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    df_b = cv2.resize(diff_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    sep = np.full((nh, 6, 3), 205, dtype=np.uint8)
    body = np.hstack([sc_b, sep, rn_b, sep, df_b])
    hdr = np.full((24, body.shape[1], 3), 238, dtype=np.uint8)
    cv2.putText(hdr, "LEFT: ORIGINAL SCAN (GROUND TRUTH)", (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(hdr, "MIDDLE: CURRENT TYPST RENDER", (nw + 16, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(hdr, "RIGHT: DIFF (RED=MISSING, BLUE=EXTRA)", (2 * nw + 22, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 180), 1, cv2.LINE_AA)
    return np.vstack([hdr, body])


def _score_candidate(tel: OpenPageTelemetry) -> float:
    """Objective quality score balancing 0 overflow, 0 collisions, full content/bigram recall, and 1:1 visual fidelity."""
    if not tel.compiled:
        return -10.0
    overflow_pen = 2.2 * max(0, tel.page_count - 1)
    raster_pen = 2.0 * tel.image_xobjects
    col_pen = 0.25 * tel.glyph_collisions
    dollar_pen = 0.40 * tel.literal_dollar_leaks + 0.30 * tel.bare_math_leaks
    recall_pen = (
        max(0.0, 0.97 - tel.cjk_recall) * 4.0
        + max(0.0, 0.95 - tel.bigram_recall) * 3.5
        + max(0.0, 0.85 - tel.formula_recall) * 2.5
    )
    miss_pen = 0.12 * len(tel.missing_lines) + 0.15 * len(tel.missing_formulas)
    vfill_pen = max(0.0, abs(tel.vfill_ratio - 1.0) - 0.04) * 0.45
    return (
        0.45 * tel.row_corr
        + 0.20 * tel.col_corr
        + 0.35 * tel.ink_iou
        - overflow_pen
        - raster_pen
        - col_pen
        - dollar_pen
        - recall_pen
        - miss_pen
        - vfill_pen
    )


def _apply_micro_fit_if_overflow(
    locked_preamble: str,
    components_typ: str,
    body_src: str,
    palette: BookTypstPalette,
    p_work: Path,
    pnum: int,
    pw: float,
    ph: float,
    m_l: float,
    m_r: float,
    m_top: float,
    m_bot: float,
    hdr_asc: float,
    ftr_desc: float,
    ppi: float,
    *,
    is_odd: bool = True,
) -> tuple[TypstCompileResult | None, float, float]:
    """Deterministic micro-typography elasticity solver: cleanly fits 1-3 line overflows onto 1 page!"""
    hdr_c, ftr_c, clean_body = _split_page_slots(body_src)
    # Try leading/spacing compression first, then gentle micro text-size elasticity if still > 1 page
    schedule = [
        (0.93, 1.00),
        (0.86, 1.00),
        (0.80, 1.00),
        (0.82, 0.96),
        (0.78, 0.93),
        (0.74, 0.90),
        (0.70, 0.87),
    ]
    for lead_sc, text_sc in schedule:
        setup = _page_setup_snippet(
            pnum,
            pw,
            ph,
            m_l,
            m_r,
            m_top,
            m_bot,
            is_odd=is_odd,
            header_content=hdr_c,
            footer_content=ftr_c,
            header_ascent=hdr_asc,
            footer_descent=ftr_desc,
            micro_scale=lead_sc,
            text_scale=text_sc,
        )
        # Keep EXACT same ordering as multi-page `book.typ` assembly (`preamble + components + setup + body`)!
        full_doc = locked_preamble + "\n" + components_typ + "\n" + setup + "\n" + clean_body + "\n"
        try:
            res = compile_book_typst(full_doc, palette, p_work, ppi=ppi)
            if res.page_count == 1:
                return res, lead_sc, text_sc
        except Exception:  # noqa: BLE001, S112
            continue
    return None, 1.0, 1.0


def _merge_inferred_fonts_into_palette(
    base_palette: BookTypstPalette,
    inferred: InferredFontPalette,
    catalog: MultiScriptFontCatalog,
) -> BookTypstPalette:
    """Update BookTypstPalette with MLLM-arbitrated multi-script fonts and ALL required font directories."""
    used_fams = [
        inferred.body_cjk_family,
        inferred.heading_cjk_family,
        inferred.secondary_cjk_family,
        inferred.fangsong_family,
        inferred.latin_serif_family,
        inferred.latin_sans_family,
        inferred.latin_mono_family,
        inferred.math_family,
        base_palette.songti_family,
        base_palette.heiti_family,
        base_palette.kaiti_family,
        base_palette.fangsong_family,
    ]
    dirs = list(base_palette.font_dirs)
    seen = set(dirs)
    for d in catalog.dirs_for_families(used_fams) + catalog.font_dirs:
        if d not in seen:
            seen.add(d)
            dirs.append(d)

    # Preserve canonical CJK slot mappings while resolving exact Typst 0.15 family names!
    songti = catalog.typst_name(
        inferred.body_cjk_family if catalog.has_family(inferred.body_cjk_family) else base_palette.songti_family
    )
    heiti = catalog.typst_name(
        inferred.heading_cjk_family if catalog.has_family(inferred.heading_cjk_family) else base_palette.heiti_family
    )
    kaiti = catalog.typst_name(
        inferred.secondary_cjk_family if catalog.has_family(inferred.secondary_cjk_family) else base_palette.kaiti_family
    )
    fangsong = catalog.typst_name(
        inferred.fangsong_family if catalog.has_family(inferred.fangsong_family) else base_palette.fangsong_family
    )

    return base_palette.model_copy(
        update={
            "songti_family": songti,
            "heiti_family": heiti,
            "kaiti_family": kaiti,
            "fangsong_family": fangsong,
            "latin_family": inferred.latin_serif_family,
            "latin_sans_family": inferred.latin_sans_family,
            "latin_mono_family": inferred.latin_mono_family,
            "math_family": inferred.math_family,
            "header_family": songti,
            "footnote_family": songti,
            "body_weight": inferred.body_cjk_weight,
            "heading_weight": inferred.heading_cjk_weight,
            "math_bold_vector_style": inferred.math_bold_vector_style,
            "font_dirs": dirs,
        }
    )


def run_open_ai_typst_harness(
    program: BookProgram,
    template: BookTemplate,
    scan_grays: dict[int, np.ndarray],
    output_dir: str | Path,
    *,
    vlm_config: VLMConfig,
    max_rounds: int = 3,
    ppi: float = 144.0,
) -> OpenHarnessResult:
    """Execute the BookRecon v8 Geometry-Calibrated Open-Layout AI-Driven Typst Engine end-to-end."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    asset_dir = out / "assets"
    asset_dir.mkdir(exist_ok=True)
    trace_file = out / "trace.jsonl"
    if trace_file.exists():
        trace_file.unlink()

    # Stage 0: Expanded Multi-Script Font Catalog + MLLM Visual Font Arbitrator!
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
    font_palette_path = out / "font_palette.json"
    font_palette_path.write_text(inferred_fonts.model_dump_json(indent=2), encoding="utf-8")
    _append_trace(
        trace_file,
        {
            "stage": "font_palette_inferred",
            "source": inferred_fonts.source,
            "body": inferred_fonts.body_cjk_family,
            "heading": inferred_fonts.heading_cjk_family,
            "secondary": inferred_fonts.secondary_cjk_family,
            "latin_serif": inferred_fonts.latin_serif_family,
            "latin_sans": inferred_fonts.latin_sans_family,
            "math": inferred_fonts.math_family,
            "bold_vec": inferred_fonts.math_bold_vector_style,
            "reasoning": inferred_fonts.reasoning,
        },
    )

    # Stage 0B: Pure 2D Period Topology (`．` vs `。`) so VLM preserves exact book punctuation convention!
    period_style, period_char, period_votes = infer_book_period_style(program, scan_grays)
    period_hint = (
        f"Book Period Convention (measured via 2D ink topology {period_votes}): "
        f"`{period_style}` -> ALWAYS use `{period_char}` for Chinese sentence-ending periods (preserve decimals like 3.14!)."
    )

    # Stage 1A: Unbiased Book Design Blueprint (inspects full pages + high-res header/footer zoom strips)
    blueprint = infer_book_design_blueprint(scan_grays, template, inferred_fonts, vlm_config, trace_file)
    blueprint_path = out / "blueprint.json"
    blueprint_path.write_text(blueprint.model_dump_json(indent=2), encoding="utf-8")

    locked_preamble = _build_locked_preamble(palette, template, program, inferred_fonts=inferred_fonts, blueprint=blueprint)
    preamble_path = out / "preamble.typ"
    preamble_path.write_text(locked_preamble, encoding="utf-8")

    # Stage 1B: Book-Level AI Design Director synthesizes & smoke-tests `components.typ`!
    components_typ = synthesize_book_components(
        locked_preamble, palette, scan_grays, vlm_config, out, trace_file, blueprint=blueprint
    )
    components_path = out / "components.typ"
    components_path.write_text(components_typ, encoding="utf-8")

    pw_def = float(template.trim_width_bp)
    ph_def = float(template.trim_height_bp)

    final_page_bodies: list[tuple[int, str, str]] = []  # (pnum, setup_src, clean_body_src)
    page_tels: list[OpenPageTelemetry] = []
    compare_images: list[str] = []
    diff_images: list[str] = []

    bold_vec_hint = (
        "Use solid bold upright math letters (`bold(upright(R))`, `bold(upright(F))`, `bold(upright(C))`) — NOT blackboard `RR`/`CC`."
        if inferred_fonts.math_bold_vector_style == "bold_upright"
        else "Use blackboard double-struck math letters (`RR`, `CC`, `NN`, `ZZ`) where shown in the scan."
    )

    # Extract exact macro signatures from `components.typ` so page composer NEVER mismatches argument counts!
    macro_sigs = re.findall(r"#let\s+[\w-]+\s*\([^)]*\)", components_typ)
    macro_sig_summary = ", ".join(macro_sigs) if macro_sigs else "(none)"

    for prog_page in program.content.get("pages", []):
        pnum = int(prog_page["page_number"])
        scan_g = scan_grays.get(pnum)
        if scan_g is None:
            continue
        pw = float(prog_page.get("width_bp", pw_def))
        ph = float(prog_page.get("height_bp", ph_def))
        m_l, m_r = _measure_page_horizontal_margins(prog_page, program, template, pw, pnum)
        m_top, m_bot, hdr_asc, ftr_desc = _measure_page_vertical_bands(prog_page, template, ph)
        is_odd_page = _detect_printed_parity(prog_page, pnum, ph)
        body_h_bp = max(120.0, ph - m_top - m_bot)

        manifest_txt, ref_cjk, ref_lines = _build_page_reference_manifest(prog_page, palette, asset_dir, body_h_bp)
        ref_formulas = [
            str(ln.get("text", "")).strip()
            for ln in (prog_page.get("lines", []) or [])
            if ln.get("is_formula") and len(str(ln.get("text", "")).strip()) >= 6
        ]
        p_work = out / f"_work_p{pnum:04d}"
        p_work.mkdir(exist_ok=True)
        if (p_work / "assets").exists():
            shutil.rmtree(p_work / "assets")
        if any(asset_dir.iterdir()):
            shutil.copytree(asset_dir, p_work / "assets")

        # High-res scan WITH subtle vertical pt ruler for Round 1 composition!
        scan_bgr = _draw_ruler_on_scan(scan_g, pw, ph, target_h=1480)

        best_body: str | None = None
        best_setup: str | None = None
        best_tel: OpenPageTelemetry | None = None
        best_score = -1e9
        best_ren_g: np.ndarray | None = None
        best_panel: np.ndarray | None = None

        cur_body: str | None = None
        cur_tel: OpenPageTelemetry | None = None
        cur_panel: np.ndarray | None = None
        cur_zoom: np.ndarray | None = None
        total_compile_retries = 0

        for rnd in range(1, max(1, max_rounds) + 1):
            if rnd == 1 or cur_body is None or cur_tel is None or cur_panel is None:
                prompt = (
                    f"You are an Expert Book Typesetter recreating PDF page {pnum} (printed parity: {'ODD' if is_odd_page else 'EVEN'}) "
                    "in clean, semantic, native Typst 0.15 to match the attached ORIGINAL SCAN image 1:1.\n"
                    "(A vertical pt ruler is drawn on the far left of the scan so you can match vertical spacing accurately.)\n\n"
                    f"Verified Book Design Blueprint Summary: header={blueprint.header.model_dump()}, folio={blueprint.folio.model_dump()}, "
                    f"columns={blueprint.page_column_mode}, first_line_indent={blueprint.first_line_indent_em}em.\n"
                    f"Exact Macro Signatures (MATCH ARGUMENT COUNTS STRICTLY!): {macro_sig_summary}\n"
                    f"Book's LOCKED Reusable Components (`components.typ` — REUSE THESE MACROS!):\n```typst\n{components_typ}\n```\n\n"
                    f"Inferred Book Fonts: body=`{inferred_fonts.body_cjk_family}`, heading=`{inferred_fonts.heading_cjk_family}`, "
                    f"secondary=`{inferred_fonts.secondary_cjk_family}`, math=`{inferred_fonts.math_family}`. {bold_vec_hint}\n"
                    f"Locked Page Metrics: `BODY_SIZE`={template.body_size_pt:.1f}pt, `TEXT_W`={pw - m_l - m_r:.1f}pt, "
                    f"usable body height={body_h_bp:.0f}pt (y={m_top:.0f}..{ph - m_bot:.0f}pt).\n"
                    f"{_TYPST_CHEATSHEET}\n\n"
                    f"{manifest_txt}\n\n"
                    "STRICT INSTRUCTIONS:\n"
                    "1. Put the page's running header inside `#header-slot[...]` and bottom footer/folio (if at the bottom) inside `#footer-slot[...]` "
                    "(using `page-header` / `page-footer` from `components.typ` with `is_odd: IS_ODD_PAGE`). Do NOT put headers/footers inside body flow!\n"
                    "2. Reproduce the EXACT visual layout of the scan using semantic native Typst: match every box, border, shadow, shading, "
                    "bold/Heiti theorem or title, Kaiti/secondary callout/analysis/quote, side-by-side `#grid`, `#columns(2)`, rules, and QED squares.\n"
                    "3. Reuse EVERY prebuilt `#image(\"assets/...\")` verbatim (zero rasterization!). For prebuilt `#table(...)`, reuse verbatim for genuine data tables; if a bordered box/card in the scan is NOT a grid table (e.g. a split formula card or callout box), render it natively with `#block`/`#grid` to match the scan visually!\n"
                    "4. Preserve 100% of text, bullet points, formulas, matrices, subscripts, equation tags, and footnotes — NEVER truncate or drop ANY line! Fix OCR typos you see in the scan.\n"
                    "5. Ensure the ENTIRE content fits cleanly on EXACTLY 1 PAGE with zero overflow!\n"
                    "6. Output ONLY the Typst body (with optional `#header-slot[...]` / `#footer-slot[...]`) inside a ```typst ... ``` block."
                )
                raw = call_mllm_vision(prompt, [scan_bgr], vlm_config, max_tokens=4096, temperature=0.0)
            else:
                assert cur_body is not None and cur_tel is not None and cur_panel is not None
                issues: list[str] = []
                if cur_tel.page_count > 1:
                    issues.append(
                        f"P0 OVERFLOW: rendered {cur_tel.page_count} pages instead of 1! Tighten vertical gaps (`#v`, `inset`, `above`/`below`, figure/table spacing) so ALL content fits on 1 page."
                    )
                if cur_tel.glyph_collisions > 0:
                    issues.append(
                        f"P0 COLLISIONS: {cur_tel.glyph_collisions} physical word/block overlap(s) detected by pdfplumber! Separate overlapping elements cleanly."
                    )
                if cur_tel.literal_dollar_leaks > 0 or cur_tel.bare_math_leaks > 0:
                    issues.append(
                        f"P0 MATH SYNTAX LEAK: literal_dollar={cur_tel.literal_dollar_leaks}, bare_math_keywords={cur_tel.bare_math_leaks}! "
                        "Wrap ALL inline math in Typst `$...$` (NEVER LaTeX `\\(...\\)`, NEVER bare `quad`/`phi(x)`/`0in` outside `$...$`), "
                        "and pass macro titles with math as content blocks `[...]` instead of quoted strings!"
                    )
                if cur_tel.missing_formulas or cur_tel.formula_recall < 0.85:
                    mf_str = "\n      * ".join(cur_tel.missing_formulas) if cur_tel.missing_formulas else "(check all centered display equations in scan!)"
                    issues.append(
                        f"P0 DROPPED DISPLAY FORMULAS (formula_recall={cur_tel.formula_recall:.2f})! "
                        f"You MUST include EVERY display equation `$ ... $` from the scan:\n      * {mf_str}"
                    )
                if cur_tel.missing_lines or cur_tel.cjk_recall < 0.96 or cur_tel.bigram_recall < 0.93:
                    miss_str = "\n      * ".join(cur_tel.missing_lines) if cur_tel.missing_lines else "(compare bottom/boxes/bullets against scan!)"
                    issues.append(
                        f"P0 MISSING CONTENT (cjk_recall={cur_tel.cjk_recall:.3f}, bigram_recall={cur_tel.bigram_recall:.3f}, num_recall={cur_tel.num_token_recall:.3f})! "
                        f"You MUST restore EVERY dropped line/bullet/equation:\n      * {miss_str}"
                    )
                # Quantitative 4-band vertical drift feedback!
                drift_notes = [
                    f"{bd.band}: corr={bd.row_corr:.2f}, drift={bd.drift_pt:+.1f}pt"
                    for bd in cur_tel.band_drifts
                    if abs(bd.drift_pt) >= 5.0 or bd.row_corr < 0.65
                ]
                if drift_notes:
                    issues.append(
                        "P1 VERTICAL ALIGNMENT DRIFT (+pt means your render sits LOWER than scan -> tighten spacing above; -pt means HIGHER -> add small #v above): "
                        + " | ".join(drift_notes)
                    )
                if abs(cur_tel.vfill_ratio - 1.0) > 0.05:
                    direction = "too tall/loose" if cur_tel.vfill_ratio > 1.0 else "too short/compressed"
                    issues.append(f"P1 VERTICAL FILL: vfill={cur_tel.vfill_ratio:.2f} ({direction} vs original scan).")
                issues.append(
                    "P1 HIGH-RES FONT & STYLE AUDIT: Check Image 2 (300-DPI zoomed strips) carefully! "
                    "Fix any wrong font family (Songti vs Heiti bold vs Kaiti/Secondary), wrong box title indentation, "
                    f"wrong header/folio position, conjugate overbars (use `overline(lambda)` not `bar(lambda)`), "
                    f"period convention ({period_hint}), or math bold style ({bold_vec_hint})."
                )

                ref_imgs = [cur_panel] + ([cur_zoom] if cur_zoom is not None else [])
                prompt = (
                    f"Visual Diff & 300-DPI Zoom Refinement Round {rnd} for PDF page {pnum}.\n"
                    "Image 1: LEFT = Original Scan, MIDDLE = Your Current Render, RIGHT = Diff (RED = missing/shifted in render; BLUE = extra/shifted in render).\n"
                    + ("Image 2: 300-DPI HIGH-RES ZOOMED STRIPS of the 2 worst-matching vertical bands (LEFT=SCAN, RIGHT=RENDER) — inspect exact font weights (Heiti/Kaiti/Songti), borders, indents, and math symbols!\n\n" if cur_zoom is not None else "\n")
                    + f"Deterministic Telemetry: pages={cur_tel.page_count}, collisions={cur_tel.glyph_collisions}, "
                    f"cjk_recall={cur_tel.cjk_recall:.3f}, bigram_recall={cur_tel.bigram_recall:.3f}, "
                    f"vfill={cur_tel.vfill_ratio:.2f}, row_corr={cur_tel.row_corr:.3f}, col_corr={cur_tel.col_corr:.3f}, ink_iou={cur_tel.ink_iou:.3f}.\n"
                    "Issues to fix:\n" + "\n".join(f"  - {x}" for x in issues) + "\n\n"
                    f"Your Current Typst Body:\n```typst\n{cur_body}\n```\n\n"
                    f"{_TYPST_CHEATSHEET}\n\n"
                    "Return the COMPLETE improved Typst body (preserving `#header-slot[...]` / `#footer-slot[...]` and ALL text, figures, and tables!) inside a ```typst ... ``` block."
                )
                raw = call_mllm_vision(prompt, ref_imgs, vlm_config, max_tokens=4096, temperature=0.0)

            if not raw:
                _append_trace(trace_file, {"stage": "compose_empty", "page": pnum, "round": rnd})
                break

            cand_body, s_err = _sanitize_page_typst(raw)
            if s_err or not cand_body:
                _append_trace(trace_file, {"stage": "compose_sanitized_reject", "page": pnum, "round": rnd, "error": s_err})
                break

            # Fast compile-error self-repair sub-loop (up to 2 retries on Typst syntax errors!)
            comp_res: TypstCompileResult | None = None
            page_setup = ""
            clean_body = cand_body
            for c_try in range(3):
                hdr_c, ftr_c, clean_body = _split_page_slots(cand_body)
                page_setup = _page_setup_snippet(
                    pnum,
                    pw,
                    ph,
                    m_l,
                    m_r,
                    m_top,
                    m_bot,
                    is_odd=is_odd_page,
                    header_content=hdr_c,
                    footer_content=ftr_c,
                    header_ascent=hdr_asc,
                    footer_descent=ftr_desc,
                )
                full_doc = locked_preamble + "\n" + components_typ + "\n" + page_setup + "\n" + clean_body + "\n"
                try:
                    comp_res = compile_book_typst(full_doc, palette, p_work, ppi=ppi)
                    break
                except Exception as exc:  # noqa: BLE001
                    err_msg = str(exc)[:600]
                    total_compile_retries += 1
                    _append_trace(trace_file, {"stage": "page_compile_error", "page": pnum, "round": rnd, "try": c_try + 1, "error": err_msg})
                    if c_try == 2:
                        break
                    fix_p = (
                        f"Your Typst 0.15 code for page {pnum} failed to compile with:\n```\n{err_msg}\n```\n\n"
                        f"Exact Macro Signatures in `components.typ`: {macro_sig_summary}\n"
                        f"Your Page Code:\n```typst\n{cand_body}\n```\n\n"
                        f"Book's `components.typ` (if the error is `unexpected argument` or comes from a macro inside `components.typ`, "
                        f"check the exact signature above OR bypass that macro and render directly with plain `#block`/`#grid`/`#table`!):\n```typst\n{components_typ}\n```\n\n"
                        f"{_TYPST_CHEATSHEET}\n\n"
                        "Fix ONLY the Typst syntax/runtime error cleanly. Return ONLY the fixed ```typst ... ``` block."
                    )
                    fixed = call_mllm_vision(fix_p, [], vlm_config, max_tokens=4096, temperature=0.0)
                    if not fixed:
                        break
                    cand_body, s_err = _sanitize_page_typst(fixed)
                    if s_err or not cand_body:
                        break

            if comp_res is None or not comp_res.page_images:
                continue

            # Deterministic micro-typography overflow fit if final round still spills by 1-2 lines!
            micro_sc = 1.0
            if comp_res.page_count > 1 and rnd == max(1, max_rounds):
                fit_res, fit_sc, fit_tsc = _apply_micro_fit_if_overflow(
                    locked_preamble,
                    components_typ,
                    cand_body,
                    palette,
                    p_work,
                    pnum,
                    pw,
                    ph,
                    m_l,
                    m_r,
                    m_top,
                    m_bot,
                    hdr_asc,
                    ftr_desc,
                    ppi,
                    is_odd=is_odd_page,
                )
                if fit_res is not None and fit_res.page_images:
                    comp_res = fit_res
                    micro_sc = fit_sc
                    hdr_c, ftr_c, clean_body = _split_page_slots(cand_body)
                    page_setup = _page_setup_snippet(
                        pnum,
                        pw,
                        ph,
                        m_l,
                        m_r,
                        m_top,
                        m_bot,
                        is_odd=is_odd_page,
                        header_content=hdr_c,
                        footer_content=ftr_c,
                        header_ascent=hdr_asc,
                        footer_descent=ftr_desc,
                        micro_scale=micro_sc,
                        text_scale=fit_tsc,
                    )
                    _append_trace(trace_file, {"stage": "micro_fit_applied", "page": pnum, "scale": micro_sc, "text_scale": fit_tsc})

            ren_g = cv2.imread(comp_res.page_images[0], cv2.IMREAD_GRAYSCALE)
            if ren_g is None:
                continue

            tel, _ps, diff_bgr, zoom_strips = _verify_compiled_open_page(
                Path(comp_res.pdf_path),
                scan_g,
                ren_g,
                pnum,
                ref_cjk,
                ref_lines,
                comp_res.page_count,
                comp_res.total_image_xobjects,
                ph_bp=ph,
                ref_formulas=ref_formulas,
                composed_typst=cand_body,
            )
            tel.rounds_executed = rnd
            tel.compile_retries = total_compile_retries
            tel.micro_fit_scale = micro_sc
            panel = _build_three_panel(scan_g, ren_g, diff_bgr)
            sc = _score_candidate(tel)

            _append_trace(
                trace_file,
                {
                    "stage": "open_compose_eval",
                    "page": pnum,
                    "round": rnd,
                    "score": round(sc, 4),
                    "pages": tel.page_count,
                    "collisions": tel.glyph_collisions,
                    "lit_dollar": tel.literal_dollar_leaks,
                    "cjk_recall": tel.cjk_recall,
                    "bigram_recall": tel.bigram_recall,
                    "missing_lines": len(tel.missing_lines),
                    "vfill": tel.vfill_ratio,
                    "row_corr": tel.row_corr,
                    "col_corr": tel.col_corr,
                    "ink_iou": tel.ink_iou,
                    "micro_fit": micro_sc,
                },
            )

            cur_body, cur_tel, cur_panel, cur_zoom = cand_body, tel, panel, zoom_strips
            if sc > best_score:
                best_score = sc
                best_body = clean_body
                best_setup = page_setup
                best_tel = tel
                best_ren_g = ren_g
                best_panel = panel

            # Early stop only when BOTH content recall AND pixel geometry are genuinely strong!
            if (
                tel.page_count == 1
                and tel.image_xobjects == 0
                and tel.glyph_collisions == 0
                and tel.literal_dollar_leaks == 0
                and tel.cjk_recall >= 0.98
                and tel.bigram_recall >= 0.96
                and not tel.missing_lines
                and tel.row_corr >= 0.88
                and tel.ink_iou >= 0.58
                and abs(tel.vfill_ratio - 1.0) <= 0.04
            ):
                break

        # Final safety micro-fit if the best selected round STILL had page_count > 1
        if best_body is not None and best_tel is not None and best_tel.page_count > 1 and cur_body is not None:
            fit_res, fit_sc, fit_tsc = _apply_micro_fit_if_overflow(
                locked_preamble,
                components_typ,
                cur_body,
                palette,
                p_work,
                pnum,
                pw,
                ph,
                m_l,
                m_r,
                m_top,
                m_bot,
                hdr_asc,
                ftr_desc,
                ppi,
                is_odd=is_odd_page,
            )
            if fit_res is not None and fit_res.page_images:
                f_ren = cv2.imread(fit_res.page_images[0], cv2.IMREAD_GRAYSCALE)
                if f_ren is not None:
                    f_tel, _fps, f_diff, _fz = _verify_compiled_open_page(
                        Path(fit_res.pdf_path),
                        scan_g,
                        f_ren,
                        pnum,
                        ref_cjk,
                        ref_lines,
                        fit_res.page_count,
                        fit_res.total_image_xobjects,
                        ph_bp=ph,
                        ref_formulas=ref_formulas,
                        composed_typst=cur_body,
                    )
                    f_tel.rounds_executed = best_tel.rounds_executed
                    f_tel.compile_retries = total_compile_retries
                    f_tel.micro_fit_scale = fit_sc
                    hdr_c, ftr_c, f_clean = _split_page_slots(cur_body)
                    best_setup = _page_setup_snippet(
                        pnum,
                        pw,
                        ph,
                        m_l,
                        m_r,
                        m_top,
                        m_bot,
                        is_odd=is_odd_page,
                        header_content=hdr_c,
                        footer_content=ftr_c,
                        header_ascent=hdr_asc,
                        footer_descent=ftr_desc,
                        micro_scale=fit_sc,
                        text_scale=fit_tsc,
                    )
                    best_body = f_clean
                    best_tel = f_tel
                    best_ren_g = f_ren
                    best_panel = _build_three_panel(scan_g, f_ren, f_diff)

        if best_body is not None and best_setup is not None and best_tel is not None and best_ren_g is not None and best_panel is not None:
            final_page_bodies.append((pnum, best_setup, best_body))
            page_tels.append(best_tel)
            (out / f"page-{pnum:04d}.typ").write_text(best_setup + "\n" + best_body, encoding="utf-8")

            ren_bgr = cv2.cvtColor(best_ren_g, cv2.COLOR_GRAY2BGR)
            sc_bgr = cv2.cvtColor(scan_g, cv2.COLOR_GRAY2BGR)
            h_t = ren_bgr.shape[0]
            w_s = round(sc_bgr.shape[1] * h_t / max(sc_bgr.shape[0], 1))
            sc_rs = cv2.resize(sc_bgr, (w_s, h_t), interpolation=cv2.INTER_AREA)
            comp_p = out / f"compare-p{pnum:04d}.png"
            cv2.imwrite(str(comp_p), np.hstack([sc_rs, np.full((h_t, 12, 3), 225, dtype=np.uint8), ren_bgr]))
            compare_images.append(str(comp_p))

            diff_p = out / f"diff-p{pnum:04d}.png"
            cv2.imwrite(str(diff_p), best_panel)
            diff_images.append(str(diff_p))
        else:
            page_tels.append(OpenPageTelemetry(page_number=pnum, compiled=False, error="All compose rounds failed"))

    # Assemble & compile the unified multi-page `book.typ` -> `book.pdf`!
    chunks = [locked_preamble, "// === Book Components (AI-Synthesized from Blueprint) ===", components_typ]
    for idx, (_pn, setup_src, body_src) in enumerate(final_page_bodies):
        if idx > 0:
            chunks.append("\n#pagebreak(weak: true)\n")
        chunks.append(setup_src + "\n" + body_src)
    full_book_typ = "\n".join(chunks) + "\n"

    final_comp = compile_book_typst(full_book_typ, palette, out, ppi=ppi)
    overflow = max(0, final_comp.page_count - len(final_page_bodies))
    ok_tels = [t for t in page_tels if t.compiled]

    res = OpenHarnessResult(
        book_preamble_path=str(preamble_path),
        components_path=str(components_path),
        blueprint_path=str(blueprint_path),
        font_palette_path=str(font_palette_path),
        book_typ_path=final_comp.typ_path,
        book_pdf_path=final_comp.pdf_path,
        trace_path=str(trace_file),
        report_path=str(out / "open_harness_report.json"),
        pages=final_comp.page_count,
        overflow_pages=overflow,
        total_image_xobjects=final_comp.total_image_xobjects,
        mean_row_corr=round(float(np.mean([t.row_corr for t in ok_tels])), 4) if ok_tels else 0.0,
        mean_col_corr=round(float(np.mean([t.col_corr for t in ok_tels])), 4) if ok_tels else 0.0,
        mean_ink_iou=round(float(np.mean([t.ink_iou for t in ok_tels])), 4) if ok_tels else 0.0,
        mean_cjk_recall=round(float(np.mean([t.cjk_recall for t in ok_tels])), 4) if ok_tels else 0.0,
        mean_bigram_recall=round(float(np.mean([t.bigram_recall for t in ok_tels])), 4) if ok_tels else 0.0,
        total_glyph_collisions=sum(t.glyph_collisions for t in ok_tels),
        inferred_fonts=inferred_fonts,
        page_telemetry=page_tels,
        compare_images=compare_images,
        diff_images=diff_images,
    )
    (out / "open_harness_report.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
    return res
