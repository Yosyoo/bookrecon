"""Centralized, domain-agnostic VLM prompts for BookRecon.

Design contract (strict Code vs. VLM responsibility boundary):
  - Deterministic Code owns: physical trim/margins/pitch/tracking, paragraph-level first-line
    indentation enforcement (`2em` vs `0em`), secondary-font blockquote gating, numbered-list
    escaping, bracket/math syntax repair, vector figure sizing & gray shading, and 2D table
    grid validation.
  - VLM owns: visual typeface/role discrimination on 300-DPI crops, book-wide semantic
    hierarchy inference, per-page semantic/spatial topology & OCR/formula repair, and
    balanced side-by-side visual QA.

Zero concrete test-book strings, section titles, captions, or OCR garbles belong in this file.
"""

from __future__ import annotations

import json
from typing import Any


def build_theme_api_doc(
    *,
    include_blockquote: bool = True,
    use_mitex: bool = False,
    custom_api_summary: str = "",
) -> str:
    """Return the locked `book_theme.typ` macro API exposed to per-page VLM composition."""
    bq_line = (
        "   - `#blockquote[...]` — Unbordered secondary-font (e.g. Kaiti/Fangsong) block quotation "
        "ONLY for `[QUOTE-CONT]` / `[QUOTE-NEW-PAR]` blocks; use `#noindent[...]` on the first "
        "paragraph ONLY when it is a page-top continuation (`[QUOTE-CONT]`).\n"
        if include_blockquote
        else ""
    )
    mitex_section = (
        "4. Math Essentials — DEFAULT PRIMARY CHANNEL: Native LaTeX via MiTeX (ZERO translation drift!):\n"
        "   - ALWAYS write inline math as `#mi(`...`)` and centered display equations as `#mitex(`...`)` using standard LaTeX "
        "(use RAW BACKTICKS `` `...` `` so backslashes like `\\frac`, `\\sqrt[3]{...}`, `\\int_a^b`, `\\begin{cases}...\\end{cases}`, "
        "`\\begin{aligned}...\\end{aligned}`, `\\\\`, `\\mathbf{Q}`, `\\widehat{AB}` work verbatim with ZERO escaping!).\n"
        "   - Copy verified `PP-FormulaNet+` LaTeX drafts straight into `#mitex(`...`)` (or `#eq-tag(tag: [(<Tag>)])[#mitex(`...`)]` when numbered).\n"
        "   - Never split a math expression across two separate macro calls; escape literal leading `*` only if printed on scan (`\\*`).\n"
        if use_mitex
        else "4. Math Essentials (Typst 0.15 Offline Fallback):\n"
        "   - Inline math `$...$`, display math `$ ... $` (spaces inside `$`). Never split `$...$` across two macro blocks!\n"
        "   - Fractions `frac(a, b)`, square root `sqrt(x)`, nth root `root(n, x)` (NEVER `sqrt(n, x)`!), "
        "centered dots `dots.c`, baseline dots `dots`, conjugate `overline(x)`, arc accent `arc(A B)`, upright differentials `dif x`.\n"
        "   - Always put spaces around binary/relation operators (`0 in U`, `a <= x <= b`).\n"
        "   - Matrices: `mat(delim: \"(\", a, b; c, d)` | Piecewise: `cases(expr1 \",\" & cond1, expr2 \",\" & cond2)`.\n"
        "   - Escape literal leading `*` only if visibly printed on the scan (`\\*`); use ASCII `,` inside `(...)`.\n"
    )
    custom_block = (
        f"\n5. Book-Specific Locked Theme Extensions (defined in Stage 1 for THIS book):\n{custom_api_summary.strip()}\n"
        if custom_api_summary.strip()
        else ""
    )
    return (
        "LOCKED BOOK THEME API (`book_theme.typ`) — USE THESE MACROS & ORTHOGONAL PRIMITIVES!\n"
        "(Per-page `#set page/par/text`, `#pagebreak`, and negative `#v(-...)` are forbidden; "
        "safe local layout primitives `grid`, `columns`, `pad`, `block`, `table`, `strong`, `emph` are allowed.)\n\n"
        "1. Page Master Slots (place at the very top of the page, never inside body flow):\n"
        "   - `#header-slot[#page-header([<Running Header>], folio: [<N>], is_odd: IS_ODD_PAGE)]` "
        "(omit `folio:` when folios sit in the footer; omit `#header-slot` on headerless openers)\n"
        "   - `#footer-slot[#page-footer([<N>], is_odd: IS_ODD_PAGE)]` "
        "(pass only the printed page number digits, preserving any leading zeros; omit decorations)\n\n"
        "2. Book-Wide Locked Hierarchy Macros:\n"
        "   - `#h1(align: center | left)[<Chapter / Major Title>]`\n"
        "   - `#h2(align: center | left, indent: 0em | 2em)[<Section Heading>]`\n"
        "   - `#h3(align: center | left, indent: 0em | 2em)[<Subsection Heading>]`\n"
        "   - `#center-line[...]` / `#right-line[...]` — Centered or flush-right standalone line\n"
        "   - `#theorem-box(title: [<Title>])[<Body>]` — Bordered theorem / definition box\n"
        "   - `#theorem-inline[<Body>]` — Unboxed theorem / definition / corollary paragraph\n"
        "   - `#example-block(top-rule: true|false, bottom-rule: true|false)[<Body>]` — Example container\n"
        "   - `#lead[<Label>]` — Bold/heading-font inline lead-in (e.g. proof / solution / example label)\n"
        "   - `#qed` — Flush-right end-of-proof marker\n"
        f"{bq_line}"
        "   - `#quote-box[...]` — Bordered secondary-font callout / quotation box\n"
        "   - `#callout-box(title: [<Title>])[...]` — Shaded or accent-bar callout / algorithm box\n"
        "   - `#table-block(caption: [<Caption>], caption-align: center|left, note: [<Source Note>])[#table(...)]` — "
        "Table container (reuse prebuilt `#table-block(...)` verbatim; `#vcell(\"...\")` renders vertical CJK headers)\n"
        "   - `#exercise-block[...]` — Compact numbered problem / answer / exercise container\n"
        "   - `#uwave[<Term>]` — Pure-vector baseline wavy underline\n"
        "   - `#fn[<Footnote text>]` — Inline footnote placed INSIDE the prose exactly where the marker appears "
        "(replaces the literal marker; NEVER leave the marker in prose and dump `#fn[...]` at the bottom of the page; "
        "NEVER repeat the marker inside `#fn[...]`)\n"
        "   - `#noindent[<Paragraph>]` — Flush-left (0pt) paragraph for `[PAR-FLUSH-0em]` starts only "
        "(normal `[PAR-INDENT-2em]` paragraphs are written as plain text without `#noindent`)\n\n"
        "3. Orthogonal Spatial, Alignment & Multi-Column Primitives:\n"
        "   - `#hanging(indent: 2em, size: none)[<Item>]` — Universal hanging-indent block (first line flush-left, "
        "wrapped continuation lines indented by `indent`; ideal for bibliographies, references, glossary entries)\n"
        "   - `#leader-row(indent: 0em, fill: \".\", size: none, bold: false, font-role: \"body\")[<Left>][<Right>]` — "
        "Universal left + flexible dot/gap leader + right-aligned row (ideal for TOC entries or tabular lists)\n"
        "   - `#eq-tag(tag: [(<Tag>)])[#mitex(`...`)]` — Centered display equation with same-line flush-right tag\n"
        "   - `#wrap-box(side: left|right, width: <pct>, note: [...], beside: [...], below: [...])` — "
        "Boxed sidebar with text flowing beside it and wrapping full-width underneath\n"
        "   - `#side-figure(side: left|right, width: <bw>pt, fig: \"assets/<file>\", caption: [...], below: [...])[<Beside prose>]` — "
        "Side-by-side text and vector figure using exact manifest physical width\n"
        "   - `#figure-row(items: ((fig: \"assets/<f1>\", width: <w1>pt, caption: [...]), ...))` — "
        "Horizontal row of 2–3 figures (stack two 2-item rows for a 2x2 grid)\n"
        "   - `#block-figure(fig: \"assets/<file>\", width: <bw>pt, caption: [...], note: [...])` — "
        "Centered standalone figure with exact manifest width and optional source note\n"
        "   - `#two-col[...][...]` | `#three-col[...][...][...]` | `#multi-col(cols: 2)[...]`\n\n"
        f"{mitex_section}"
        f"{custom_block}"
    )


def build_font_arbitration_prompt(
    *,
    stroke_clue: str,
    default_body: str,
    s4_tracking: float,
    avail_summary: dict[str, list[str]],
) -> str:
    """Prompt for Stage 0 300-DPI multi-script & per-role typeface arbitration."""
    return (
        "You are a Typeface Forensic Analyst comparing 300-DPI scan role crops (top half of image) "
        "against rendered candidate font specimens (bottom half of image).\n\n"
        f"{stroke_clue}"
        f"Pixel-domain body retrieval hint: `{default_body}` (estimated tracking={s4_tracking:+.3f}em).\n"
        "Match EACH scan role crop objectively to the closest rendered candidate specimen below:\n"
        "- `SCAN: BODY PROSE`: match BOTH script family (Songti / Fangsong / Heiti / Kaiti) AND visual "
        "stroke blackness/weight (`body_cjk_weight` should be `\"regular\"` for normal book text unless "
        "genuinely hairline-light or visibly medium-heavy).\n"
        "- `SCAN: HEADING / TITLE`: match BOTH script family AND stroke thickness (if headings have "
        "thick bold strokes, pick a candidate whose bold specimen actually renders thick bold strokes).\n"
        "- `SCAN: RUNNING HEADER` -> `header_cjk_role`: `\"heading\"` (sans/Heiti), `\"body\"` (Songti), "
        "`\"fangsong\"`, or `\"secondary\"` (Kaiti).\n"
        "- `SCAN: FOOTNOTE / NOTE` -> `footnote_cjk_role`: `\"body\"`, `\"fangsong\"`, `\"secondary\"`, or `\"heading\"`.\n"
        "- `SCAN: FIG/TBL CAPTION` -> `caption_cjk_role`: `\"heading\"` (Heiti) or `\"body\"` (Songti).\n"
        "- `SCAN: SECONDARY / QUOTE` -> `quote_cjk_role`: `\"secondary\"` (Kaiti), `\"fangsong\"`, or `\"body\"`.\n"
        "- `SCAN: LATIN & NUMERALS` and `SCAN: MATH FORMULA`: distinguish serif styles (Times-like, "
        "Computer Modern, Palatino, STIX) vs sans-serif, and bold upright vectors (`bold_upright`) vs "
        "double-struck blackboard (`blackboard`).\n\n"
        f"Valid exact family names on disk:\n{json.dumps(avail_summary, ensure_ascii=False)}\n\n"
        "Return ONLY a strict JSON object with these exact keys:\n"
        "{\n"
        '  "body_script_class": "songti|fangsong|sans_heiti|kaiti",\n'
        '  "body_cjk_family": "<exact family from cjk_body>",\n'
        '  "body_cjk_weight": "light|regular|medium",\n'
        '  "heading_cjk_family": "<exact family from cjk_heading>",\n'
        '  "heading_cjk_weight": "regular|medium|semibold|bold|heavy",\n'
        '  "secondary_cjk_family": "<exact family from cjk_secondary>",\n'
        '  "fangsong_family": "<exact fangsong family>",\n'
        '  "header_cjk_role": "body|heading|secondary|fangsong",\n'
        '  "footnote_cjk_role": "body|heading|secondary|fangsong",\n'
        '  "caption_cjk_role": "body|heading|secondary|fangsong",\n'
        '  "quote_cjk_role": "secondary|fangsong|body",\n'
        '  "latin_serif_family": "<exact family from latin_serif>",\n'
        '  "latin_sans_family": "<exact family from latin_sans>",\n'
        '  "latin_mono_family": "<exact family from latin_mono>",\n'
        '  "primary_latin_role": "serif|sans",\n'
        '  "math_family": "<exact family from math>",\n'
        '  "math_bold_vector_style": "bold_upright|blackboard",\n'
        '  "reasoning": "<1-2 concise sentences citing visual glyph features observed>"\n'
        "}"
    )


def build_stage1_hierarchy_prompt(
    *,
    has_detail_sheet: bool,
    census_banner: str,
    geom: dict[str, Any],
    trim_w_bp: float,
    trim_h_bp: float,
    body_size_pt: float,
    body_leading_pt: float,
    default_pg: Any,
    period_votes: dict[str, Any],
    period_style: str,
    period_char: str,
    has_circled_fn: bool,
    inferred_fonts: Any,
    hdr_rule_default: str,
    ftr_present_default: bool,
    ftr_dec_default: str,
    has_body_dividers: bool,
    heading_tiers: list[dict[str, Any]] | None = None,
) -> str:
    """Prompt for Stage 1 whole-book locked `BookHierarchySpec` inference (with open theme extension support)."""
    detail_clause = (
        ", and Image 3 (native-res detail crops of tables, footnotes, blockquotes, openers & theorems).\n"
        if has_detail_sheet
        else ".\n"
    )
    tiers_line = ""
    if heading_tiers:
        t_parts = [
            f"Tier{t['tier']}: ~{t['median_size_pt']}pt ({t['align']}"
            + (f", {t['script']}" if t.get("script") else "")
            + (f"/{t['weight']}" if t.get("weight") else "")
            + f", n={t['count']})"
            for t in heading_tiers
        ]
        tiers_line = f"- Unsupervised visual heading tiers (cross-page title height clustering): {'; '.join(t_parts)}\n"
    return (
        "You are a Book Typographic Architect.\n"
        "Inspect Image 1 (stratified exemplar pages sampled across the entire book, labeled with printed "
        "ODD/EVEN parity and archetype role), Image 2 (mirrored ODD/EVEN running header & footer zoom strips)"
        + detail_clause
        + "Infer ONE book-wide locked hierarchy & style contract applied identically to every page.\n\n"
        + census_banner
        + f"Measured Objective Facts (pixel-verified across {geom.get('pages_analyzed')} pages — do not contradict):\n"
        f"- Trim size: {trim_w_bp:.1f}pt x {trim_h_bp:.1f}pt | Body size: {body_size_pt:.1f}pt, pitch: {body_leading_pt:.1f}pt\n"
        f"{tiers_line}"
        f"- Mirrored margin reference: inner(gutter)={default_pg.margin_inner_pt:.1f}pt, "
        f"outer(fore-edge)={default_pg.margin_outer_pt:.1f}pt, "
        f"top={default_pg.margin_top_pt:.1f}pt, bottom={default_pg.margin_bottom_pt:.1f}pt\n"
        f"- Period topology ({period_votes}): `{period_style}` (`{period_char}`)\n"
        f"- Footnote marker soft hint (verify visually against bottom-of-page footnotes, not inline prose lists): "
        f"`{'circled' if has_circled_fn else 'arabic'}`\n"
        f"- Math bold vectors: `{inferred_fonts.math_bold_vector_style}`\n"
        f"- 300-DPI per-role scripts: header=`{inferred_fonts.header_cjk_role}` ({inferred_fonts.header_cjk_weight}), "
        f"footnote=`{inferred_fonts.footnote_cjk_role}`, source_note=`{inferred_fonts.source_note_cjk_role}`, "
        f"caption=`{inferred_fonts.caption_cjk_role}`, blockquote=`{inferred_fonts.quote_cjk_role}`\n"
        f"- Header rule geometry ({geom.get('header_rule_votes')}, conf={geom.get('header_rule_confidence')}): "
        f"`{hdr_rule_default}` (odd_align={geom.get('header_odd_align')}, even_align={geom.get('header_even_align')})\n"
        f"- Footer folio: present=`{ftr_present_default}`, odd_align={geom.get('footer_odd_align')}, "
        f"even_align={geom.get('footer_even_align')}, decoration_hint=`{ftr_dec_default}` "
        f"(votes={geom.get('footer_decoration_votes')})\n"
        f"- Body horizontal rules soft hint: observed on {geom.get('body_divider_rule_pages')}/{geom.get('pages_analyzed')} pages "
        "(judge visually whether these belong to example blocks, three-line tables, section dividers, or footnotes)\n\n"
        "Return ONLY ONE strict JSON object with these exact fields:\n"
        "{\n"
        '  "book_genre": "<concise genre>",\n'
        '  "body_indent_em": 2.0,\n'
        '  "body_justify": true,\n'
        '  "body_leading_scale": 1.0,\n'
        '  "paragraph_gap_em": 0.0,\n'
        '  "ineq_style": "slanted|flat",\n'
        '  "figure_caption_font_role": "heading|body|secondary|fangsong",\n'
        '  "figure_caption_bold": false,\n'
        '  "page_geometry": {\n'
        f'    "margin_inner_pt": {default_pg.margin_inner_pt:.1f},\n'
        f'    "margin_outer_pt": {default_pg.margin_outer_pt:.1f},\n'
        f'    "margin_top_pt": {default_pg.margin_top_pt:.1f},\n'
        f'    "margin_bottom_pt": {default_pg.margin_bottom_pt:.1f},\n'
        f'    "header_ascent_pt": {default_pg.header_ascent_pt:.1f},\n'
        f'    "footer_descent_pt": {default_pg.footer_descent_pt:.1f}\n'
        "  },\n"
        '  "header": {"present": true, "has_folio": false, "odd_align": "left|center|right|split", "even_align": "left|center|right|split", "rule_style": "none|full_below|flanking_short|double_below|box_frame", "font_role": "body|heading|secondary|fangsong", "size_pt": 8.0},\n'
        '  "footer": {"present": false, "odd_align": "left|center|right", "even_align": "left|center|right", "decoration": "plain|dots|dashes|brackets", "size_pt": 9.0},\n'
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
        '  "custom_theme_typst": "",\n'
        '  "custom_api_summary": "",\n'
        '  "notes": "<1-2 concise sentences summarizing key cross-page layout patterns>"\n'
        "}\n"
        "RULES:\n"
        "- Keep `body_leading_scale` at `1.0` (exact line pitch is already optically measured).\n"
        "- Keep `page_geometry` close to the measured mirrored margin reference so headers and folios align.\n"
        "- Align `h1`/`h2`/`h3` sizes & alignments with the measured visual heading tiers above.\n"
        "- OPEN THEME EXTENSION: If this book has recurring specialized layouts not fully covered by base macros, "
        "you MAY define clean reusable Typst `#let ...` helpers in `custom_theme_typst` (using only locked vars "
        "`FONT_BODY`, `FONT_HEADING`, `FONT_SECONDARY`, `FONT_FANGSONG`, `BODY_SIZE`, `BODY_LEADING`; NO `#set page`, "
        "`#import`, `#read`, or `image(...)`) and document them in `custom_api_summary`. Otherwise leave both empty `\"\"`."
    )


def build_stage2_compose_prompt(
    *,
    pnum: int,
    is_odd: bool,
    spec_summary: str,
    bold_vec_hint: str,
    period_hint: str,
    hdr_presence_note: str,
    fig_note: str,
    tbl_note: str,
    include_blockquote: bool,
    manifest_txt: str,
    use_mitex: bool = False,
    custom_api_summary: str = "",
) -> str:
    """Concise, zero-overfit prompt for Stage 2 per-page semantic & spatial composition."""
    api_doc = build_theme_api_doc(
        include_blockquote=include_blockquote,
        use_mitex=use_mitex,
        custom_api_summary=custom_api_summary,
    )
    quote_rule = (
        "  - Blockquotes (`[QUOTE-CONT]` / `[QUOTE-NEW-PAR]`): wrap the quoted paragraphs in `#blockquote[...]`, "
        "using `#noindent[...]` on the first paragraph ONLY if tagged `[QUOTE-CONT]`.\n"
        if include_blockquote
        else "  - This page has NO secondary-font blockquote — write all body text as normal paragraphs.\n"
    )
    return (
        f"You are a Book Typesetter reconstructing PDF page {pnum} "
        f"(printed parity: {'ODD' if is_odd else 'EVEN'}) under a locked `book_theme.typ` contract.\n"
        "Base typography (fonts, margins, leading, tracking) is locked by code. Focus on:\n"
        "1. Open-World Layout & Semantic Fidelity: match the scan's actual visual structure faithfully using the "
        "book theme macros (`#h1`–`#h3`, `#theorem-box`, `#theorem-inline`, `#example-block`, `#lead`, `#quote-box`, "
        "`#callout-box`, `#table-block`, `#exercise-block`, `#qed`, `#fn`, `#uwave`) AND orthogonal layout primitives "
        "(`#leader-row` for dotted/aligned rows such as TOCs, `#hanging` for hanging-indent lists such as references, "
        "`#eq-tag` for same-line right-aligned equation numbers, `#two-col`/`#multi-col`/`grid` for multi-column rows).\n"
        f"{quote_rule}"
        "2. Paragraph Structure & Alignment (follow measured manifest tags on body prose; untagged lines are wrapped continuations):\n"
        "  - `[PAR-INDENT-2em]`: normal plain paragraph (blank-line separated, NO `#noindent`).\n"
        "  - `[PAR-FLUSH-0em]`: wrap the continuous paragraph (including post-equation continuations) in ONE `#noindent[...]`.\n"
        "  - `[CENTER]` / `[RIGHT]`: pass `align: center` on centered headings, or use `#center-line[...]` / `#right-line[...]`.\n"
        "  - `[LAYOUT:...]` / `[SCRIPT:...]`: deterministic visual-layout & pixel font-class hints (TOC, Reference, FormulaNumber, Title, Caption, SourceNote, Footnote, Aside, bold leads/definitions vs secondary quotes).\n"
        "  - `LOCAL ONNX DISPLAY FORMULA REFERENCE` (when present): high-accuracy LaTeX drafts — verify against the scan, "
        + (
            "embed verbatim via `#mitex(`...`)` (or `#eq-tag(tag: [...])[#mitex(`...`)]` when numbered), and preserve exact `\\\\` line breaks.\n"
            if use_mitex
            else "translate into Typst `$ ... $`, and preserve exact multi-line `\\\\` breaks shown in the scan.\n"
        )
        + "3. Exact Spatial Topology: place every prebuilt vector figure with its exact manifest `width: <bw>pt` "
        "using `#side-figure`, `#figure-row`, or `#block-figure`; embed prebuilt `#table-block` snippets verbatim "
        "(do NOT duplicate any caption/note already inside a prebuilt `#table-block`).\n"
        "4. Content & Math Fidelity: transcribe 100% of text, formulas, wavy underlines (`#uwave[...]`), bold lead-ins/definitions, "
        "subscripts, matrices, footnotes, and exact folio digits (preserving leading zeros); correct OCR typos visible on the scan; "
        "omit decorative header stamps/logos.\n\n"
        f"{spec_summary}\n"
        f"{bold_vec_hint}\n{period_hint}\n{hdr_presence_note}{fig_note}{tbl_note}\n"
        f"{api_doc}\n\n"
        f"{manifest_txt}\n\n"
        "Return ONLY the clean Typst page body inside a ```typst ... ``` block."
    )


def build_stage3a_global_calibration_prompt(spec_json: str) -> str:
    """Prompt for Stage 3A cross-page global theme calibration."""
    return (
        "You are performing a BOOK-WIDE GLOBAL STYLE CALIBRATION across multiple rendered pages of the same book.\n"
        "Each panel shows LEFT = Original Scan, RIGHT = Current Render.\n"
        "Ignore single-page content typos. Report ONLY systematic book-wide layout mismatches across pages:\n"
        "1. Running header or footer alignment on odd vs even pages, or rule style.\n"
        "2. Systematic vertical tightness/looseness (`body_leading_scale` in `[0.92, 1.06]`) or page margin balance.\n"
        "3. Book-wide heading/theorem/exercise alignment & indentation and example horizontal rules.\n\n"
        f"Current `BookHierarchySpec`:\n```json\n{spec_json}\n```\n\n"
        "Return ONLY a JSON object with keys to update (or `{}` if book-wide styling already matches cleanly). "
        "Allowed top-level keys: `body_leading_scale`, `page_geometry`, `header`, `footer`, `example_block`, "
        "`h1`, `h2`, `h3`, `theorem_inline`, `exercise_block`."
    )


def build_stage3b_relational_qa_prompt(
    *,
    rnd: int,
    pnum: int,
    hard_issues: list[str],
    cur_body: str,
    include_blockquote: bool,
    use_mitex: bool = False,
    custom_api_summary: str = "",
) -> str:
    """Balanced, zero-overfit prompt for Stage 3B per-page side-by-side visual QA."""
    api_doc = build_theme_api_doc(
        include_blockquote=include_blockquote,
        use_mitex=use_mitex,
        custom_api_summary=custom_api_summary,
    )
    mech_block = (
        "MANDATORY MECHANICAL FIXES:\n" + "\n".join(f"  - {x}" for x in hard_issues) + "\n\n"
        if hard_issues
        else "Mechanical checks: 0 overflow, 0 missing figures/tables, high recall. Check visual/semantic parity only.\n\n"
    )
    bq_check = (
        "Verify secondary-font blockquotes use `#blockquote[...]` (with `#noindent` on page-top continuations only), "
        "while normal prose stays outside `#blockquote`."
        if include_blockquote
        else "Ensure NO normal body prose is wrapped in `#blockquote` / `#indent-quote`."
    )
    return (
        f"RELATIONAL & SPATIAL VISUAL QA — Round {rnd} for PDF page {pnum}.\n"
        "Inspect the side-by-side image: LEFT = Original Scan, RIGHT = Current Render.\n"
        "Check these 4 balanced visual criteria (do NOT micro-hack vertical spacing):\n"
        "1. ALIGNMENT & INDENTATION (BOTH DIRECTIONS): Check centered vs left vs 2em-indented headings, "
        "flush-left continuations (`#noindent`), AND normal 2em-indented paragraphs (remove any stray `#noindent` "
        "on paragraphs that start indented 2em on the scan!).\n"
        "2. FIGURE SIZE & SPATIAL TOPOLOGY: Compare every figure's size and side-by-side / row / wrap placement "
        "against LEFT; pass exact physical `width: <bw>pt` from the manifest.\n"
        f"3. HIERARCHY & FONT DISCIPLINE: {bq_check} Verify theorems, bold lead-ins, wavy underlines, exercises, "
        "and clean running headers (no decorative stamp garbles).\n"
        "4. CONTENT & MATH ACCURACY: Fix any dropped text, OCR typo, missing equation, broken subscript/matrix, "
        "or unescaped math expression.\n\n"
        f"{mech_block}"
        f"Current Constrained Typst Body:\n```typst\n{cur_body}\n```\n\n"
        f"{api_doc}\n\n"
        "First write 2-4 concise bullet lines listing exact defects found (or `NO DEFECTS` if already clean), "
        "then output the complete improved Typst body inside a ```typst ... ``` block (if `NO DEFECTS`, stop after `NO DEFECTS`)."
    )


def build_table_extract_prompt(
    *,
    hint_block: str,
    cv_n_cols: int | None,
    cv_style: str | None,
) -> str:
    """Zero-overfit prompt for Stage 1.5 300-DPI complex table extraction."""
    return (
        "You are a Precision Table Structure Extractor reading a high-resolution crop of ONE single table from a scanned book.\n"
        f"{hint_block}"
        "Extract EVERY header row, EVERY data row, EVERY column, EVERY merged cell (`colspan`, `rowspan`), and EVERY number.\n\n"
        "RULES:\n"
        "1. Follow the red numbered column ruler `1, 2, ..., N` along the top edge and account for every leaf column.\n"
        "2. For every row (including multi-level merged headers), ensure "
        "`sum(colspan in row) + (active rowspans from earlier rows) == n_cols`. "
        "Header rowspans must never spill into the first data row.\n"
        "3. When a narrow column header stacks CJK characters vertically top-to-bottom, transcribe it top-to-bottom "
        "as a normal string and set `\"vertical\": true`.\n"
        "4. Preserve exact numbers, decimals, `%`, blank cells (`\"\"`), inline math wrapped in `$...$` (LaTeX), "
        "and summary/total rows strictly aligned under columns `1..N`.\n"
        "5. COMPACT JSON FORMAT (critical for large tables): for ordinary unmerged centered non-bold horizontal cells, "
        "emit a plain JSON string `\"1441\"` instead of an object; use an object `{\"text\":..., \"colspan\":..., \"rowspan\":..., \"vertical\":..., \"align\":\"l|c|r\"}` ONLY when a cell has merging, vertical text, left/right align, or bold.\n"
        "6. Set `\"caption\"` ONLY for an actual table title/continuation label (NEVER a preceding body prose sentence ending in `:`/`：`). "
        "Set `\"caption_align\": \"left\"` if the caption sits flush-left above col 1, else `\"center\"`. "
        "Leave `\"note\"` as `\"\"` unless a complete short source note sits cleanly inside this crop.\n"
        "7. Classify outer borders (`full_grid`, `open_sides`, `booktabs`) and `body_h_rules`.\n\n"
        "Return ONLY ONE strict JSON object:\n"
        "{\n"
        '  "caption": "<Table Caption or empty>",\n'
        '  "caption_align": "center",\n'
        '  "note": "",\n'
        f'  "n_cols": {cv_n_cols or 6},\n'
        '  "n_header_rows": 1,\n'
        f'  "table_style": "{cv_style or "full_grid"}",\n'
        '  "body_h_rules": true,\n'
        '  "col_weights": [1.0, ...],\n'
        '  "rows": [\n'
        '    [{"text": "Group", "colspan": 2}, "Val1", "Val2"]\n'
        "  ]\n"
        "}\n"
        "Return ONLY valid JSON."
    )


def build_table_repair_prompt(
    *,
    errs: list[str],
    target_cols: int,
    prev_json: str,
) -> str:
    """Zero-overfit repair prompt when 2D table grid validation fails."""
    return (
        "Your extracted table JSON failed deterministic 2D grid & physical gridline verification.\n"
        "Exact mismatches:\n"
        + "\n".join(f"  - {e}" for e in errs[:14])
        + "\n\nRe-inspect the cropped table using the red column ruler `1..N` (top) and row ruler `R1..M` (left).\n"
        f"Fix `n_cols`, `n_header_rows`, `colspan`, `rowspan`, and every row so ALL {target_cols} columns and every data row align.\n"
        f"Previous JSON:\n```json\n{prev_json}\n```\n\n"
        "Return ONLY the corrected complete JSON object."
    )
