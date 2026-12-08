"""Immutable Book Design System (`BookDesignSystem`) & Named `StyleToken` Binding.

Eliminates per-block style drift by making illegal typographic states unrepresentable:
every text element on every page MUST bind to a discrete, book-global `StyleToken`
(e.g. `body`, `theorem`, `kaiti_analysis`, `kaiti_quote`, `exercise`, `table_note`, `footnote`)
locked once per book via S2/S3/S4 metrology + a single MLLM Design Director review.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..tex.mllm_composer import call_mllm_vision, vlm_is_configured
from ..typst_engine.ir import RichBookIR, RichFrame, RichPageIR, TypefaceClass

_RE_SECTION_HEADING = re.compile(
    r"^(?:第[一二三四五六七八九十百零\d]+[章节篇部]|习题\s*[\dA-Za-z\.·\-—]+|总习题[一二三四五六七八九十\d]*|[一二三四五六七八九十]+、)"
)
_RE_THEOREM_TITLE = re.compile(r"^\d+\.\d+\s+(?:定义|定理|引理|推论|命题|性质|[\u4e00-\u9fffA-Za-z\\$])")
_RE_TABLE_CAPTION = re.compile(r"^(?:续?\s*表\s*[\d\-—]+|续表)")
_RE_TABLE_NOTE = re.compile(r"^(?:注明|资料来源|注\s*[:：]|说明\s*[:：])")
_RE_FIG_CAPTION = re.compile(r"^图\s*[\d\-—]+")
_RE_EXERCISE_ITEM = re.compile(r"^(?:\*?\d{1,2}\s*[\.．]|[\(（]\d{1,2}[\)）])")
_RE_THEOREM_LEAD = re.compile(
    r"^(?:定理|引理|推论|定义|性质|法则|准则|[\u4e00-\u9fff]{1,6}(?:定理|法则|公式|引理))\b"
)


class StyleToken(BaseModel):
    """One immutable, book-global named typographic style."""

    name: str
    font_class: TypefaceClass = "songti"
    size_pt: float = 10.5
    leading_pt: float = 15.0
    first_line_indent_em: float = 0.0
    left_indent_em: float = 0.0
    align: Literal["left", "center", "right", "justify"] = "justify"
    tracking_em: float = 0.0
    description: str = ""


class BookDesignSystem(BaseModel):
    """Book-wide discrete publisher stylesheet shared across every page."""

    book_domain: Literal["stem_math", "humanities", "general"] = "general"
    folio_template: str = "{n}"
    folio_align: Literal["outer_mirror", "center"] = "outer_mirror"
    math_inline_normalize: bool = False
    leadin_bold_enabled: bool = False
    kaiti_analysis_enabled: bool = False
    table_note_font_class: TypefaceClass = "kaiti"
    section_heading_font_class: TypefaceClass = "heiti"
    section_heading_align: Literal["left", "center"] = "center"
    tokens: dict[str, StyleToken] = Field(default_factory=dict)
    source: Literal["metrology_only", "mllm_director"] = "metrology_only"

    def summary_for_prompt(self) -> str:
        lines = [
            (
                f"book_domain={self.book_domain}, folio={self.folio_template!r} ({self.folio_align}), "
                f"table_note_font={self.table_note_font_class}, heading_font={self.section_heading_font_class}"
            )
        ]
        for name, tok in self.tokens.items():
            lines.append(
                f"  - {name}: font={tok.font_class}, size={tok.size_pt}pt, leading={tok.leading_pt}pt, "
                f"indent={tok.first_line_indent_em}em, left_indent={tok.left_indent_em}em, align={tok.align}"
                + (f" ({tok.description})" if tok.description else "")
            )
        return "\n".join(lines)


def _quantize_half_pt(val: float, lo: float = 7.0, hi: float = 18.0) -> float:
    return round(float(np.clip(round(val * 2.0) / 2.0, lo, hi)), 2)


def _build_contact_sheet(scan_grays: dict[int, np.ndarray], max_pages: int = 4) -> np.ndarray | None:
    """Build a crisp 2x2 (or 1xN) contact sheet of diverse sample pages for the Design Director."""
    if not scan_grays:
        return None
    pnums = sorted(scan_grays.keys())
    if len(pnums) <= max_pages:
        picks = pnums
    else:
        idxs = np.linspace(0, len(pnums) - 1, max_pages, dtype=int)
        picks = [pnums[i] for i in idxs]

    tiles: list[np.ndarray] = []
    target_h = 720
    for pn in picks:
        g = scan_grays[pn]
        h, w = g.shape[:2]
        tw = max(120, round(w * target_h / max(h, 1)))
        rs = cv2.resize(g, (tw, target_h), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(rs, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(bgr, (0, 0), (140, 26), (245, 245, 245), -1)
        cv2.putText(bgr, f"PDF p.{pn}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 180), 2, cv2.LINE_AA)
        tiles.append(bgr)

    # Normalize widths so hstack/vstack is exact
    max_w = max(t.shape[1] for t in tiles)
    padded = []
    for t in tiles:
        if t.shape[1] < max_w:
            pad = np.full((target_h, max_w - t.shape[1], 3), 255, dtype=np.uint8)
            t = np.hstack([t, pad])
        padded.append(t)

    if len(padded) <= 2:
        return np.hstack(padded)
    while len(padded) < 4:
        padded.append(np.full((target_h, max_w, 3), 255, dtype=np.uint8))
    sep_v = np.full((target_h, 8, 3), 210, dtype=np.uint8)
    row1 = np.hstack([padded[0], sep_v, padded[1]])
    row2 = np.hstack([padded[2], sep_v, padded[3]])
    sep_h = np.full((8, row1.shape[1], 3), 210, dtype=np.uint8)
    return np.vstack([row1, sep_h, row2])


def _crop_role_swatches(
    book_ir: RichBookIR,
    scan_grays: dict[int, np.ndarray],
) -> list[np.ndarray]:
    """Extract crisp 300-DPI zoom crops of representative role specimens (table note, heading, analysis) for the Design Director."""
    swatches: list[np.ndarray] = []
    want = {
        "table_note": lambda f: f.kind == "prose" and bool(_RE_TABLE_NOTE.match(f.text.strip())),
        "heading": lambda f: f.kind == "prose" and (f.style_id == "heading" or bool(_RE_SECTION_HEADING.match(f.text.strip()))),
    }
    found: set[str] = set()
    for pg in book_ir.pages:
        g = scan_grays.get(pg.page_number)
        if g is None:
            continue
        sh, sw = g.shape[:2]
        for fr in pg.frames:
            for role_name, pred in want.items():
                if role_name in found or not pred(fr):
                    continue
                y0 = max(0, int((fr.y_bp - 4.0) / max(pg.height_bp, 1.0) * sh))
                y1 = min(sh, int((fr.y_bp + min(fr.height_bp, 42.0) + 6.0) / max(pg.height_bp, 1.0) * sh))
                x0 = max(0, int((fr.x_bp - 6.0) / max(pg.width_bp, 1.0) * sw))
                x1 = min(sw, int((fr.x_bp + min(fr.width_bp, 280.0) + 6.0) / max(pg.width_bp, 1.0) * sw))
                crop = g[y0:y1, x0:x1]
                if crop.size >= 256:
                    tw = int(np.clip(crop.shape[1], 520, 960))
                    th = max(48, round(crop.shape[0] * tw / max(crop.shape[1], 1)))
                    bgr = cv2.cvtColor(cv2.resize(crop, (tw, th), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
                    bar = np.full((20, tw, 3), 235, dtype=np.uint8)
                    cv2.putText(bar, f"300DPI SPECIMEN: {role_name} (PDF p.{pg.page_number})", (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (20, 20, 170), 1, cv2.LINE_AA)
                    swatches.append(np.vstack([bar, bgr]))
                    found.add(role_name)
    return swatches


def _query_mllm_design_director(
    contact_sheet: np.ndarray,
    swatches: list[np.ndarray],
    ds: BookDesignSystem,
    vlm_config: VLMConfig,
) -> dict[str, Any] | None:
    if not vlm_is_configured(vlm_config):
        return None
    prompt = (
        "You are a Master Book Typography Director establishing the GLOBAL Design System for ONE scanned Chinese book.\n"
        "Look at the sample pages AND any attached 300-DPI role specimens (`table_note`, `heading`) to lock the book-wide style rules:\n"
        f"Current metrology estimates: domain={ds.book_domain}, body={ds.tokens['body'].size_pt}pt, "
        f"folio={ds.folio_template!r} ({ds.folio_align}).\n\n"
        "Inspect the brushstrokes carefully (Songti has thin horizontal + thick vertical + triangular serifs; "
        "Heiti has uniform thick sans-serif strokes; Kaiti has cursive calligraphic tilted strokes) and determine:\n"
        "1. `book_domain`: \"stem_math\" | \"humanities\" | \"general\"\n"
        "2. `section_heading_font_class`: \"heiti\" or \"songti\" (font used for section/exercise headings like `习题 1-2`, `三、导数的几何意义`)\n"
        "3. `section_heading_align`: \"center\" or \"left\"\n"
        "4. `table_note_font_class`: \"kaiti\" or \"songti\" (inspect the 300-DPI `table_note` specimen if attached!)\n"
        "5. `kaiti_analysis_enabled`: true if the book uses calligraphic Kaiti paragraphs for analysis/remarks or historical block quotes\n"
        "6. `leadin_bold_enabled`: true if examples/solutions use bold Heiti lead-ins like `例1`, `解`, `证`, `柯西中值定理`\n"
        "7. `folio_template`: exact symmetric folio format: \"{n}\" | \"· {n} ·\" | \"— {n} —\" | \"- {n} -\"\n"
        "8. `folio_align`: \"outer_mirror\" | \"center\"\n"
        "Return ONLY valid JSON with those exact 8 keys."
    )
    raw = call_mllm_vision(prompt, [contact_sheet, *swatches], vlm_config, max_tokens=512, temperature=0.0)
    if not raw:
        return None
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def build_book_design_system(
    book_ir: RichBookIR,
    scan_grays: dict[int, np.ndarray] | None = None,
    *,
    vlm_config: VLMConfig | None = None,
) -> BookDesignSystem:
    """Build the immutable book-global `BookDesignSystem` from metrology + optional 1-shot MLLM Director."""
    body_sizes: list[float] = []
    body_leadings: list[float] = []
    small_sizes: list[float] = []
    fn_sizes: list[float] = []
    fn_leadings: list[float] = []
    hdr_sizes: list[float] = []
    hdr_fonts: list[TypefaceClass] = []
    folio_sizes: list[float] = []
    head_sizes: list[float] = []
    tbl_note_sizes: list[float] = []

    for pg in book_ir.pages:
        for fr in pg.frames:
            if fr.kind == "prose":
                if _RE_TABLE_NOTE.match(fr.text.strip()):
                    tbl_note_sizes.append(fr.size_pt)
                elif fr.style_id == "heading" or _RE_SECTION_HEADING.match(fr.text.strip()):
                    head_sizes.append(fr.size_pt)
                elif fr.style_id == "small_body":
                    small_sizes.append(fr.size_pt)
                else:
                    body_sizes.append(fr.size_pt)
                    body_leadings.append(fr.leading_pt)
            elif fr.kind == "footnote":
                fn_sizes.append(fr.size_pt)
                fn_leadings.append(fr.leading_pt)
            elif fr.kind == "header":
                hdr_sizes.append(fr.size_pt)
                hdr_fonts.append(fr.font_class)
            elif fr.kind == "folio":
                folio_sizes.append(fr.size_pt)

    body_pt = _quantize_half_pt(float(np.median(body_sizes)), 9.5, 13.0) if body_sizes else 10.5
    body_ld = (
        _quantize_half_pt(float(np.median(body_leadings)), body_pt * 1.25, body_pt * 1.85)
        if body_leadings
        else round(body_pt * 1.45, 2)
    )
    # Discrete exercise/small_body size: typically ~1.0-1.5pt smaller than body (e.g. 9.0pt vs 10.5pt)
    if small_sizes:
        raw_ex = float(np.median(small_sizes))
        ex_pt = _quantize_half_pt(max(raw_ex, body_pt - 1.5), 8.5, body_pt - 0.5)
    else:
        ex_pt = _quantize_half_pt(body_pt - 1.5, 8.5, body_pt - 0.5)
    ex_ld = _quantize_half_pt(ex_pt * 1.48, ex_pt * 1.25, ex_pt * 1.70)

    fn_pt = _quantize_half_pt(float(np.median(fn_sizes)), 7.5, 9.5) if fn_sizes else _quantize_half_pt(body_pt - 2.5, 7.5, 9.0)
    fn_ld = _quantize_half_pt(float(np.median(fn_leadings)), fn_pt * 1.25, fn_pt * 1.60) if fn_leadings else _quantize_half_pt(fn_pt * 1.38, 10.0, 13.5)

    hdr_pt = _quantize_half_pt(float(np.median(hdr_sizes)), 7.5, 10.0) if hdr_sizes else 8.5
    hdr_fc: TypefaceClass = max(set(hdr_fonts), key=hdr_fonts.count) if hdr_fonts else "songti"
    folio_pt = _quantize_half_pt(float(np.median(folio_sizes)), 8.0, 10.5) if folio_sizes else 9.5
    head_pt = _quantize_half_pt(max(body_pt + 1.5, float(np.median(head_sizes)) if head_sizes else body_pt + 1.5), body_pt + 1.0, 16.0)
    tbl_cap_pt = _quantize_half_pt(max(9.0, body_pt - 1.0), 8.5, 11.5)
    # Measure table_note size from actual table_note frames (cap at fn_pt + 0.5 so dense notes never overflow!)
    if tbl_note_sizes:
        tbl_note_pt = _quantize_half_pt(min(float(np.median(tbl_note_sizes)), fn_pt + 0.5), 7.5, 9.0)
    else:
        tbl_note_pt = _quantize_half_pt(min(fn_pt + 0.5, body_pt - 3.0), 7.5, 9.0)
    fig_cap_pt = _quantize_half_pt(max(8.5, body_pt - 1.5), 8.5, 10.0)

    rules = book_ir.rules
    domain: Literal["stem_math", "humanities", "general"] = rules.book_domain if rules else "general"
    folio_tmpl = rules.folio.template if rules else "{n}"
    folio_align: Literal["outer_mirror", "center"] = rules.folio.align_mode if rules else "outer_mirror"
    math_norm = rules.math_inline_normalize if rules else (domain == "stem_math")
    leadin_bold = (rules.theorem_heiti_enabled if rules else False) or (domain == "stem_math")

    table_note_fc: TypefaceClass = "kaiti"
    heading_fc: TypefaceClass = "heiti"
    heading_align: Literal["left", "center"] = "center"
    kaiti_analysis = True

    def _build_tokens(
        t_note_fc: TypefaceClass,
        h_fc: TypefaceClass,
        h_align: Literal["left", "center"],
    ) -> dict[str, StyleToken]:
        return {
            "body": StyleToken(
                name="body",
                font_class="songti",
                size_pt=body_pt,
                leading_pt=body_ld,
                first_line_indent_em=2.0,
                align="justify",
                description="Standard indented body paragraph",
            ),
            "body_flush": StyleToken(
                name="body_flush",
                font_class="songti",
                size_pt=body_pt,
                leading_pt=body_ld,
                first_line_indent_em=0.0,
                align="justify",
                description="Flush-left continuation body line (after display math/page break)",
            ),
            "theorem": StyleToken(
                name="theorem",
                font_class="heiti",
                size_pt=body_pt,
                leading_pt=body_ld,
                first_line_indent_em=2.0,
                align="justify",
                description="Bold Heiti theorem statement / indented clause",
            ),
            "theorem_flush": StyleToken(
                name="theorem_flush",
                font_class="heiti",
                size_pt=body_pt,
                leading_pt=body_ld,
                first_line_indent_em=0.0,
                align="justify",
                description="Flush-left bold Heiti theorem continuation line",
            ),
            "theorem_title": StyleToken(
                name="theorem_title",
                font_class="heiti",
                size_pt=body_pt,
                leading_pt=body_ld,
                first_line_indent_em=0.0,
                align="left",
                description="Numbered theorem/definition box title (e.g. 1.39 ..., 3.78 ..., 9.16 ...) at body size",
            ),
            "kaiti_analysis": StyleToken(
                name="kaiti_analysis",
                font_class="kaiti",
                size_pt=body_pt,
                leading_pt=body_ld,
                first_line_indent_em=2.0,
                align="justify",
                description="Calligraphic Kaiti analysis/remark paragraph (full body size)",
            ),
            "kaiti_analysis_flush": StyleToken(
                name="kaiti_analysis_flush",
                font_class="kaiti",
                size_pt=body_pt,
                leading_pt=body_ld,
                first_line_indent_em=0.0,
                align="justify",
                description="Flush-left Kaiti analysis continuation line",
            ),
            "kaiti_quote": StyleToken(
                name="kaiti_quote",
                font_class="kaiti",
                size_pt=body_pt,
                leading_pt=body_ld,
                first_line_indent_em=2.0,
                left_indent_em=2.0,
                align="justify",
                description="Indented Kaiti historical block quote (left_indent=2em + first_line=2em)",
            ),
            "kaiti_quote_flush": StyleToken(
                name="kaiti_quote_flush",
                font_class="kaiti",
                size_pt=body_pt,
                leading_pt=body_ld,
                first_line_indent_em=0.0,
                left_indent_em=2.0,
                align="justify",
                description="Continuation of indented Kaiti historical block quote (left_indent=2em)",
            ),
            "exercise": StyleToken(
                name="exercise",
                font_class="songti",
                size_pt=ex_pt,
                leading_pt=ex_ld,
                first_line_indent_em=2.0,
                align="justify",
                description="Textbook exercise item (indented 2em, uniform smaller size)",
            ),
            "exercise_flush": StyleToken(
                name="exercise_flush",
                font_class="songti",
                size_pt=ex_pt,
                leading_pt=ex_ld,
                first_line_indent_em=0.0,
                align="justify",
                description="Flush-left continuation line inside an exercise item",
            ),
            "section_heading": StyleToken(
                name="section_heading",
                font_class=h_fc,
                size_pt=head_pt,
                leading_pt=_quantize_half_pt(head_pt * 1.25, head_pt * 1.1, head_pt * 1.5),
                first_line_indent_em=0.0,
                align=h_align,
                description="Section or exercise group heading (e.g. 习题 1-2, 三、导数的几何意义)",
            ),
            "table_caption": StyleToken(
                name="table_caption",
                font_class="heiti",
                size_pt=tbl_cap_pt,
                leading_pt=_quantize_half_pt(tbl_cap_pt * 1.30, 11.0, 16.0),
                first_line_indent_em=0.0,
                align="center",
                description="Centered bold table title (e.g. 表3-12 ...)",
            ),
            "table_note": StyleToken(
                name="table_note",
                font_class=t_note_fc,
                size_pt=tbl_note_pt,
                leading_pt=_quantize_half_pt(tbl_note_pt * 1.38, 10.5, 14.0),
                first_line_indent_em=2.0,
                align="justify",
                description="Table note or archival source line (注明： / 资料来源：)",
            ),
            "figure_caption": StyleToken(
                name="figure_caption",
                font_class="songti",
                size_pt=fig_cap_pt,
                leading_pt=_quantize_half_pt(fig_cap_pt * 1.30, 10.5, 14.0),
                first_line_indent_em=0.0,
                align="center",
                description="Centered figure caption (e.g. 图 3-14)",
            ),
            "sidebar_box": StyleToken(
                name="sidebar_box",
                font_class="kaiti",
                size_pt=_quantize_half_pt(max(8.5, body_pt - 1.5), 8.0, 9.5),
                leading_pt=_quantize_half_pt(max(8.5, body_pt - 1.5) * 1.38, 11.0, 14.0),
                first_line_indent_em=0.0,
                align="justify",
                description="Narrow bordered margin/sidebar callout note (Kaiti, preserves box width)",
            ),
            "footnote": StyleToken(
                name="footnote",
                font_class="songti",
                size_pt=fn_pt,
                leading_pt=fn_ld,
                first_line_indent_em=2.0,
                align="justify",
                description="Bottom-of-page footnote block (uniform 2em indent per item)",
            ),
            "header": StyleToken(
                name="header",
                font_class=hdr_fc,
                size_pt=hdr_pt,
                leading_pt=_quantize_half_pt(hdr_pt * 1.25, 9.5, 13.0),
                first_line_indent_em=0.0,
                align="left",
                description="Running page header",
            ),
            "folio": StyleToken(
                name="folio",
                font_class="songti",
                size_pt=folio_pt,
                leading_pt=_quantize_half_pt(folio_pt * 1.25, 10.5, 13.5),
                first_line_indent_em=0.0,
                align="left",
                description="Page number folio",
            ),
        }

    ds = BookDesignSystem(
        book_domain=domain,
        folio_template=folio_tmpl,
        folio_align=folio_align,
        math_inline_normalize=math_norm,
        leadin_bold_enabled=leadin_bold,
        kaiti_analysis_enabled=kaiti_analysis,
        table_note_font_class=table_note_fc,
        section_heading_font_class=heading_fc,
        section_heading_align=heading_align,
        tokens=_build_tokens(table_note_fc, heading_fc, heading_align),
        source="metrology_only",
    )

    if vlm_config is not None and scan_grays:
        sheet = _build_contact_sheet(scan_grays, max_pages=4)
        if sheet is not None:
            swatches = _crop_role_swatches(book_ir, scan_grays)
            arb = _query_mllm_design_director(sheet, swatches, ds, vlm_config)
            if arb:
                if arb.get("book_domain") in {"stem_math", "humanities", "general"}:
                    ds.book_domain = arb["book_domain"]
                    ds.math_inline_normalize = ds.book_domain == "stem_math"
                if arb.get("section_heading_font_class") in {"heiti", "songti"}:
                    ds.section_heading_font_class = arb["section_heading_font_class"]
                if arb.get("section_heading_align") in {"left", "center"}:
                    ds.section_heading_align = arb["section_heading_align"]
                if arb.get("table_note_font_class") in {"kaiti", "songti"}:
                    ds.table_note_font_class = arb["table_note_font_class"]
                if isinstance(arb.get("kaiti_analysis_enabled"), bool):
                    ds.kaiti_analysis_enabled = arb["kaiti_analysis_enabled"]
                if isinstance(arb.get("leadin_bold_enabled"), bool):
                    ds.leadin_bold_enabled = arb["leadin_bold_enabled"]
                ft = str(arb.get("folio_template", "")).strip()
                if "{n}" in ft and len(ft) <= 10:
                    ds.folio_template = ft
                if arb.get("folio_align") in {"outer_mirror", "center"}:
                    ds.folio_align = arb["folio_align"]
                ds.tokens = _build_tokens(
                    ds.table_note_font_class,
                    ds.section_heading_font_class,
                    ds.section_heading_align,
                )
                ds.source = "mllm_director"
    return ds


def infer_frame_token(frame: RichFrame, page: RichPageIR, ds: BookDesignSystem) -> str:
    """Map an existing `RichFrame` to its canonical `BookDesignSystem` token name."""
    if frame.kind == "header":
        return "header"
    if frame.kind == "folio":
        return "folio"
    if frame.kind == "footnote":
        return "footnote"
    if frame.kind != "prose":
        return ""

    txt = frame.text.strip()
    indented = frame.first_line_indent_bp >= 0.65 * frame.size_pt
    left_shifted = (frame.x_bp - page.margin_left_bp) >= 1.35 * ds.tokens["body"].size_pt

    if frame.style_id == "sidebar_box":
        return "sidebar_box"
    if _RE_TABLE_NOTE.match(txt):
        return "table_note"
    if _RE_TABLE_CAPTION.match(txt) and len(txt) <= 65:
        return "table_caption"
    if _RE_FIG_CAPTION.match(txt) and len(txt) <= 24:
        return "figure_caption"
    if _RE_THEOREM_TITLE.match(txt) and len(txt) <= 44 and frame.line_count <= 2 and not txt.startswith(("例",)) and " 例" not in txt[:8]:
        return "theorem_title"
    if (
        frame.style_id == "heading"
        or (_RE_SECTION_HEADING.match(txt) and len(txt) <= 32 and frame.line_count <= 2)
    ):
        return "section_heading"

    if frame.style_id == "quote" or (frame.font_class == "kaiti" and left_shifted):
        return "kaiti_quote" if indented else "kaiti_quote_flush"

    if frame.font_class == "kaiti":
        return "kaiti_analysis" if indented else "kaiti_analysis_flush"

    if frame.font_class == "heiti":
        return "theorem" if indented else "theorem_flush"

    if frame.style_id == "small_body":
        return "exercise" if indented else "exercise_flush"

    return "body" if indented else "body_flush"


def bind_frame_to_token(
    frame: RichFrame,
    token_name: str,
    page: RichPageIR,
    ds: BookDesignSystem,
    *,
    preserve_wrap_width: bool = True,
) -> None:
    """Enforce `BookDesignSystem` invariants on `frame` — making per-block style drift impossible!"""
    tok = ds.tokens.get(token_name)
    if tok is None:
        return
    frame.style_token = token_name

    # Header and folio keep their measured horizontal position/align; lock font & size!
    if token_name in {"header", "folio"}:
        frame.font_class = tok.font_class
        frame.size_pt = tok.size_pt
        frame.leading_pt = tok.leading_pt
        frame.first_line_indent_bp = 0.0
        return

    frame.font_class = tok.font_class
    frame.size_pt = tok.size_pt
    frame.leading_pt = tok.leading_pt
    frame.first_line_indent_bp = round(tok.first_line_indent_em * tok.size_pt, 2)

    if token_name in {"section_heading", "table_caption", "figure_caption"}:
        if token_name != "figure_caption":
            frame.align = tok.align
        # Keep caption width if figure_caption is centered under a narrow wrap figure
        if token_name == "section_heading" and tok.align == "center":
            frame.x_bp = round(page.margin_left_bp, 2)
            frame.width_bp = round(max(120.0, page.margin_right_bp - page.margin_left_bp), 2)
        return

    if token_name == "footnote":
        frame.align = "justify"
        frame.x_bp = round(page.margin_left_bp, 2)
        frame.width_bp = round(max(120.0, page.margin_right_bp - page.margin_left_bp), 2)
        return

    # Quote left-indent invariant (2em block indent from left margin)
    full_w = max(120.0, page.margin_right_bp - page.margin_left_bp)
    if tok.left_indent_em > 0.0:
        shift = round(tok.left_indent_em * tok.size_pt, 2)
        frame.x_bp = round(page.margin_left_bp + shift, 2)
        frame.width_bp = round(max(80.0, page.margin_right_bp - frame.x_bp), 2)
    elif not preserve_wrap_width or frame.width_bp >= 0.85 * full_w:
        frame.x_bp = round(page.margin_left_bp, 2)
        frame.width_bp = round(full_w, 2)

    # Single short lines don't over-stretch justify; multi-line paragraphs justify cleanly
    if frame.line_count >= 2 or len(frame.text.strip()) >= 28 or tok.align in {"center", "right"}:
        frame.align = tok.align
    else:
        frame.align = "left"


def apply_design_system_to_book(book_ir: RichBookIR, ds: BookDesignSystem) -> None:
    """Bind EVERY text frame across EVERY page of `book_ir` to `ds` + fix obvious structural token breaks."""
    for pg in book_ir.pages:
        # 1. Detect if the page contains an exercise section (`习题` / `总习题` header or dominant exercise items)
        ex_header_y: float | None = None
        is_exercise_page = False
        for fr in pg.frames:
            if fr.kind == "header" and ("习题" in fr.text):
                is_exercise_page = True
            if fr.kind == "prose" and re.match(r"^(?:总?习题)\s*[\d一二三四五六七八九十\-—]*$", fr.text.strip()):
                ex_header_y = fr.y_bp

        # 2. First-pass token assignment
        for fr in pg.frames:
            if fr.kind not in {"header", "folio", "prose", "footnote"}:
                continue
            tok = fr.style_token if (fr.style_token and fr.style_token in ds.tokens) else infer_frame_token(fr, pg, ds)
            # Uniform exercise zone rule: below `习题 X-Y` (or on `总习题` pages), all exercise items use `exercise`!
            if fr.kind == "prose" and tok in {"body", "body_flush"}:
                in_ex_zone = is_exercise_page or (ex_header_y is not None and fr.y_bp > ex_header_y + 6.0)
                if in_ex_zone and (
                    _RE_EXERCISE_ITEM.match(fr.text.strip())
                    or fr.style_id == "small_body"
                    or (ex_header_y is not None and fr.y_bp > ex_header_y + 10.0)
                ):
                    tok = "exercise" if fr.first_line_indent_bp >= 0.65 * fr.size_pt else "exercise_flush"
            # Guard: isolated 1-2 line prose NOT inside an exercise zone must NEVER shrink to `exercise`!
            if fr.kind == "prose" and tok in {"exercise", "exercise_flush"}:
                in_ex_zone = is_exercise_page or (ex_header_y is not None and fr.y_bp > ex_header_y + 6.0)
                if not in_ex_zone and not _RE_EXERCISE_ITEM.match(fr.text.strip()):
                    tok = "body" if tok == "exercise" else "body_flush"
            bind_frame_to_token(fr, tok, pg, ds)

        # 3. Contiguous Theorem-Group Cohesion: if `(1)` & `(2)` are `theorem` and `(3)` dropped to `body`, unify!
        prose_sorted = sorted(
            [f for f in pg.frames if f.kind == "prose"],
            key=lambda f: f.y_bp,
        )
        for idx, fr in enumerate(prose_sorted):
            if fr.style_token in {"body", "body_flush", "exercise", "exercise_flush"} and ds.leadin_bold_enabled:
                prev_th = idx > 0 and prose_sorted[idx - 1].style_token in {"theorem", "theorem_flush"}
                next_th = idx + 1 < len(prose_sorted) and prose_sorted[idx + 1].style_token in {"theorem", "theorem_flush"}
                if prev_th and next_th:
                    gap_prev = fr.y_bp - (prose_sorted[idx - 1].y_bp + prose_sorted[idx - 1].height_bp)
                    gap_next = prose_sorted[idx + 1].y_bp - (fr.y_bp + fr.height_bp)
                    if gap_prev <= 28.0 and gap_next <= 28.0:
                        new_tok = "theorem" if fr.style_token in {"body", "exercise"} else "theorem_flush"
                        bind_frame_to_token(fr, new_tok, pg, ds)

        # 4. Lock folio format strictly to `ds.folio_template`
        if book_ir.rules is not None:
            book_ir.rules.folio.template = ds.folio_template
            book_ir.rules.folio.align_mode = ds.folio_align
            for fr in pg.frames:
                if fr.kind == "folio":
                    fr.text = book_ir.rules.folio.format_folio(pg.page_number, fallback_text=fr.text)
