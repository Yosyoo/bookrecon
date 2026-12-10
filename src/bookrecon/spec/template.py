"""Declarative book-wide typesetting template schema and MLLM + metrology inference.

Separates:
  - Qualitative publisher template structure (header rule style, folio style/position, footnote style,
    heading style, wavy-underline/bold-leadin conventions) -> inferred by MLLM when configured,
    with a deterministic geometric fallback when offline.
  - Quantitative physical measurements (trim size, odd/even margins, font files, exact point sizes,
    discrete line leading, headsep, footskip) -> supplied by S2/S3/S4 subpixel metrology.

Crucially, EVERY geometric parameter here is book-global (zero per-page scanner-bed drift!).
"""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Literal
from urllib.request import Request, urlopen

import numpy as np
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..glyphs.retrieve import (
    CandidateFont,
    _find_default_heiti_font,
    _find_default_latin_font,
    _find_default_math_font,
)
from ..program import BookProgram
from .hierarchy import BookHierarchy

_CIRCLED = frozenset("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳")


class HeadingLevelTemplate(BaseModel):
    size_pt: float
    size_name: str = ""
    font_path: str
    font_face_index: int = 0
    font_family: str = ""
    alignment: Literal["left", "center"] = "left"
    indent_em: float = 2.0
    space_before_pt: float = 12.0
    space_after_pt: float = 6.0


class HeaderTemplate(BaseModel):
    style: Literal["flanking_rules", "full_underline", "plain", "none"] = "plain"
    alignment: Literal["center", "outer", "inner"] = "outer"
    font_role: Literal["heiti", "songti"] = "heiti"
    font_path: str | None = None
    font_face_index: int = 0
    font_family: str = ""
    size_pt: float = 8.5
    size_name: str = ""
    rule_thickness_bp: float = 0.45
    rule_gap_bp: float = 3.5


class FolioTemplate(BaseModel):
    position: Literal["bottom_outer", "bottom_inner", "bottom_center", "in_header", "none"] = (
        "bottom_outer"
    )
    format: Literal["plain", "zero_padded_3", "dotted"] = "plain"
    size_pt: float = 9.0


class FootnoteTemplate(BaseModel):
    enabled: bool = False
    style: Literal["circled", "numeric"] = "circled"
    font_path: str | None = None
    font_face_index: int = 0
    font_family: str = ""
    size_pt: float = 8.5
    size_name: str = ""
    leading_pt: float = 10.5
    rule_width_frac: float = 0.28
    rule_thickness_bp: float = 0.45


class QuoteTemplate(BaseModel):
    enabled: bool = False
    font_path: str | None = None
    font_face_index: int = 0
    font_family: str = ""
    typeface_class: Literal["songti", "heiti", "kaiti", "fangsong"] = "songti"
    size_pt: float = 10.5
    size_name: str = ""
    leading_pt: float = 16.0
    left_indent_em: float = 2.0
    right_indent_em: float = 0.0


class SmallBodyTemplate(BaseModel):
    """Secondary smaller-font flush prose level (e.g. textbook exercises, notes, appendices)."""

    enabled: bool = False
    font_path: str | None = None
    font_face_index: int = 0
    font_family: str = ""
    size_pt: float = 9.0
    size_name: str = ""
    leading_pt: float = 13.0


class BookTemplate(BaseModel):
    """Complete book-wide declarative LaTeX master specification (zero per-page coordinates)."""

    schema_version: str = "2.0"
    template_source: Literal["mllm+metrology", "hierarchy+metrology", "geometry+metrology"] = (
        "geometry+metrology"
    )
    book_genre: Literal["monograph_humanities", "stem_textbook", "general"] = "general"

    # Global trim & mirror margins (identical across every page of the book!)
    trim_width_bp: float
    trim_height_bp: float
    margin_inner_bp: float
    margin_outer_bp: float
    margin_top_bp: float
    margin_bottom_bp: float
    headheight_bp: float = 14.0
    headsep_bp: float = 18.0
    footskip_bp: float = 32.0

    # Fonts
    body_font_path: str
    body_font_face_index: int = 0
    body_font_family: str = ""
    heiti_font_path: str | None = None
    heiti_font_face_index: int = 0
    latin_font_path: str
    latin_font_face_index: int = 0
    math_font_path: str
    math_font_face_index: int = 0

    # Global typography & Stage-A discovered heading hierarchy
    body_size_pt: float
    body_size_name: str = ""
    body_leading_pt: float
    parindent_em: float = 2.0
    heading_size_pt: float
    heading_style: Literal["left_heiti", "center_heiti", "left_songti_bold"] = "left_heiti"
    heading_beforeskip_pt: float = 12.0
    heading_afterskip_pt: float = 6.0
    heading_levels: dict[str, HeadingLevelTemplate] = Field(default_factory=dict)
    display_math_skip_pt: float = 6.0
    inline_emphasis_style: Literal["none", "uwave", "underline"] = "none"
    inline_leadin_bold: bool = False

    header: HeaderTemplate = Field(default_factory=HeaderTemplate)
    folio: FolioTemplate = Field(default_factory=FolioTemplate)
    footnote: FootnoteTemplate = Field(default_factory=FootnoteTemplate)
    quote: QuoteTemplate = Field(default_factory=QuoteTemplate)
    small_body: SmallBodyTemplate = Field(default_factory=SmallBodyTemplate)
    mllm_notes: str = ""


_MLLM_TEMPLATE_PROMPT = """\
You are a senior book typography and typesetting expert.
Inspect the provided scanned book page image(s) and identify the book's GLOBAL publisher layout template.
Do NOT output per-page pixel coordinates. Output ONLY a single valid JSON object with these exact keys:
{
  "book_genre": "<concise genre label>",
  "header_style": "flanking_rules" | "full_underline" | "double_underline" | "box_frame" | "plain" | "none",
  "header_alignment": "center" | "outer" | "inner" | "split",
  "header_font_role": "heiti" | "songti" | "kaiti" | "fangsong",
  "folio_position": "bottom_outer" | "bottom_inner" | "bottom_center" | "in_header" | "none",
  "folio_format": "plain" | "zero_padded_3" | "dotted" | "dashed" | "bracketed",
  "footnote_enabled": true | false,
  "footnote_style": "circled" | "numeric",
  "heading_style": "left_heiti" | "center_heiti" | "left_songti_bold" | "center_songti_bold",
  "inline_emphasis_style": "none" | "uwave" | "underline" | "bold",
  "inline_leadin_bold": true | false,
  "notes": "brief 1-sentence justification"
}
Rules:
- "flanking_rules": short horizontal rules flanking left & right of header text on the same line.
- "full_underline": a full-width horizontal rule underneath the running header.
- "zero_padded_3": zero-padded page numbers; "dotted" / "dashed" / "bracketed": decorated folios.
- "inline_emphasis_style": "uwave" if key terms have wavy underlines underneath them.
- "inline_leadin_bold": true if inline block-lead labels are visually set in bold or contrasting heading font.
Return ONLY valid JSON without markdown fences.
"""


def query_mllm_book_template(
    image_paths: list[str | Path],
    vlm_config: VLMConfig,
) -> dict[str, Any] | None:
    """Query an OpenAI-compatible Multimodal LLM to classify a book's qualitative layout template."""
    api_key = os.environ.get(vlm_config.api_key_env, "")
    if not vlm_config.base_url or not vlm_config.model or not api_key:
        return None
    valid_imgs = [Path(p) for p in image_paths if Path(p).is_file()][:3]
    if not valid_imgs:
        return None

    content: list[dict[str, Any]] = [{"type": "text", "text": _MLLM_TEMPLATE_PROMPT}]
    for img_p in valid_imgs:
        b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
        mime = "image/jpeg" if img_p.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

    payload: dict[str, Any] = {
        "model": vlm_config.model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": min(1024, vlm_config.max_tokens),
    }
    if vlm_config.thinking_mode:
        payload["thinking"] = {"type": vlm_config.thinking_mode}
    url = vlm_config.base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urlopen(req, timeout=getattr(vlm_config, "timeout", 120)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw = str(data["choices"][0]["message"]["content"]).strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except (OSError, ValueError, KeyError, IndexError):
        return None


def infer_book_template_from_program(
    program: BookProgram,
    cjk_font: CandidateFont,
    *,
    hierarchy: BookHierarchy | None = None,
    vlm_config: VLMConfig | None = None,
    sample_page_images: list[str | Path] | None = None,
    printed_parity_flip: bool = False,
) -> BookTemplate:
    """Fuse book-wide S2/S3/S4 subpixel metrology with MLLM (or geometric) qualitative template analysis.

    All returned page geometry parameters are BOOK-WIDE CONSTANTS (median-locked across all pages),
    eliminating per-page scanner-bed translation drift.
    """
    spec = program.spec
    pages = program.content.get("pages", [])
    if not pages:
        raise ValueError("BookProgram has no pages to infer template from")

    body_pt = spec.styles["body"].size.size_pt
    body_lead = spec.grid.leading_rule.leading_pt

    trim_w = round(float(np.median([float(p["width_bp"]) for p in pages])), 2)
    trim_h = round(float(np.median([float(p["height_bp"]) for p in pages])), 2)

    # Book-wide mirror margins from S3 margins_odd / margins_even, respecting printed parity when front matter flips PDF parity
    m_odd = spec.margins_even_pt if printed_parity_flip else spec.margins_odd_pt
    m_even = spec.margins_odd_pt if printed_parity_flip else spec.margins_even_pt
    if m_odd and m_even:
        text_w = round(0.5 * ((m_odd[1] - m_odd[0]) + (m_even[1] - m_even[0])), 2)
        # Standard bookbinding convention: odd (recto) left = inner, even (verso) right = inner
        inner_m = round(0.5 * (m_odd[0] + (trim_w - m_even[1])), 2)
        outer_m = round(trim_w - inner_m - text_w, 2)
    elif m_odd or m_even:
        m = m_odd or m_even
        assert m is not None
        inner_m = round(m[0], 2)
        outer_m = round(trim_w - m[1], 2)
    else:
        text_w = spec.grid.n_chars * body_pt
        inner_m = round(0.5 * (trim_w - text_w), 2)
        outer_m = inner_m
    text_w = max(120.0, trim_w - inner_m - outer_m)

    # Collect per-page vertical landmarks relative to each page's body top so scanner-bed y-drift cancels!
    body_top_ys: list[float] = []
    body_bottom_ys: list[float] = []
    head_gaps: list[float] = []
    folio_gaps: list[float] = []
    header_rules_below: list[bool] = []
    header_rule_widths: list[float] = []
    header_aligns: list[str] = []
    folio_positions: list[str] = []
    folio_formats: list[str] = []
    fn_rule_fracs: list[float] = []
    fn_dys: list[float] = []
    fn_count = 0
    has_uwave = False
    has_math = False
    has_leadin = False
    re_leadin = re.compile(r"^(?:例\s*\d+|定理\s*\d*|定义\s*\d*|推论\s*\d*|注\s*\d*)")

    for p in pages:
        pnum = int(p["page_number"])
        pw = float(p["width_bp"])
        lines = sorted(p.get("lines", []), key=lambda ln: float(ln["baseline_y_bp"]))
        rules = p.get("rules", [])
        body_lines = [ln for ln in lines if ln.get("style_id") in {"body", "small_body", "quote"}]
        hdr_lines = [ln for ln in lines if ln.get("style_id") == "header"]
        fol_lines = [ln for ln in lines if ln.get("style_id") == "folio"]
        fn_lines = [
            ln
            for ln in lines
            if ln.get("style_id") not in {"body", "small_body", "quote", "header", "folio", "heading"}
        ]

        nt_blocks = p.get("nontext_blocks", [])
        if body_lines:
            first_y = float(body_lines[0]["baseline_y_bp"])
            first_top_y = first_y - 0.85 * body_pt
            # If a figure or table sits at the top of the page above the first body line,
            # use its top edge so figure-top pages never bias the book's global top margin downward!
            if nt_blocks:
                min_nt_y = min(float(b["bbox_bp"][1]) for b in nt_blocks)
                first_top_y = min(first_top_y, min_nt_y)
            body_top_ys.append(first_top_y)
            last_content_y = float((fn_lines[-1] if fn_lines else body_lines[-1])["baseline_y_bp"])
            if nt_blocks:
                last_content_y = max(last_content_y, max(float(b["bbox_bp"][3]) for b in nt_blocks))
            body_bottom_ys.append(last_content_y + 0.25 * body_pt)

            # Use printed folio parity (recto=odd, verso=even) when available, since PDF front-matter
            # often offsets PDF page indices relative to the book's actual recto/verso binding!
            book_pnum = pnum
            if fol_lines:
                f_digits = re.findall(r"\d+", str(fol_lines[0]["text"]))
                if f_digits:
                    book_pnum = int(f_digits[0])

            if hdr_lines:
                hy = float(hdr_lines[0]["baseline_y_bp"])
                head_gaps.append(max(8.0, first_top_y - hy))
                hx0 = float(hdr_lines[0]["x_bp"])
                hx1 = hx0 + float(hdr_lines[0]["width_bp"])
                hxc = 0.5 * (hx0 + hx1)
                if abs(hxc - 0.5 * pw) <= 0.12 * pw:
                    header_aligns.append("center")
                elif (book_pnum % 2 == 1 and hxc > 0.5 * pw) or (book_pnum % 2 == 0 and hxc < 0.5 * pw):
                    header_aligns.append("outer")
                else:
                    header_aligns.append("inner")

                top_rules = [r for r in rules if float(r["y_bp"]) < first_y]
                if top_rules:
                    total_rw = sum(float(r["x1_bp"]) - float(r["x0_bp"]) for r in top_rules)
                    header_rule_widths.append(total_rw / text_w)
                    # If rule is visibly below header baseline -> full_underline; if inline -> flanking_rules
                    min_ry = min(float(r["y_bp"]) for r in top_rules)
                    header_rules_below.append(min_ry > hy + 1.5)

            if fol_lines:
                fy = float(fol_lines[0]["baseline_y_bp"])
                folio_gaps.append(max(14.0, fy - last_content_y))
                ftxt = str(fol_lines[0]["text"]).strip()
                if "·" in ftxt or "•" in ftxt or "." in ftxt:
                    folio_formats.append("dotted")
                elif len(ftxt) >= 3 and ftxt.startswith("0") and ftxt.isdigit():
                    folio_formats.append("zero_padded_3")
                else:
                    folio_formats.append("plain")
                fxc = float(fol_lines[0]["x_bp"]) + 0.5 * float(fol_lines[0]["width_bp"])
                if abs(fxc - 0.5 * pw) <= 0.12 * pw:
                    folio_positions.append("bottom_center")
                else:
                    # On verso (even), left is outer; on recto (odd), right is outer
                    is_outer = (book_pnum % 2 == 1 and fxc > 0.5 * pw) or (
                        book_pnum % 2 == 0 and fxc < 0.5 * pw
                    )
                    folio_positions.append("bottom_outer" if is_outer else "bottom_inner")

        if fn_lines:
            fn_count += len(fn_lines)
            for k in range(1, len(fn_lines)):
                dy = float(fn_lines[k]["baseline_y_bp"]) - float(fn_lines[k - 1]["baseline_y_bp"])
                if 5.0 <= dy <= 18.0:
                    fn_dys.append(dy)
            fn_y0 = float(fn_lines[0]["baseline_y_bp"])
            mid_rules = [
                r for r in rules if 0.40 * trim_h <= float(r["y_bp"]) <= fn_y0
            ]
            for r in mid_rules:
                fn_rule_fracs.append((float(r["x1_bp"]) - float(r["x0_bp"])) / text_w)

        for ln in lines:
            txt = str(ln.get("text", ""))
            if r"\uwave{" in txt:
                has_uwave = True
            if "$" in txt:
                has_math = True
            if ln.get("style_id") == "body" and re_leadin.match(txt.strip()):
                has_leadin = True

    # Global top/bottom margins: anchor to Stage-A book-wide hierarchy frame when available
    # (so 1-page subsets and full-book runs share the EXACT same vertical margins!), else median over decoded pages.
    margin_top = (
        round(hierarchy.margin_top_bp, 2)
        if (hierarchy is not None and hierarchy.margin_top_bp is not None)
        else round(float(np.median(body_top_ys)) if body_top_ys else 70.0, 2)
    )
    body_bot = float(np.median(body_bottom_ys)) if body_bottom_ys else (trim_h - 68.0)
    margin_bottom = (
        round(hierarchy.margin_bottom_bp, 2)
        if (hierarchy is not None and hierarchy.margin_bottom_bp is not None)
        else round(max(42.0, trim_h - body_bot), 2)
    )
    headsep = (
        round(hierarchy.headsep_bp, 2)
        if (hierarchy is not None and hierarchy.headsep_bp is not None)
        else round(float(np.median(head_gaps)) if head_gaps else 18.0, 2)
    )
    footskip = (
        round(hierarchy.footskip_bp, 2)
        if (hierarchy is not None and hierarchy.footskip_bp is not None)
        else round(float(np.median(folio_gaps)) if folio_gaps else 30.0, 2)
    )

    # Resolve secondary/footnote/heading font sizes from BookSpecV2
    smaller = sorted(
        [st.size.size_pt for k, st in spec.styles.items() if k != "body" and st.size.size_pt < 0.92 * body_pt]
    )
    fn_size = round(smaller[0], 2) if smaller else round(body_pt * 0.80, 2)
    fn_lead = round(float(np.median(fn_dys)), 2) if fn_dys else round(fn_size * 1.18, 2)
    hdr_size = round(smaller[0], 2) if smaller else round(body_pt * 0.80, 2)
    fol_size = round(smaller[-1], 2) if smaller else round(body_pt * 0.85, 2)
    hdg_size = round(body_pt * 1.15, 2)

    # Geometric qualitative template defaults
    if header_rules_below:
        if any(header_rules_below) and (float(np.median(header_rule_widths)) >= 0.65):
            hdr_style: Literal["flanking_rules", "full_underline", "plain", "none"] = "full_underline"
        else:
            hdr_style = "flanking_rules"
    elif head_gaps:
        hdr_style = "plain"
    else:
        hdr_style = "none"

    hdr_align: Literal["center", "outer", "inner"] = (
        max(set(header_aligns), key=header_aligns.count)  # type: ignore[assignment]
        if header_aligns
        else ("center" if hdr_style == "flanking_rules" else "inner")
    )
    fol_pos: Literal["bottom_outer", "bottom_inner", "bottom_center", "in_header", "none"] = (
        max(set(folio_positions), key=folio_positions.count)  # type: ignore[assignment]
        if folio_positions
        else "bottom_outer"
    )
    fol_fmt: Literal["plain", "zero_padded_3", "dotted"] = (
        max(set(folio_formats), key=folio_formats.count)  # type: ignore[assignment]
        if folio_formats
        else "plain"
    )
    fn_enabled = fn_count > 0
    fn_rule_frac = round(float(np.clip(np.median(fn_rule_fracs), 0.15, 0.50)), 3) if fn_rule_fracs else 0.28
    book_genre: Literal["monograph_humanities", "stem_textbook", "general"] = (
        "stem_textbook" if has_math else ("monograph_humanities" if fn_enabled else "general")
    )
    emph_style: Literal["none", "uwave", "underline"] = "uwave" if has_uwave else "none"
    heading_style: Literal["left_heiti", "center_heiti", "left_songti_bold"] = "left_heiti"
    hdr_font_role: Literal["heiti", "songti"] = "heiti"
    fn_style: Literal["circled", "numeric"] = "circled"
    source_tag: Literal["mllm+metrology", "geometry+metrology"] = "geometry+metrology"
    mllm_notes = ""

    # Optional MLLM-assisted qualitative template override (zero hardcoding for unseen book designs!)
    if vlm_config is not None and sample_page_images:
        mllm_res = query_mllm_book_template(sample_page_images, vlm_config)
        if mllm_res is not None:
            source_tag = "mllm+metrology"
            if mllm_res.get("book_genre") in {"monograph_humanities", "stem_textbook", "general"}:
                book_genre = mllm_res["book_genre"]
            if mllm_res.get("header_style") in {"flanking_rules", "full_underline", "plain", "none"}:
                hdr_style = mllm_res["header_style"]
            if mllm_res.get("header_alignment") in {"center", "outer", "inner"}:
                hdr_align = mllm_res["header_alignment"]
            if mllm_res.get("header_font_role") in {"heiti", "songti"}:
                hdr_font_role = mllm_res["header_font_role"]
            if mllm_res.get("folio_position") in {
                "bottom_outer",
                "bottom_inner",
                "bottom_center",
                "in_header",
                "none",
            }:
                fol_pos = mllm_res["folio_position"]
            if mllm_res.get("folio_format") in {"plain", "zero_padded_3", "dotted"}:
                fol_fmt = mllm_res["folio_format"]
            if isinstance(mllm_res.get("footnote_enabled"), bool):
                fn_enabled = mllm_res["footnote_enabled"]
            if mllm_res.get("footnote_style") in {"circled", "numeric"}:
                fn_style = mllm_res["footnote_style"]
            if mllm_res.get("heading_style") in {"left_heiti", "center_heiti", "left_songti_bold"}:
                heading_style = mllm_res["heading_style"]
            if mllm_res.get("inline_emphasis_style") in {"none", "uwave", "underline"}:
                emph_style = mllm_res["inline_emphasis_style"]
            if isinstance(mllm_res.get("inline_leadin_bold"), bool):
                has_leadin = mllm_res["inline_leadin_bold"]
            mllm_notes = str(mllm_res.get("notes", ""))

    heiti = _find_default_heiti_font()
    latin_path, latin_idx = _find_default_latin_font()
    math_path, math_idx = _find_default_math_font()

    # Override per-level fonts, discrete sizes, leading, and heading hierarchy directly from Stage-A BookHierarchy!
    hdr_font_path: str | None = heiti[0] if (hdr_font_role == "heiti" and heiti) else cjk_font.path
    hdr_font_idx: int = heiti[1] if (hdr_font_role == "heiti" and heiti) else cjk_font.face_index
    hdr_font_family = Path(hdr_font_path).stem if hdr_font_path else cjk_font.family
    hdr_size_name = ""

    fn_font_path: str | None = cjk_font.path
    fn_font_idx: int = cjk_font.face_index
    fn_font_family = cjk_font.family
    fn_size_name = ""

    quote_tmpl = QuoteTemplate(
        enabled=False,
        font_path=cjk_font.path,
        font_face_index=cjk_font.face_index,
        font_family=cjk_font.family,
        size_pt=round(body_pt, 2),
        leading_pt=round(body_lead, 2),
    )
    small_body_tmpl = SmallBodyTemplate(
        enabled=False,
        font_path=cjk_font.path,
        font_face_index=cjk_font.face_index,
        font_family=cjk_font.family,
        size_pt=round(max(8.0, body_pt * 0.86), 2),
        leading_pt=round(max(11.0, body_lead * 0.84), 2),
    )

    heading_levels: dict[str, HeadingLevelTemplate] = {}
    if hierarchy is not None:
        if source_tag == "geometry+metrology":
            source_tag = "hierarchy+metrology"
        if "header" in hierarchy.levels:
            hl = hierarchy.levels["header"]
            hdr_size = hl.size.size_pt
            hdr_size_name = hl.size.name
            hdr_font_path = hl.font.path
            hdr_font_idx = hl.font.face_index
            hdr_font_family = hl.font.family
        if "footnote" in hierarchy.levels:
            fl = hierarchy.levels["footnote"]
            fn_enabled = True
            fn_size = fl.size.size_pt
            fn_size_name = fl.size.name
            if fl.leading_pt is not None:
                fn_lead = fl.leading_pt
            fn_font_path = fl.font.path
            fn_font_idx = fl.font.face_index
            fn_font_family = fl.font.family
        if "quote" in hierarchy.levels:
            ql = hierarchy.levels["quote"]
            quote_tmpl = QuoteTemplate(
                enabled=True,
                font_path=ql.font.path,
                font_face_index=ql.font.face_index,
                font_family=ql.font.family,
                typeface_class=ql.typeface_class,
                size_pt=ql.size.size_pt,
                size_name=ql.size.name,
                leading_pt=ql.leading_pt if ql.leading_pt is not None else round(body_lead * 0.94, 2),
                left_indent_em=2.0,
                right_indent_em=0.0,
            )
        if "small_body" in hierarchy.levels:
            slv = hierarchy.levels["small_body"]
            small_body_tmpl = SmallBodyTemplate(
                enabled=True,
                font_path=slv.font.path,
                font_face_index=slv.font.face_index,
                font_family=slv.font.family,
                size_pt=slv.size.size_pt,
                size_name=slv.size.name,
                leading_pt=slv.leading_pt if slv.leading_pt is not None else round(slv.size.size_pt * 1.38, 2),
            )
        if "folio" in hierarchy.levels:
            fol_size = min(fol_size, hierarchy.levels["folio"].size.size_pt)
        for h_key in ("chapter_heading", "section_heading", "subsection_heading", "subsubsection_heading"):
            if h_key in hierarchy.levels:
                hlv = hierarchy.levels[h_key]
                heading_levels[h_key] = HeadingLevelTemplate(
                    size_pt=hlv.size.size_pt,
                    size_name=hlv.size.name,
                    font_path=hlv.font.path,
                    font_face_index=hlv.font.face_index,
                    font_family=hlv.font.family,
                    alignment="center" if hlv.alignment == "center" else "left",
                    indent_em=hlv.indent_em if hlv.alignment != "center" else 0.0,
                    space_before_pt=max(6.0, hlv.space_before_pt),
                    space_after_pt=max(4.0, hlv.space_after_pt),
                )
        if "section_heading" in heading_levels:
            hdg_size = heading_levels["section_heading"].size_pt
        elif "subsection_heading" in heading_levels:
            hdg_size = heading_levels["subsection_heading"].size_pt

    return BookTemplate(
        template_source=source_tag,
        book_genre=book_genre,
        trim_width_bp=trim_w,
        trim_height_bp=trim_h,
        margin_inner_bp=inner_m,
        margin_outer_bp=outer_m,
        margin_top_bp=margin_top,
        margin_bottom_bp=margin_bottom,
        headheight_bp=round(max(12.0, hdr_size * 1.4), 2),
        headsep_bp=headsep,
        footskip_bp=footskip,
        body_font_path=cjk_font.path,
        body_font_face_index=cjk_font.face_index,
        body_font_family=cjk_font.family,
        heiti_font_path=heiti[0] if heiti else None,
        heiti_font_face_index=heiti[1] if heiti else 0,
        latin_font_path=latin_path,
        latin_font_face_index=latin_idx,
        math_font_path=math_path,
        math_font_face_index=math_idx,
        body_size_pt=round(body_pt, 3),
        body_size_name=spec.styles["body"].size.name,
        body_leading_pt=round(body_lead, 3),
        parindent_em=2.0,
        heading_size_pt=hdg_size,
        heading_style=heading_style,
        heading_levels=heading_levels,
        inline_emphasis_style=emph_style,
        inline_leadin_bold=has_leadin,
        header=HeaderTemplate(
            style=hdr_style,
            alignment=hdr_align,
            font_role=hdr_font_role,
            font_path=hdr_font_path,
            font_face_index=hdr_font_idx,
            font_family=hdr_font_family,
            size_pt=hdr_size,
            size_name=hdr_size_name,
        ),
        folio=FolioTemplate(
            position=fol_pos,
            format=fol_fmt,
            size_pt=fol_size,
        ),
        footnote=FootnoteTemplate(
            enabled=fn_enabled,
            style=fn_style,
            font_path=fn_font_path,
            font_face_index=fn_font_idx,
            font_family=fn_font_family,
            size_pt=fn_size,
            size_name=fn_size_name,
            leading_pt=fn_lead,
            rule_width_frac=fn_rule_frac,
        ),
        quote=quote_tmpl,
        small_body=small_body_tmpl,
        mllm_notes=mllm_notes,
    )
