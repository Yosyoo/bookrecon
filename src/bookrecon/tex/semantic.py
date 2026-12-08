"""Lift physical decoded lines into a coordinate-free semantic document AST (`SemanticBook`)."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..content.inline_visual import format_text_with_explicit_gaps
from ..program import BookProgram
from ..spec.hierarchy import _classify_heading_level
from .template import BookTemplate

_CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
_CIRCLED_SET = frozenset(_CIRCLED)
_RE_LEADIN = re.compile(r"^((?:例|定理|定义|推论|引理|注)\s*\d*(?:\.\d+)?)\s+")
_RE_EQ_TAG = re.compile(r"^[（(]\s*([A-Za-z0-9.\-—–一二三四五六七八九十]+)\s*[）)]$")
_RE_SUBITEM_HEAD = re.compile(r"^[（(]\s*\d+\s*[）)]")


class FootnoteItem(BaseModel):
    marker: str
    text: str


class SemanticBlock(BaseModel):
    kind: Literal["heading", "paragraph", "display_math", "quote", "table", "figure_row", "grid_row"]
    text: str = ""
    indent: bool = True
    level_id: str = "body"
    table_latex: str | None = None
    figures: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)


class SemanticPage(BaseModel):
    page_number: int
    header_text: str = ""
    folio_text: str = ""
    blocks: list[SemanticBlock] = Field(default_factory=list)
    footnotes: list[FootnoteItem] = Field(default_factory=list)
    custom_tex_body: str | None = None


class SemanticBook(BaseModel):
    """Pure semantic book representation with ZERO per-line (x, y) coordinates."""

    schema_version: str = "2.0"
    pages: list[SemanticPage] = Field(default_factory=list)


def _join_wrapped_text(prev: str, nxt: str) -> str:
    """Join two consecutive wrapped lines without spurious CJK spaces or accidental `$$`."""
    left = prev.rstrip()
    right = nxt.lstrip()
    if not left:
        return right
    if not right:
        return left
    # If line 1 ended an inline math span `$` and line 2 immediately opens one `$`, merge cleanly
    # into ONE inline math span instead of creating `$$` (which TeX parses as display math!)
    if left.endswith("$") and not left.endswith("$$") and right.startswith("$") and not right.startswith("$$"):
        return left[:-1] + " " + right[1:]
    # Merge wrapped `\uwave{阶梯}` + `\uwave{曲线}` cleanly into `\uwave{阶梯曲线}`
    if left.endswith("}") and right.startswith(r"\uwave{") and r"\uwave{" in left:
        return left[:-1] + right[len(r"\uwave{") :]
    # Insert space only when joining two ASCII alphanumeric tokens across a line wrap
    if left[-1].isascii() and left[-1].isalnum() and right[0].isascii() and right[0].isalnum():
        return left + " " + right
    return left + right


def _line_vspan(ln: dict[str, Any], body_pt: float) -> tuple[float, float]:
    sb = ln.get("source_bbox_bp")
    if sb and len(sb) == 4:
        return float(sb[1]), float(sb[3])
    y = float(ln.get("baseline_y_bp", 0.0))
    return y - 0.85 * body_pt, y + 0.15 * body_pt


def _group_main_lines_into_row_bands(
    main_lines: list[dict[str, Any]],
    body_pt: float,
) -> list[list[dict[str, Any]]]:
    """Group horizontally side-by-side lines/formulas into 2D row bands sorted left-to-right."""
    bands: list[list[dict[str, Any]]] = []
    for ln in sorted(main_lines, key=lambda x: (float(x.get("baseline_y_bp", 0.0)), float(x.get("x_bp", 0.0)))):
        ly0, ly1 = _line_vspan(ln, body_pt)
        lh = max(ly1 - ly0, body_pt * 0.8)
        lx0 = float(ln.get("x_bp", 0.0))
        lx1 = lx0 + max(float(ln.get("width_bp", 0.0)), 1.0)
        ly = float(ln.get("baseline_y_bp", 0.0))
        placed = False
        for band in bands:
            by0 = min(_line_vspan(b, body_pt)[0] for b in band)
            by1 = max(_line_vspan(b, body_pt)[1] for b in band)
            bh = max(by1 - by0, body_pt * 0.8)
            v_ov = min(ly1, by1) - max(ly0, by0)
            same_y = (v_ov >= 0.35 * min(lh, bh)) or (
                abs(ly - float(band[0].get("baseline_y_bp", 0.0))) <= 0.45 * body_pt
            )
            if same_y:
                h_collide = any(
                    (
                        min(lx1, float(b.get("x_bp", 0.0)) + max(float(b.get("width_bp", 0.0)), 1.0))
                        - max(lx0, float(b.get("x_bp", 0.0)))
                    )
                    > 0.18 * min(lx1 - lx0, max(float(b.get("width_bp", 0.0)), 1.0))
                    for b in band
                )
                if not h_collide:
                    band.append(ln)
                    placed = True
                    break
        if not placed:
            bands.append([ln])

    for band in bands:
        band.sort(key=lambda x: float(x.get("x_bp", 0.0)))
    bands.sort(key=lambda b: sum(float(x.get("baseline_y_bp", 0.0)) for x in b) / max(len(b), 1))
    return bands


def _split_wide_subitem_columns(ln: dict[str, Any], body_pt: float) -> list[str] | None:
    """Split a single physical line containing side-by-side numbered sub-items `(1) ...   (2) ...`."""
    gaps = ln.get("explicit_gaps") or []
    txt = str(ln.get("text", "")).strip()
    if not gaps or not txt or "$" in txt and txt.startswith("$$"):
        return None
    # Check if wide horizontal gaps (>= 2.0 * body_pt) sit right before numbered sub-item heads
    split_pts: list[int] = []
    for char_idx, gap_bp in sorted(gaps):
        idx_i = int(char_idx)
        if float(gap_bp) >= 2.0 * body_pt and 0 < idx_i < len(txt):
            tail = txt[idx_i:].lstrip()
            if _RE_SUBITEM_HEAD.match(tail):
                split_pts.append(idx_i)
    if not split_pts:
        return None
    cols: list[str] = []
    prev = 0
    for sp in split_pts:
        seg = txt[prev:sp].strip()
        if seg:
            cols.append(seg)
        prev = sp
    tail_seg = txt[prev:].strip()
    if tail_seg:
        cols.append(tail_seg)
    return cols if 2 <= len(cols) <= 4 else None


def _clean_heading_text(text: str) -> str:
    s = text.strip()
    # Normalize `2。逆映射` -> `2. 逆映射` (OCR occasionally turns section period into CJK stop)
    return re.sub(r"^(\d+(?:\.\d+)*)[。．]\s*", r"\1. ", s)


def extract_semantic_book(program: BookProgram, template: BookTemplate) -> SemanticBook:
    """Convert a BookProgram's per-page lines into a coordinate-free `SemanticBook`."""
    spec = program.spec
    body_pt = template.body_size_pt
    pages_out: list[SemanticPage] = []

    for p in program.content.get("pages", []):
        pnum = int(p["page_number"])
        margins = spec.margins_odd_pt if (pnum % 2 == 1) else spec.margins_even_pt
        if margins is None:
            margins = spec.margins_odd_pt or spec.margins_even_pt
        margin_l = margins[0] if margins is not None else template.margin_inner_bp
        margin_r = margins[1] if margins is not None else (template.trim_width_bp - template.margin_outer_bp)

        lines = sorted(p.get("lines", []), key=lambda ln: float(ln["baseline_y_bp"]))
        header_text = ""
        folio_text = ""
        fn_items: list[FootnoteItem] = []
        blocks: list[SemanticBlock] = []

        # 1. Extract headers, folios, and merge wrapped footnote lines into complete FootnoteItems
        # Distinguish bottom-of-page footnotes from mid-page smaller-font block quotes!
        page_h = float(p.get("height_bp", template.trim_height_bp))
        fn_rule_ys = [float(r["y_bp"]) for r in p.get("rules", []) if float(r["y_bp"]) >= 0.45 * page_h]
        fn_boundary_y = min(fn_rule_ys) if fn_rule_ys else (0.72 * page_h)

        main_lines: list[dict] = []
        for ln in lines:
            st = str(ln.get("style_id", "body"))
            txt = str(ln.get("text", "")).strip()
            if not txt:
                continue
            if st == "header":
                hdr_g = format_text_with_explicit_gaps(
                    txt, ln.get("explicit_gaps", []), min_gap_bp=0.65 * body_pt
                )
                header_text = (header_text + "  " + hdr_g).strip() if header_text else hdr_g
            elif st == "folio":
                folio_text = txt
            elif st == "small_body":
                main_lines.append(ln)
            elif st not in {"body", "heading", "quote"}:
                ln_y = float(ln["baseline_y_bp"])
                is_bottom_fn = (ln_y > fn_boundary_y) or (txt[0] in _CIRCLED_SET and ln_y > 0.65 * page_h)
                if is_bottom_fn:
                    if txt[0] in _CIRCLED_SET:
                        fn_items.append(FootnoteItem(marker=txt[0], text=txt[1:].strip()))
                    elif fn_items:
                        fn_items[-1].text = _join_wrapped_text(fn_items[-1].text, txt)
                    else:
                        fn_items.append(FootnoteItem(marker="", text=txt))
                else:
                    # Mid-page secondary line: promote to `quote` ONLY when the book actually has a
                    # quote style (or sustained indentation), else keep as `small_body` / `body`.
                    q_ln = dict(ln)
                    ln_x0 = float(ln.get("x_bp", margin_l))
                    if template.quote.enabled and ln_x0 >= margin_l + 1.25 * body_pt:
                        q_ln["style_id"] = "quote"
                    elif template.small_body.enabled and ln_x0 < margin_l + 1.25 * body_pt:
                        q_ln["style_id"] = "small_body"
                    else:
                        q_ln["style_id"] = "body"
                    main_lines.append(q_ln)
            else:
                main_lines.append(ln)

        # 2. Group side-by-side non-text figures into rows and interleave with main lines by y-position
        raw_nt = list(p.get("nontext_blocks", []))
        nt_events: list[tuple[float, SemanticBlock]] = []
        used_nt: set[int] = set()
        for i_nt, blk_nt in enumerate(raw_nt):
            if i_nt in used_nt:
                continue
            _bx0, by0, _bx1, by1 = (float(v) for v in blk_nt["bbox_bp"])
            if blk_nt.get("kind") == "table":
                used_nt.add(i_nt)
                if blk_nt.get("table_latex"):
                    nt_events.append(
                        (
                            by0,
                            SemanticBlock(
                                kind="table",
                                text=str(blk_nt.get("caption", "")),
                                indent=False,
                                table_latex=str(blk_nt["table_latex"]),
                            ),
                        )
                    )
            else:
                # Collect any side-by-side sibling figures sharing the same vertical band
                row_figs = [blk_nt]
                used_nt.add(i_nt)
                for j_nt in range(i_nt + 1, len(raw_nt)):
                    if j_nt in used_nt or raw_nt[j_nt].get("kind") == "table":
                        continue
                    _obx0, oby0, _obx1, oby1 = (float(v) for v in raw_nt[j_nt]["bbox_bp"])
                    v_ov = min(by1, oby1) - max(by0, oby0)
                    if v_ov >= 0.35 * min(by1 - by0, oby1 - oby0):
                        row_figs.append(raw_nt[j_nt])
                        used_nt.add(j_nt)
                row_figs.sort(key=lambda f: float(f["bbox_bp"][0]))
                row_y = min(float(f["bbox_bp"][1]) for f in row_figs)
                nt_events.append(
                    (
                        row_y,
                        SemanticBlock(
                            kind="figure_row",
                            indent=False,
                            figures=row_figs,
                        ),
                    )
                )
        nt_events.sort(key=lambda ev: ev[0])
        nt_cursor = 0

        # 3. Merge 2D row-banded lines into Paragraphs, Headings, DisplayMath (with \tag),
        #    Multi-Column GridRows (`grid_row`), Quotes, and NonText blocks!
        row_bands = _group_main_lines_into_row_bands(main_lines, body_pt)
        text_w = max(80.0, margin_r - margin_l)
        prev_kind: str | None = None
        prev_x1: float | None = None
        prev_layout_id: int | None = None
        active_prose_lvl: str = "body"

        for band in row_bands:
            band_y = sum(float(x.get("baseline_y_bp", 0.0)) for x in band) / len(band)
            while nt_cursor < len(nt_events) and nt_events[nt_cursor][0] < band_y - 0.65 * body_pt:
                blocks.append(nt_events[nt_cursor][1])
                prev_kind = nt_events[nt_cursor][1].kind
                prev_x1 = None
                prev_layout_id = None
                nt_cursor += 1

            # Case 3a: Multi-column row band (>= 2 distinct horizontal items on the exact same row!)
            if len(band) >= 2:
                # Subcase 1: Display equation + right-aligned equation tag `(3-2)` -> `\tag{3-2}`!
                if len(band) == 2:
                    left_ln, right_ln = band[0], band[1]
                    l_txt = str(left_ln.get("text", "")).strip()
                    r_txt = str(right_ln.get("text", "")).strip()
                    r_x0 = float(right_ln.get("x_bp", 0.0))
                    m_tag = _RE_EQ_TAG.match(r_txt)
                    is_left_math = (l_txt.startswith("$$") and l_txt.endswith("$$") and len(l_txt) > 4) or (
                        l_txt.startswith("$") and l_txt.endswith("$") and len(l_txt) > 2
                    )
                    if m_tag and is_left_math and r_x0 >= margin_l + 0.62 * text_w:
                        expr = l_txt[2:-2].strip() if l_txt.startswith("$$") else l_txt[1:-1].strip()
                        tag_inner = m_tag.group(1).strip()
                        blocks.append(
                            SemanticBlock(
                                kind="display_math",
                                text=rf"{expr} \tag{{{tag_inner}}}",
                                indent=False,
                                level_id=active_prose_lvl,
                            )
                        )
                        prev_kind = "display_math"
                        prev_x1 = None
                        prev_layout_id = None
                        continue

                # Subcase 2: True 2D multi-column row (e.g. `(1) ...  (2) ...` exercises or side-by-side equations)
                if len(band) <= 4:
                    row_lvl = (
                        "small_body"
                        if (
                            any(str(x.get("style_id", "")) == "small_body" for x in band)
                            or active_prose_lvl == "small_body"
                        )
                        else "body"
                    )
                    cols = [str(x.get("text", "")).strip() for x in band if str(x.get("text", "")).strip()]
                    if len(cols) >= 2:
                        blocks.append(
                            SemanticBlock(
                                kind="grid_row",
                                indent=False,
                                level_id=row_lvl,
                                columns=cols,
                            )
                        )
                        prev_kind = "grid_row"
                        prev_x1 = None
                        prev_layout_id = None
                        continue

            # Case 3b: Single-item row band
            for ln in band:
                st = str(ln.get("style_id", "body"))
                txt = str(ln.get("text", "")).strip()
                x0 = float(ln.get("x_bp", margin_l))
                x1 = x0 + float(ln.get("width_bp", 0.0))
                dl_id = ln.get("layout_block_id")

                # Detect single physical line whose wide explicit gap separates side-by-side `(1) ... (2) ...`
                wide_cols = _split_wide_subitem_columns(ln, body_pt) if st in {"body", "small_body"} else None
                if wide_cols is not None:
                    row_lvl = "small_body" if (st == "small_body" or active_prose_lvl == "small_body") else "body"
                    blocks.append(
                        SemanticBlock(kind="grid_row", indent=False, level_id=row_lvl, columns=wide_cols)
                    )
                    prev_kind = "grid_row"
                    prev_x1 = None
                    prev_layout_id = None
                    continue

                if txt.startswith("$$") and txt.endswith("$$") and len(txt) > 4:
                    blocks.append(
                        SemanticBlock(
                            kind="display_math",
                            text=txt[2:-2].strip(),
                            indent=False,
                            level_id=active_prose_lvl,
                        )
                    )
                    prev_kind = "display_math"
                    prev_x1 = None
                    prev_layout_id = None
                    continue

                if st == "heading":
                    clean_h = _clean_heading_text(
                        format_text_with_explicit_gaps(
                            txt, ln.get("explicit_gaps", []), min_gap_bp=0.65 * body_pt
                        )
                    )
                    sb = ln.get("source_bbox_bp")
                    h_pt = (float(sb[3]) - float(sb[1])) if sb else (body_pt * 1.15)
                    h_lvl = _classify_heading_level(clean_h, h_pt, body_pt)
                    blocks.append(
                        SemanticBlock(kind="heading", text=clean_h, indent=False, level_id=h_lvl)
                    )
                    prev_kind = "heading"
                    prev_x1 = None
                    prev_layout_id = None
                    active_prose_lvl = "body"
                    continue

                if st == "quote":
                    same_quote = prev_kind == "quote" and (
                        dl_id is None or prev_layout_id is None or dl_id == prev_layout_id
                    )
                    if same_quote and blocks:
                        blocks[-1].text = _join_wrapped_text(blocks[-1].text, txt)
                    else:
                        blocks.append(SemanticBlock(kind="quote", text=txt, indent=False))
                    prev_kind = "quote"
                    prev_x1 = x1
                    prev_layout_id = dl_id
                    continue

                # Body or small_body prose line: when PP-DocLayoutV3 layout_block_id is present, use it
                # directly as the authoritative paragraph boundary (never mixing body & small_body!)
                para_lvl = "small_body" if st == "small_body" else "body"
                active_prose_lvl = para_lvl
                is_indented = x0 >= margin_l + 1.15 * body_pt
                same_para_lvl = bool(blocks) and blocks[-1].kind == "paragraph" and blocks[-1].level_id == para_lvl
                if dl_id is not None and prev_layout_id is not None and prev_kind == "paragraph" and same_para_lvl:
                    starts_new_para = dl_id != prev_layout_id
                else:
                    prev_short = prev_x1 is not None and (margin_r - prev_x1) >= 1.85 * body_pt
                    starts_new_para = (
                        prev_kind != "paragraph" or not same_para_lvl or is_indented or prev_short
                    )
                if starts_new_para:
                    blocks.append(
                        SemanticBlock(kind="paragraph", text=txt, indent=is_indented, level_id=para_lvl)
                    )
                else:
                    blocks[-1].text = _join_wrapped_text(blocks[-1].text, txt)
                prev_kind = "paragraph"
                prev_x1 = x1
                prev_layout_id = dl_id

        while nt_cursor < len(nt_events):
            blocks.append(nt_events[nt_cursor][1])
            nt_cursor += 1

        pages_out.append(
            SemanticPage(
                page_number=pnum,
                header_text=header_text,
                folio_text=folio_text,
                blocks=blocks,
                footnotes=fn_items,
            )
        )

    return SemanticBook(pages=pages_out)
