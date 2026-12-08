"""Frame-Anchored Typst emitter (`book.typ`) and ultra-fast in-process Typst compiler."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pdfplumber
import typst
from pydantic import BaseModel, Field

from ..glyphs.atlas import _is_cjk_ideograph
from ..util import file_hash, write_json
from .ir import BookTypstPalette, InlineStyleSpan, RichBookIR, RichFrame, TypefaceClass
from .math_conv import latex_math_to_typst

_CIRCLED_SET = frozenset("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳")
_RE_RICH_TOKEN = re.compile(r"\\uwave\{([^{}]+)\}|\$\$([^$]+)\$\$|\$([^$]+)\$")
_RE_CJK_PAREN = re.compile(r"\(([\u4e00-\u9fff][^()$]{0,18})\)")


def _normalize_cjk_parens(text: str) -> str:
    """Restore full-width Chinese parentheses ONLY around pure CJK runs (never touching math)."""
    return _RE_CJK_PAREN.sub(r"（\1）", text)


class TypstCompileResult(BaseModel):
    typ_path: str
    pdf_path: str
    pdf_sha256: str
    page_count: int
    total_chars_extracted: int
    total_image_xobjects: int
    page_images: list[str] = Field(default_factory=list)


def _escape_typst_text(text: str, *, preserve_wide_gaps: bool = False) -> str:
    """Escape plain prose text for Typst markup while mapping explicit wide gaps cleanly."""
    if preserve_wide_gaps and "  " in text:
        parts = re.split(r" {2,}", text)
        return "#h(1em)".join(_escape_typst_text(p, preserve_wide_gaps=False) for p in parts)
    out: list[str] = []
    for ch in text:
        if ch in r"\#*_$<>@[]~`":
            out.append("\\" + ch)
        elif ch == '"':
            out.append('\\"')
        elif ch in _CIRCLED_SET:
            out.append(f"#super[{ch}];")
        else:
            out.append(ch)
    res = "".join(out)
    # Prevent Typst from interpreting leading `13. ` / `- ` / `+ ` inside `#par[...]` as a block list!
    res = re.sub(r"^(\s*\d+)\.(?=\s)", r"\1\\.", res)
    res = re.sub(r"^(\s*)([\-+])(?=\s)", r"\1\\\2", res)
    return res


def _font_expr(cls: TypefaceClass, palette: BookTypstPalette) -> str:
    fam = {
        "songti": palette.songti_family,
        "heiti": palette.heiti_family,
        "kaiti": palette.kaiti_family,
        "fangsong": palette.fangsong_family,
    }.get(cls, palette.songti_family)
    return f'("{fam}", "{palette.latin_family}", "Songti SC")'


def _format_rich_segment(
    text: str,
    palette: BookTypstPalette,
    *,
    preserve_wide_gaps: bool = False,
    superscript_circled: bool = True,
) -> str:
    """Emit Typst rich text supporting `\\uwave{...}`, inline `$...$`, and optional superscript notes."""
    parts: list[str] = []
    pos = 0
    for m in _RE_RICH_TOKEN.finditer(text):
        if m.start() > pos:
            seg = _normalize_cjk_parens(text[pos : m.start()])
            if not superscript_circled:
                seg_esc = "".join(("\\" + c if c in r"\#*_$<>@[]~`" else c) for c in seg)
                parts.append(seg_esc)
            else:
                parts.append(_escape_typst_text(seg, preserve_wide_gaps=preserve_wide_gaps))
        if m.group(1) is not None:
            inner = _format_rich_segment(
                m.group(1),
                palette,
                preserve_wide_gaps=preserve_wide_gaps,
                superscript_circled=superscript_circled,
            )
            parts.append(f"#uwave[{inner}];")
        else:
            raw_m = (m.group(2) if m.group(2) is not None else m.group(3)).strip()
            typ_m, _tag = latex_math_to_typst(raw_m)
            if typ_m:
                if m.group(2) is not None:
                    parts.append(f"$ {typ_m} $")
                else:
                    parts.append(f"${typ_m}$")
            else:
                parts.append(_escape_typst_text(raw_m))
        pos = m.end()
    if pos < len(text):
        tail = _normalize_cjk_parens(text[pos:])
        if not superscript_circled:
            tail_esc = "".join(("\\" + c if c in r"\#*_$<>@[]~`" else c) for c in tail)
            parts.append(tail_esc)
        else:
            parts.append(_escape_typst_text(tail, preserve_wide_gaps=preserve_wide_gaps))
    return "".join(parts)


def _format_text_with_inline_styles(
    text: str,
    inline_styles: list[InlineStyleSpan],
    palette: BookTypstPalette,
    *,
    preserve_wide_gaps: bool = False,
    superscript_circled: bool = True,
) -> str:
    if not inline_styles:
        return _format_rich_segment(
            text,
            palette,
            preserve_wide_gaps=preserve_wide_gaps,
            superscript_circled=superscript_circled,
        )
    spans = sorted(inline_styles, key=lambda s: (s.start, s.end))
    out: list[str] = []
    cur = 0
    n = len(text)
    for sp in spans:
        s0 = max(cur, min(sp.start, n))
        s1 = max(s0, min(sp.end, n))
        if s0 > cur:
            out.append(
                _format_rich_segment(
                    text[cur:s0],
                    palette,
                    preserve_wide_gaps=preserve_wide_gaps,
                    superscript_circled=superscript_circled,
                )
            )
        if s1 > s0:
            inner = _format_rich_segment(
                text[s0:s1],
                palette,
                preserve_wide_gaps=preserve_wide_gaps,
                superscript_circled=superscript_circled,
            )
            f_ex = _font_expr(sp.font_class, palette)
            out.append(f"#text(font: {f_ex})[{inner}]#h(0.55em)")
            # Consume trailing whitespace right after styled prefix so we don't double-space
            cur = s1
            while cur < n and text[cur] in " \t　":
                cur += 1
        else:
            cur = s1
    if cur < n:
        out.append(
            _format_rich_segment(
                text[cur:],
                palette,
                preserve_wide_gaps=preserve_wide_gaps,
                superscript_circled=superscript_circled,
            )
        )
    return "".join(out)


def _emit_table_typst(frame: RichFrame, palette: BookTypstPalette) -> str:
    """Emit an exact-geometry native Typst `#table` honoring scanned column widths, row heights, and vertical CJK headers."""
    td = frame.table_data
    if td is None or not td.rows or not td.rows[0]:
        return ""
    rows = td.rows
    n_rows = len(rows)
    n_cols = len(rows[0])

    # Column widths in exact bp
    if td.col_widths_frac and len(td.col_widths_frac) == n_cols:
        col_ws = [max(8.0, round(f * frame.width_bp, 2)) for f in td.col_widths_frac]
    else:
        # Content-weighted column distribution inside exact `frame.width_bp`
        # Uses smooth sqrt weighting for paragraph-heavy columns so 40%-wide prose columns aren't starved!
        col_lens: list[float] = []
        for ci in range(n_cols):
            lens = [
                sum(1.6 if _is_cjk_ideograph(ch) else 1.0 for ch in str(r[ci].get("text", "")))
                for r in rows
                if ci < len(r)
                and not r[ci].get("covered")
                and int(r[ci].get("colspan", 1)) == 1
                and int(r[ci].get("rowspan", 1)) == 1
            ]
            max_l = float(max(lens)) if lens else 2.5
            w_l = max_l if max_l <= 14.0 else min(42.0, 14.0 + 2.2 * (max_l - 14.0) ** 0.5)
            col_lens.append(max(2.0, w_l))
        tot_l = sum(col_lens)
        col_ws = [max(9.0, round((cl / tot_l) * frame.width_bp, 2)) for cl in col_lens]
        sc = frame.width_bp / max(sum(col_ws), 1.0)
        col_ws = [round(w * sc, 2) for w in col_ws]

    # Detect whether this is a text-heavy paragraph table (e.g. policy/chronology tables with multi-line prose cells)
    max_cell_chars = max(
        (len(str(c.get("text", "")).strip()) for row in rows for c in row if not c.get("covered")),
        default=0,
    )
    is_paragraph_table = max_cell_chars >= 36

    # Row heights in exact bp
    if td.row_heights_frac and len(td.row_heights_frac) == n_rows:
        row_hs = [max(10.0, round(f * frame.height_bp, 2)) for f in td.row_heights_frac]
    else:
        row_weights: list[float] = []
        for r_i, row in enumerate(rows):
            max_lines = 1.0
            for ci, cell in enumerate(row):
                if cell.get("covered"):
                    continue
                cs = int(cell.get("colspan", 1))
                rs = int(cell.get("rowspan", 1))
                txt = str(cell.get("text", "")).strip()
                cw = sum(col_ws[ci : min(n_cols, ci + cs)])
                if cw < 24.0 and len(txt) >= 3 and sum(1 for c in txt if _is_cjk_ideograph(c)) >= 2:
                    max_lines = max(max_lines, len(txt) / max(rs, 1) * 0.95)
                elif len(txt) >= 16:
                    c_per_line = max(4.0, (cw - 8.0) / max(frame.size_pt * 0.95, 6.0))
                    max_lines = max(max_lines, (len(txt) / c_per_line) / max(rs, 1))
            row_weights.append(max(1.2, max_lines))
        tot_rw = sum(row_weights)
        row_hs = [max(11.0, round((rw / tot_rw) * frame.height_bp, 2)) for rw in row_weights]

    col_spec = "(" + ", ".join(f"{w:.2f}pt" for w in col_ws) + ")"
    aligns = td.col_alignments if (td.col_alignments and len(td.col_alignments) == n_cols) else ["c"] * n_cols
    align_map = {"l": "left + horizon", "c": "center + horizon", "r": "right + horizon"}
    align_spec = "(" + ", ".join(align_map.get(a, "center + horizon") for a in aligns) + ")"

    # Pick clean readable table font size; for text-heavy paragraph tables, auto-fit font size so
    # EVERY multi-line cell fits inside its exact scanned box with ZERO vertical overflow!
    min_cw = min(col_ws)
    tbl_sz = float(np.clip(min(frame.size_pt, min_cw * 0.68 if n_cols >= 10 else frame.size_pt), 7.2, 9.5))
    inset_x = 1.0 if n_cols >= 10 else (2.0 if n_cols >= 7 else 3.5)
    inset_y = 1.4 if n_cols >= 10 else (2.0 if is_paragraph_table else 2.4)

    if is_paragraph_table:
        # Compute minimum font size scale needed so no paragraph cell overflows its scanned height
        worst_ratio = 1.0
        for r_i, row in enumerate(rows):
            for ci, cell in enumerate(row):
                if cell.get("covered"):
                    continue
                txt = str(cell.get("text", "")).strip()
                if len(txt) < 18:
                    continue
                cs = int(cell.get("colspan", 1))
                rs = int(cell.get("rowspan", 1))
                cw = max(20.0, sum(col_ws[ci : min(n_cols, ci + cs)]) - 2.0 * inset_x)
                ch_h = max(14.0, sum(row_hs[r_i : min(n_rows, r_i + rs)]) - 2.0 * inset_y)
                eff_chars = sum(1.02 if _is_cjk_ideograph(c) else 0.56 for c in txt)
                est_lines = max(1.0, (eff_chars * tbl_sz) / cw)
                est_h = est_lines * (tbl_sz * 1.24)
                if est_h > ch_h:
                    worst_ratio = max(worst_ratio, (est_h / ch_h) ** 0.52)
        if worst_ratio > 1.02:
            tbl_sz = round(max(6.4, tbl_sz / worst_ratio), 2)

    # For text-heavy paragraph tables, use `auto` row heights (prevents any multi-line cell from ever
    # spilling out of a fixed pt box onto the next row!), while keeping exact `row_hs` on numeric grids!
    row_spec = "auto" if is_paragraph_table else ("(" + ", ".join(f"{h:.2f}pt" for h in row_hs) + ")")

    if td.table_style == "full_grid":
        stroke_expr = "0.45pt + black"
    elif td.table_style == "open_sides":
        stroke_expr = (
            f"(x, y) => (left: if x == 0 {{ none }} else {{ 0.45pt + black }}, "
            f"right: none, top: if y == 0 {{ 0.8pt + black }} else {{ 0.45pt + black }}, "
            f"bottom: if y == {n_rows - 1} {{ 0.8pt + black }} else {{ 0.45pt + black }})"
        )
    else:
        stroke_expr = (
            f"(x, y) => (left: none, right: none, "
            f"top: if y == 0 {{ 0.8pt + black }} else if y == 1 {{ 0.45pt + black }} else {{ none }}, "
            f"bottom: if y == {n_rows - 1} {{ 0.8pt + black }} else {{ none }})"
        )

    cell_args: list[str] = []
    for r_i, row in enumerate(rows):
        for ci, cell in enumerate(row):
            if cell.get("covered"):
                continue
            cs = int(cell.get("colspan", 1))
            rs = int(cell.get("rowspan", 1))
            txt = str(cell.get("text", "")).strip()
            cw = sum(col_ws[ci : min(n_cols, ci + cs)])
            ch_h = sum(row_hs[r_i : min(n_rows, r_i + rs)])

            # Native vertical CJK column header stacking when cell is narrow & tall!
            n_cjk = sum(1 for c in txt if _is_cjk_ideograph(c))
            is_vert_cjk = (
                n_cjk >= 2
                and len(txt) >= 3
                and cw <= tbl_sz * 2.4
                and ch_h >= cw * 1.4
                and "$" not in txt
            )
            if is_vert_cjk:
                v_sz = round(min(tbl_sz, max(6.4, (ch_h - 4.0) / max(len(txt), 1) * 0.88)), 2)
                # Stack characters cleanly one-per-line with tight vertical rhythm
                stacked = " \\ ".join(_escape_typst_text(c) for c in txt)
                body = f"#set text(size: {v_sz}pt); #set par(leading: 0.12em); {stacked}"
            else:
                body = _format_rich_segment(txt, palette, superscript_circled=False)
                # Gently auto-fit short horizontal labels (e.g. 3-6 char row stubs) so they stay 1-line!
                if txt and "$" not in txt and len(txt) <= 8:
                    avail_w = max(4.0, cw - 2.0 * inset_x - 0.5)
                    est_w = sum(1.03 if _is_cjk_ideograph(c) else 0.56 for c in txt) * tbl_sz
                    if avail_w < est_w <= avail_w * 1.45:
                        fit_sz = round(max(6.2, tbl_sz * avail_w / est_w), 2)
                        body = f"#set text(size: {fit_sz}pt); {body}"

            is_prose_cell = len(txt) >= 18 and not is_vert_cjk
            if is_prose_cell:
                body = f"#set par(leading: 0.24em, justify: true); {body}"

            if cs > 1 or rs > 1 or is_prose_cell:
                opts = []
                if cs > 1:
                    opts.append(f"colspan: {cs}")
                if rs > 1:
                    opts.append(f"rowspan: {rs}")
                opts.append("align: left + horizon" if is_prose_cell else "align: center + horizon")
                cell_args.append(f"table.cell({', '.join(opts)})[{body}]")
            else:
                cell_args.append(f"[{body}]")

    f_ex = _font_expr(frame.font_class, palette)
    return (
        f"#place(top + left, dx: {frame.x_bp:.2f}pt, dy: {frame.y_bp:.2f}pt)[\n"
        f"  #set text(font: {f_ex}, size: {tbl_sz:.2f}pt)\n"
        f"  #table(\n"
        f"    columns: {col_spec},\n"
        f"    rows: {row_spec},\n"
        f"    align: {align_spec},\n"
        f"    inset: (x: {inset_x:.1f}pt, y: {inset_y:.1f}pt),\n"
        f"    stroke: {stroke_expr},\n"
        f"    {', '.join(cell_args)},\n"
        f"  )\n"
        f"]"
    )


def emit_book_typst(
    book_ir: RichBookIR,
    *,
    asset_staging_dir: str | Path | None = None,
) -> str:
    """Generate clean, human-readable, Frame-Anchored `book.typ` source from `RichBookIR`."""
    stage_assets = Path(asset_staging_dir).resolve() if asset_staging_dir is not None else None
    if stage_assets is not None:
        stage_assets.mkdir(parents=True, exist_ok=True)

    def _stage_asset(ap: str) -> str:
        p = Path(ap)
        if stage_assets is not None and p.is_file():
            dst = stage_assets / p.name
            if dst.resolve() != p.resolve():
                shutil.copy2(p, dst)
            return f"assets/{p.name}"
        return str(p)

    pal = book_ir.palette
    lines: list[str] = [
        "// =============================================================================",
        "// BookRecon v5 Frame-Anchored Precision Master (Typst)",
        f"// Fonts: Songti={pal.songti_family} | Heiti={pal.heiti_family} | Kaiti={pal.kaiti_family} | Math={pal.math_family}",
        "// =============================================================================",
        f'#set text(font: ("{pal.songti_family}", "{pal.latin_family}", "Songti SC"), lang: "zh", region: "cn", cjk-latin-spacing: auto)',
        f'#show math.equation: set text(font: "{pal.math_family}")',
        "#show math.equation.where(block: true): set block(above: 0pt, below: 0pt)",
        "#set math.cases(gap: 0.16em)",
        "// Pure-vector sinusoidal wavy underline helper (zero raster; baseline-aligned!)",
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

    for p_idx, page in enumerate(book_ir.pages):
        if p_idx > 0:
            lines.append("#pagebreak()")
        lines.append(f"// --- Source Page {page.page_number} ({page.width_bp:.2f}x{page.height_bp:.2f}pt) ---")
        lines.append(f"#set page(width: {page.width_bp:.2f}pt, height: {page.height_bp:.2f}pt, margin: 0pt)")
        lines.append("")

        for fr in page.frames:
            if fr.kind == "rule":
                if fr.height_bp > fr.width_bp * 2.0:
                    lines.append(
                        f"#place(top + left, dx: {fr.x_bp:.2f}pt, dy: {fr.y_bp:.2f}pt)"
                        f"[#line(start: (0pt, 0pt), end: (0pt, {fr.height_bp:.2f}pt), stroke: {fr.stroke_width_bp:.2f}pt + black)]"
                    )
                else:
                    lines.append(
                        f"#place(top + left, dx: {fr.x_bp:.2f}pt, dy: {fr.y_bp:.2f}pt)"
                        f"[#line(length: {fr.width_bp:.2f}pt, stroke: {fr.stroke_width_bp:.2f}pt + black)]"
                    )
            elif fr.kind == "figure" and fr.asset_path:
                staged = _stage_asset(fr.asset_path)
                lines.append(
                    f"#place(top + left, dx: {fr.x_bp:.2f}pt, dy: {fr.y_bp:.2f}pt)"
                    f'[#image("{staged}", width: {fr.width_bp:.2f}pt, height: {fr.height_bp:.2f}pt)]'
                )
                if fr.caption:
                    cap_txt = _escape_typst_text(fr.caption, preserve_wide_gaps=True)
                    cap_y = round(fr.y_bp + fr.height_bp + 2.5, 2)
                    lines.append(
                        f"#place(top + left, dx: {fr.x_bp - 10.0:.2f}pt, dy: {cap_y:.2f}pt)["
                        f"#block(width: {fr.width_bp + 20.0:.2f}pt)[#align(center)"
                        f"[#text(font: {_font_expr('heiti', pal)}, size: {fr.size_pt:.2f}pt)[{cap_txt}]]]]"
                    )
            elif fr.kind == "table":
                t_code = _emit_table_typst(fr, pal)
                if t_code:
                    lines.append(t_code)
            elif fr.kind == "display_math":
                typ_m, embedded_tag = latex_math_to_typst(fr.text)
                tag_str = fr.math_tag or embedded_tag
                h_align = "left" if fr.align == "left" else "center"
                if typ_m:
                    lines.append(
                        f"#place(top + left, dx: {fr.x_bp:.2f}pt, dy: {fr.y_bp:.2f}pt)["
                        f"#block(width: {fr.width_bp:.2f}pt, height: {fr.height_bp:.2f}pt)["
                        f"#align({h_align} + horizon)[#text(size: {fr.size_pt:.2f}pt)[$ {typ_m} $]]]]"
                    )
                if tag_str:
                    tag_esc = _escape_typst_text(f"({tag_str})")
                    lines.append(
                        f"#place(top + left, dx: {fr.x_bp:.2f}pt, dy: {fr.y_bp:.2f}pt)["
                        f"#block(width: {fr.width_bp:.2f}pt, height: {fr.height_bp:.2f}pt)["
                        f"#align(right + horizon)[#text(font: {_font_expr('songti', pal)}, size: {fr.size_pt:.2f}pt)[{tag_esc}]]]]"
                    )
            elif fr.kind == "grid_row" and fr.grid_cells:
                f_ex = _font_expr(fr.font_class, pal)
                for cell in fr.grid_cells:
                    c_txt = cell.text.strip()
                    if c_txt.startswith("$$") and c_txt.endswith("$$") and len(c_txt) > 4:
                        typ_m, _t = latex_math_to_typst(c_txt[2:-2].strip())
                        body_c = f"$ {typ_m} $" if typ_m else _escape_typst_text(c_txt[2:-2])
                    else:
                        body_c = _format_rich_segment(c_txt, pal)
                    lines.append(
                        f"#place(top + left, dx: {cell.x_bp:.2f}pt, dy: {fr.y_bp:.2f}pt)["
                        f"#block(width: {cell.width_bp:.2f}pt, height: {fr.height_bp:.2f}pt)["
                        f"#align(left + horizon)[#text(font: {f_ex}, size: {fr.size_pt:.2f}pt)[{body_c}]]]]"
                    )
            elif fr.kind in {"prose", "footnote", "header", "folio"}:
                f_ex = _font_expr(fr.font_class, pal)
                if fr.kind == "header":
                    f_ex = f'("{pal.header_family}", "{pal.latin_family}", "Songti SC")'
                elif fr.kind == "footnote":
                    f_ex = f'("{pal.songti_family}", "{pal.latin_family}", "Songti SC")'
                # Typst `par(leading: ...)` is gap BETWEEN line boxes; CJK book fonts have ~0.85*em line box height,
                # so `leading_pt - 0.85 * size_pt` hits the exact target baseline-to-baseline pitch on Pass 0!
                par_lead_gap = max(1.2, round(fr.leading_pt - 0.85 * fr.size_pt, 2))
                just = "true" if fr.align == "justify" else "false"
                indent_opt = (
                    f", first-line-indent: (amount: {fr.first_line_indent_bp:.2f}pt, all: true)"
                    if (fr.first_line_indent_bp > 0.5 and fr.align not in {"center", "right"})
                    else ""
                )
                track_expr = f", tracking: {fr.tracking_em:.4f}em" if abs(fr.tracking_em) >= 0.002 else ""
                if fr.kind == "footnote":
                    # Wrap EVERY footnote item in explicit `#par(...)` so single-item and multi-item
                    # footnotes alike ALWAYS render their true first-line indent in Typst 0.15!
                    fn_pars: list[str] = []
                    for p_ln in fr.text.splitlines():
                        p_s = p_ln.strip()
                        if not p_s:
                            continue
                        if p_s[0] in _CIRCLED_SET:
                            rest_fn = _format_rich_segment(p_s[1:].lstrip(" 　"), pal, superscript_circled=False)
                            item_body = f"{p_s[0]}#h(0.55em){rest_fn}"
                        else:
                            item_body = _format_rich_segment(p_s, pal, superscript_circled=False)
                        fn_pars.append(
                            f"#par(leading: {par_lead_gap:.2f}pt, spacing: {max(1.2, par_lead_gap):.2f}pt, "
                            f"justify: true{indent_opt})[{item_body}]"
                        )
                    inner_content = "".join(fn_pars)
                    lines.append(
                        f"#place(top + left, dx: {fr.x_bp:.2f}pt, dy: {fr.y_bp:.2f}pt)["
                        f"#block(width: {fr.width_bp:.2f}pt)["
                        f"#set text(font: {f_ex}, size: {fr.size_pt:.2f}pt{track_expr});"
                        f"{inner_content}]]"
                    )
                else:
                    body_str = _format_text_with_inline_styles(
                        fr.text,
                        fr.inline_styles,
                        pal,
                        preserve_wide_gaps=(
                            fr.kind in {"header"} or fr.align == "center" or fr.style_id == "table_caption"
                        ),
                        superscript_circled=(fr.kind == "prose"),
                    )
                    # Explicit `#par(...)` wrapper is REQUIRED in Typst 0.15 so single-paragraph `#block[...]`
                    # frames honor `first-line-indent` (whereas `#set par(...)` inside single-para `#block` is ignored!).
                    par_elem = f"#par(leading: {par_lead_gap:.2f}pt, justify: {just}{indent_opt})[{body_str}]"
                    if fr.align in {"center", "right"}:
                        par_elem = f"#align({fr.align})[{par_elem}]"
                    lines.append(
                        f"#place(top + left, dx: {fr.x_bp:.2f}pt, dy: {fr.y_bp:.2f}pt)["
                        f"#block(width: {fr.width_bp:.2f}pt)["
                        f"#set text(font: {f_ex}, size: {fr.size_pt:.2f}pt{track_expr});"
                        f"{par_elem}]]"
                    )
        lines.append("")

    return "\n".join(lines)


def compile_book_typst(
    typ_source: str,
    palette: BookTypstPalette,
    output_dir: str | Path,
    *,
    ppi: float = 144.0,
    typ_name: str = "book.typ",
) -> TypstCompileResult:
    """Write `book.typ`, compile in-process via Typst (~120ms/page!) to PDF + PNG, verify via pdfplumber."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    typ_path = out / typ_name
    typ_path.write_text(typ_source, encoding="utf-8")
    pdf_path = out / f"{typ_path.stem}.pdf"

    font_dirs = [d for d in palette.font_dirs if Path(d).is_dir()]
    pdf_bytes = typst.compile(str(typ_path), format="pdf", font_paths=font_dirs)
    assert isinstance(pdf_bytes, bytes)
    pdf_path.write_bytes(pdf_bytes)

    # Render PNG previews directly in-process (zero pdftoppm subprocess!)
    for old in out.glob("page-*.png"):
        old.unlink()
    png_out = typst.compile(str(typ_path), format="png", ppi=ppi, font_paths=font_dirs)
    page_images: list[str] = []
    if isinstance(png_out, bytes):
        p_img = out / "page-1.png"
        p_img.write_bytes(png_out)
        page_images.append(str(p_img))
    else:
        for idx, b_png in enumerate(png_out, start=1):
            p_img = out / f"page-{idx}.png"
            p_img.write_bytes(b_png)
            page_images.append(str(p_img))

    total_chars = 0
    total_images = 0
    with pdfplumber.open(str(pdf_path)) as pdf:
        pcount = len(pdf.pages)
        for p in pdf.pages:
            total_chars += len(p.chars)
            total_images += len(p.images)

    res = TypstCompileResult(
        typ_path=str(typ_path),
        pdf_path=str(pdf_path),
        pdf_sha256=file_hash(pdf_path),
        page_count=pcount,
        total_chars_extracted=total_chars,
        total_image_xobjects=total_images,
        page_images=page_images,
    )
    write_json(out / "typst-compile-verification.json", res.model_dump())
    return res
