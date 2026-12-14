"""In-process Typst 0.15 compiler and exact-geometry `#table` helper."""

from __future__ import annotations

import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pdfplumber
import typst
from pydantic import BaseModel, Field

from ..glyphs.atlas import _is_cjk_ideograph
from ..util import file_hash, write_json
from .math_conv import latex_math_to_typst
from .palette import BookTypstPalette, RichFrame, TypefaceClass

_CIRCLED_SET = frozenset("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳")
_RE_RICH_TOKEN = re.compile(r"\\uwave\{([^{}]+)\}|\$\$([^$]+)\$\$|\$([^$]+)\$")
_RE_CJK_PAREN = re.compile(r"\(([\u4e00-\u9fff][^()$]{0,18})\)")
MITEX_PACKAGE_SPEC = "@preview/mitex:0.2.6"


@lru_cache(maxsize=1)
def mitex_available() -> bool:
    """Return True if Typst `@preview/mitex` compiles locally (cached once; disable via `BOOKRECON_DISABLE_MITEX=1`)."""
    if os.environ.get("BOOKRECON_DISABLE_MITEX", "").strip().lower() in ("1", "true", "yes"):
        return False
    try:
        with tempfile.TemporaryDirectory() as td:
            probe = Path(td) / "mitex_probe.typ"
            probe.write_text(
                f'#import "{MITEX_PACKAGE_SPEC}": mi\n#set page(width: 80pt, height: 40pt)\n#mi(`x^2`)\n',
                encoding="utf-8",
            )
            typst.compile(str(probe))
            return True
    except Exception:  # noqa: BLE001
        return False


@lru_cache(maxsize=32)
def measure_typst_linebox_ratio(
    font_family: str,
    font_paths: tuple[str, ...] = (),
    *,
    is_cjk: bool = True,
) -> float:
    """Measure the exact Typst 0.15 zero-leading line-box height ratio (`dy / font_size`) for `font_family`.

    Replaces hardcoded font-specific constants (like `0.863` for FZShuSong) with an exact ~30ms
    cached probe against the real Typst 0.15 shaping engine, accurate across CJK & Latin fonts alike.
    """
    fallback = 0.86 if is_cjk else 0.70
    fam = (font_family or "").strip()
    if not fam:
        return fallback
    sample = "永和九年岁在癸丑\\\n永和九年岁在癸丑" if is_cjk else "Typography metric probe\\\nTypography metric probe"
    safe_fam = fam.replace("\\", "\\\\").replace('"', '\\"')
    src = (
        "#set page(width: 240pt, height: 120pt, margin: 10pt)\n"
        f'#set text(font: "{safe_fam}", size: 10pt)\n'
        "#set par(leading: 0pt, spacing: 0pt)\n"
        f"{sample}\n"
    )
    try:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "metric_probe.typ"
            pdf_p = Path(td) / "metric_probe.pdf"
            p.write_text(src, encoding="utf-8")
            valid_dirs = [fp for fp in font_paths if fp and Path(fp).exists()]
            pdf_bytes = typst.compile(str(p), font_paths=valid_dirs or None)
            pdf_p.write_bytes(pdf_bytes)
            with pdfplumber.open(pdf_p) as pdf:
                lines = pdf.pages[0].extract_text_lines() if pdf.pages else []
                if len(lines) >= 2:
                    dy = float(lines[1]["top"]) - float(lines[0]["top"])
                    ratio = dy / 10.0
                    if 0.50 <= ratio <= 1.40:
                        return round(ratio, 4)
    except Exception:  # noqa: BLE001
        return fallback
    return fallback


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


def _escape_typst_text(
    text: str,
    *,
    preserve_wide_gaps: bool = False,
    superscript_circled: bool = False,
) -> str:
    """Escape plain prose text for Typst markup while mapping explicit wide gaps cleanly."""
    if preserve_wide_gaps and "  " in text:
        parts = re.split(r" {2,}", text)
        return "#h(1em)".join(
            _escape_typst_text(p, preserve_wide_gaps=False, superscript_circled=superscript_circled)
            for p in parts
        )
    out: list[str] = []
    for ch in text:
        if ch in r"\#*_$<>@[]~`":
            out.append("\\" + ch)
        elif ch == '"':
            out.append('\\"')
        elif superscript_circled and ch in _CIRCLED_SET:
            out.append(f"#super[{ch}];")
        else:
            out.append(ch)
    res = "".join(out)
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
    superscript_circled: bool = False,
) -> str:
    """Emit Typst rich text supporting `\\uwave{...}`, inline `$...$`, and optional superscript notes."""
    parts: list[str] = []
    pos = 0
    for m in _RE_RICH_TOKEN.finditer(text):
        if m.start() > pos:
            seg = _normalize_cjk_parens(text[pos : m.start()])
            parts.append(
                _escape_typst_text(
                    seg,
                    preserve_wide_gaps=preserve_wide_gaps,
                    superscript_circled=superscript_circled,
                )
            )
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
                parts.append(f"${typ_m}$")
        pos = m.end()
    if pos < len(text):
        seg = _normalize_cjk_parens(text[pos:])
        parts.append(
            _escape_typst_text(
                seg,
                preserve_wide_gaps=preserve_wide_gaps,
                superscript_circled=superscript_circled,
            )
        )
    return "".join(parts)


def _emit_table_typst(frame: RichFrame, palette: BookTypstPalette) -> str:
    """Emit an exact-geometry native Typst `#table` honoring scanned column widths & row heights."""
    td = frame.table_data
    if td is None or not td.rows or not td.rows[0]:
        return ""
    rows = td.rows
    n_rows = len(rows)
    n_cols = len(rows[0])

    if td.col_widths_frac and len(td.col_widths_frac) == n_cols:
        col_ws = [max(8.0, round(f * frame.width_bp, 2)) for f in td.col_widths_frac]
    else:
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

    max_cell_chars = max(
        (len(str(c.get("text", "")).strip()) for row in rows for c in row if not c.get("covered")),
        default=0,
    )
    is_paragraph_table = max_cell_chars >= 36

    if td.row_heights_frac and len(td.row_heights_frac) == n_rows:
        row_hs = [max(10.0, round(f * frame.height_bp, 2)) for f in td.row_heights_frac]
    else:
        row_weights: list[float] = []
        for row in rows:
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
    aligns = (
        td.col_alignments
        if (td.col_alignments and len(td.col_alignments) == n_cols)
        else ["c"] * n_cols
    )
    align_map = {"l": "left + horizon", "c": "center + horizon", "r": "right + horizon"}
    align_spec = "(" + ", ".join(align_map.get(a, "center + horizon") for a in aligns) + ")"

    min_cw = min(col_ws)
    tbl_sz = float(
        np.clip(min(frame.size_pt, min_cw * 0.68 if n_cols >= 10 else frame.size_pt), 7.2, 9.5)
    )
    inset_x = 1.0 if n_cols >= 10 else (2.0 if n_cols >= 7 else 3.5)
    inset_y = 1.4 if n_cols >= 10 else (2.0 if is_paragraph_table else 2.4)

    if is_paragraph_table:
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
                stacked = " \\ ".join(_escape_typst_text(c) for c in txt)
                body = f"#set text(size: {v_sz}pt); #set par(leading: 0.12em); {stacked}"
            else:
                body = _format_rich_segment(txt, palette, superscript_circled=False)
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


def compile_book_typst(
    typ_source: str,
    palette: BookTypstPalette,
    output_dir: str | Path,
    *,
    ppi: float = 144.0,
    typ_name: str = "book.typ",
) -> TypstCompileResult:
    """Write `book.typ`, compile in-process via Typst to PDF + PNG, and verify via pdfplumber."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    typ_path = out / typ_name
    typ_path.write_text(typ_source, encoding="utf-8")
    pdf_path = out / f"{typ_path.stem}.pdf"

    font_dirs = [d for d in palette.font_dirs if Path(d).is_dir()]
    pdf_bytes = typst.compile(str(typ_path), format="pdf", font_paths=font_dirs)
    assert isinstance(pdf_bytes, bytes)
    pdf_path.write_bytes(pdf_bytes)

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
