"""Universal non-text element reconstructors:
  1. Tables -> PaddleOCR-VL OTSL parsing -> clean LaTeX (`full_grid` / `open_sides` / `booktabs`)
  2. Vector Diagrams -> 2x subpixel-smoothed pure-vector PDF (`evenodd` paths, ZERO raster images)
                        + optional MLLM-to-TikZ upgrade when VLM API is configured
  3. Photographs -> clean deskewed, contrast-purified raster asset (`assets/photo-*.png`)
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Literal
from urllib.request import Request, urlopen

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..fonts import file_sha256
from ..glyphs.atlas import _get_rapidocr_engine, _is_cjk_ideograph
from ..models import FontSpec
from ..native_pdf import emit_native_pdf
from ..native_text import shape_text
from .detect import NonTextRegion

_RE_OTSL_TAG = re.compile(r"(<fcel>|<ecel>|<lcel>|<ucel>|<xcel>|<nl>)")
_RE_LATEX_INLINE = re.compile(r"\\\((.+?)\\\)", re.DOTALL)


class TableCell(BaseModel):
    text: str = ""
    colspan: int = 1
    rowspan: int = 1
    covered: bool = False


class ReconstructedNonText(BaseModel):
    """Unified reconstructed representation of a non-text page block."""

    region_index: int
    kind: Literal["table", "vector_diagram", "photo"]
    bbox_bp: tuple[float, float, float, float]
    caption: str = ""
    caption_bbox_bp: tuple[float, float, float, float] | None = None
    note: str = ""
    note_bbox_bp: tuple[float, float, float, float] | None = None
    # Table payload
    table_style: Literal["full_grid", "open_sides", "booktabs"] | None = None
    table_rows: list[list[TableCell]] = Field(default_factory=list)
    table_latex: str | None = None
    col_widths_frac: list[float] | None = None
    row_heights_frac: list[float] | None = None
    col_alignments: list[str] | None = None
    # Diagram / scalar photo asset payload (publishing spec)
    asset_path: str | None = None
    tikz_code: str | None = None
    width_bp: float = 0.0
    height_bp: float = 0.0
    color_mode: Literal["vector", "gray", "rgb"] = "vector"
    frame_style: Literal["none", "framed", "full_bleed", "borderless_cutout"] = "none"
    border_stroke_bp: float = 0.0
    effective_dpi: float = 0.0


def parse_otsl_table(otsl_text: str) -> list[list[TableCell]]:
    """Parse PaddleOCR-VL OTSL table output (`<fcel>/<ecel>/<lcel>/<ucel>/<xcel>/<nl>`) into a 2D grid."""
    tokens = _RE_OTSL_TAG.split(otsl_text.strip())
    raw_rows: list[list[tuple[str, str]]] = []
    cur_row: list[tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "<nl>":
            if cur_row:
                raw_rows.append(cur_row)
                cur_row = []
            i += 1
        elif tok in {"<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>"}:
            val = ""
            if tok == "<fcel>" and i + 1 < len(tokens) and not _RE_OTSL_TAG.fullmatch(tokens[i + 1]):
                val = tokens[i + 1].strip()
                i += 2
            else:
                i += 1
            cur_row.append((tok, val))
        else:
            i += 1
    if cur_row:
        raw_rows.append(cur_row)

    if not raw_rows:
        return []

    n_cols = max(len(r) for r in raw_rows)
    n_rows = len(raw_rows)
    grid: list[list[TableCell]] = [
        [TableCell() for _ in range(n_cols)] for _ in range(n_rows)
    ]

    # Populate base values & mark covered merge tokens
    for r_idx, row in enumerate(raw_rows):
        for c_idx in range(n_cols):
            if c_idx >= len(row):
                continue
            tag, val = row[c_idx]
            if tag == "<fcel>":
                # Convert inline \(...\) to $...$
                clean = _RE_LATEX_INLINE.sub(lambda m: f"${m.group(1).strip()}$", val)
                grid[r_idx][c_idx] = TableCell(text=clean)
            elif tag == "<ecel>":
                grid[r_idx][c_idx] = TableCell(text="")
            elif tag == "<lcel>":
                grid[r_idx][c_idx] = TableCell(covered=True)
                # Extend nearest non-covered left anchor's colspan
                k = c_idx - 1
                while k >= 0 and grid[r_idx][k].covered:
                    k -= 1
                if k >= 0:
                    grid[r_idx][k].colspan += 1
            elif tag in {"<ucel>", "<xcel>"}:
                grid[r_idx][c_idx] = TableCell(covered=True)
                if tag == "<ucel>":
                    k = r_idx - 1
                    while k >= 0 and grid[k][c_idx].covered:
                        k -= 1
                    if k >= 0:
                        grid[k][c_idx].rowspan += 1

    return grid


def _escape_table_cell_tex(text: str, *, preserve_wide_gaps: bool = False) -> str:
    """Escape plain table cell text for LaTeX while preserving `$...$` inline math spans."""
    if not text:
        return ""
    if preserve_wide_gaps and "  " in text and "$" not in text:
        parts_g = re.split(r" {2,}", text)
        return r"\hspace{1\ccwd}".join(
            _escape_table_cell_tex(p, preserve_wide_gaps=False) for p in parts_g
        )
    parts: list[str] = []
    pos = 0
    for m in re.finditer(r"\$([^$]+)\$", text):
        if m.start() > pos:
            parts.append(_escape_cell_plain(text[pos : m.start()]))
        parts.append(f"${m.group(1).strip()}$")
        pos = m.end()
    if pos < len(text):
        parts.append(_escape_cell_plain(text[pos:]))
    return "".join(parts)


def _escape_cell_plain(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch == "{":
            out.append(r"\{")
        elif ch == "}":
            out.append(r"\}")
        elif ch == "$":
            out.append(r"\$")
        elif ch == "&":
            out.append(r"\&")
        elif ch == "%":
            out.append(r"\%")
        elif ch == "#":
            out.append(r"\#")
        elif ch == "_":
            out.append(r"\_")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        else:
            out.append(ch)
    return "".join(out)


def _detect_vertical_centers(bw: np.ndarray, min_len_frac: float, min_proj_frac: float) -> list[float]:
    h, _w = bw.shape
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, int(min_len_frac * h))))
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kern)
    col_proj = v_lines.sum(axis=0)
    xs = np.where(col_proj >= min_proj_frac * h)[0]
    if len(xs) == 0:
        return []
    centers: list[float] = []
    cur = [int(xs[0])]
    for x in xs[1:]:
        if int(x) <= cur[-1] + 4:
            cur.append(int(x))
        else:
            centers.append(float(np.mean(cur)))
            cur = [int(x)]
    centers.append(float(np.mean(cur)))
    return centers


def _estimate_table_col_geometry(
    table_gray: np.ndarray,
    n_cols: int,
) -> tuple[list[float] | None, list[str] | None]:
    """Estimate proportional table column widths AND per-column alignment (`l`/`c`/`r`) from pixels.

    Handles both simple tables and wide 10-20 column multi-level-header tables (where sub-column
    dividers only span the data zone and outer columns can be as narrow as ~3% of table width).
    """
    if n_cols < 2 or table_gray.size == 0:
        return None, None
    h, w = table_gray.shape
    if h < 20 or w < 40:
        return None, None
    paper = float(np.percentile(table_gray, 92))
    bw = (table_gray < paper - 35.0).astype(np.uint8)

    # Adaptive outer-border margin so 15-20 col tables never drop their 1st/last internal divider!
    edge_m = min(0.055, 0.42 / max(n_cols, 2)) * w
    centers: list[float] = []
    inner: list[float] = []
    # Try progressively more inclusive vertical divider detection (full-height -> multi-header -> lower data zone)
    for sub_bw, len_f, proj_f in (
        (bw, 0.40, 0.32),
        (bw, 0.22, 0.20),
        (bw[int(0.40 * h) :, :], 0.35, 0.30),
    ):
        cand_c = _detect_vertical_centers(sub_bw, len_f, proj_f)
        cand_in = [c for c in cand_c if edge_m < c < (w - edge_m)]
        if len(cand_in) == n_cols - 1:
            centers = cand_c
            inner = cand_in
            break
    if len(inner) != n_cols - 1:
        return None, None

    left_b = min((c for c in centers if c <= edge_m), default=0.0)
    right_b = max((c for c in centers if c >= w - edge_m), default=float(w))
    edges = [left_b, *inner, right_b]
    widths = [max(1.0, edges[i + 1] - edges[i]) for i in range(n_cols)]
    tot = sum(widths)
    min_f = min(0.08, 0.35 / max(n_cols, 2))
    fracs = [float(np.clip(wi / tot, min_f, 0.70)) for wi in widths]
    s_f = sum(fracs)
    norm_widths = [round(f / s_f, 4) for f in fracs]

    # Infer per-column horizontal alignment (`l` / `c` / `r`) from non-rule ink bands inside each column
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, int(0.24 * h))))
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kern)
    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, int(0.30 * w)), 1))
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kern)
    bw_clean = bw.copy()
    bw_clean[cv2.dilate(h_lines, np.ones((3, 3), np.uint8)) > 0] = 0
    bw_clean[cv2.dilate(v_lines, np.ones((3, 3), np.uint8)) > 0] = 0

    # Find horizontal data bands (non-empty row runs)
    row_has_ink = bw_clean.sum(axis=1) >= 4
    row_bands: list[tuple[int, int]] = []
    in_band = False
    b_start = 0
    for r_i, val in enumerate(row_has_ink):
        if val and not in_band:
            b_start = r_i
            in_band = True
        elif not val and in_band:
            if r_i - b_start >= 5:
                row_bands.append((b_start, r_i))
            in_band = False
    if in_band and (h - b_start) >= 5:
        row_bands.append((b_start, h))

    # Skip first band (header row, which is usually centered even for left/right data columns)
    data_bands = row_bands[1:] if len(row_bands) >= 3 else row_bands
    col_aligns: list[str] = []
    for ci in range(n_cols):
        ex0 = round(edges[ci]) + 3
        ex1 = round(edges[ci + 1]) - 3
        cw = max(ex1 - ex0, 1)
        lg_fracs: list[float] = []
        rg_fracs: list[float] = []
        for by0, by1 in data_bands:
            sub = bw_clean[by0:by1, ex0:ex1]
            cols_on = np.where(sub.sum(axis=0) > 0)[0]
            if len(cols_on) < 2:
                continue
            ix0, ix1 = int(cols_on[0]), int(cols_on[-1])
            span_f = (ix1 - ix0 + 1) / float(cw)
            # Only non-full-width cells carry alignment signal!
            if 0.05 <= span_f <= 0.72:
                lg_fracs.append(ix0 / float(cw))
                rg_fracs.append((cw - 1 - ix1) / float(cw))
        if len(lg_fracs) >= 2:
            med_lg = float(np.median(lg_fracs))
            med_rg = float(np.median(rg_fracs))
            if med_lg <= 0.16 and med_rg >= 0.28:
                col_aligns.append("l")
            elif med_rg <= 0.16 and med_lg >= 0.28:
                col_aligns.append("r")
            else:
                col_aligns.append("c")
        else:
            col_aligns.append("c")

    return norm_widths, col_aligns


def _estimate_table_row_heights(
    table_gray: np.ndarray,
    n_rows: int,
) -> list[float] | None:
    """Estimate proportional table row heights directly from horizontal rules in the table crop."""
    if n_rows < 2 or table_gray.size == 0:
        return None
    h, w = table_gray.shape
    if h < 20 or w < 40:
        return None
    paper = float(np.percentile(table_gray, 92))
    bw = (table_gray < paper - 35.0).astype(np.uint8)
    for k_frac, p_frac in ((0.28, 0.24), (0.14, 0.14)):
        h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(16, int(k_frac * w)), 1))
        h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kern)
        row_proj = h_lines.sum(axis=1)
        ys = np.where(row_proj >= p_frac * w)[0]
        if len(ys) == 0:
            continue
        centers: list[float] = []
        cur = [int(ys[0])]
        for y in ys[1:]:
            if int(y) <= cur[-1] + 4:
                cur.append(int(y))
            else:
                centers.append(float(np.mean(cur)))
                cur = [int(y)]
        centers.append(float(np.mean(cur)))
        if len(centers) == n_rows + 1:
            hs = [max(2.0, centers[i + 1] - centers[i]) for i in range(n_rows)]
            tot = sum(hs)
            return [round(hi / tot, 4) for hi in hs]
    return None


def _estimate_table_col_widths(
    table_gray: np.ndarray,
    n_cols: int,
) -> list[float] | None:
    """Estimate proportional table column widths from vertical dividers in the table crop."""
    widths, _aligns = _estimate_table_col_geometry(table_gray, n_cols)
    return widths


def render_table_latex(
    grid: list[list[TableCell]],
    table_style: Literal["full_grid", "open_sides", "booktabs"] = "booktabs",
    *,
    caption: str = "",
    note: str = "",
    width_frac: float = 0.96,
    col_widths: list[float] | None = None,
    col_alignments: list[str] | None = None,
) -> str:
    """Emit clean, globally styled LaTeX tabular code matching the book's detected table style."""
    if not grid or not grid[0]:
        return ""
    n_cols = len(grid[0])

    aligns = (
        [a if a in {"l", "c", "r"} else "c" for a in col_alignments]
        if (col_alignments is not None and len(col_alignments) == n_cols)
        else ["c"] * n_cols
    )
    align_tex_cmd = {"l": r"\raggedright", "c": r"\centering", "r": r"\raggedleft"}
    align_col_tok = {"l": "L", "c": "Y", "r": "R"}

    # For wide multi-column tables (n_cols >= 8), estimate content-aware column weights when
    # measured dividers are missing or under-allocate a wide text-label column (e.g. col 0).
    eff_widths = list(col_widths) if (col_widths is not None and len(col_widths) == n_cols) else None
    if n_cols >= 8:
        col_lens: list[float] = []
        for c_i in range(n_cols):
            lens = [
                sum(1.6 if _is_cjk_ideograph(ch) else 1.0 for ch in row[c_i].text)
                for row in grid
                if c_i < len(row) and not row[c_i].covered and row[c_i].colspan == 1 and row[c_i].rowspan == 1
            ]
            col_lens.append(max(2.0, min(14.0, float(max(lens)) if lens else 2.5)))
        if eff_widths is None:
            tot_l = sum(col_lens)
            eff_widths = [cl / tot_l for cl in col_lens]
        else:
            # Blend 50/50 with content width whenever a column has >= 2x longer text than median
            med_l = float(np.median(col_lens))
            if max(col_lens) >= 2.0 * max(med_l, 1.0):
                tot_l = sum(col_lens)
                c_fracs = [cl / tot_l for cl in col_lens]
                eff_widths = [0.5 * a + 0.5 * b for a, b in zip(eff_widths, c_fracs, strict=True)]

    use_prop = (
        eff_widths is not None
        and len(eff_widths) == n_cols
        and min(eff_widths) > 0
        and (max(eff_widths) / min(eff_widths) >= 1.22)
    )
    if use_prop and eff_widths is not None:
        # In tabularx, sum of \hsize multipliers MUST equal n_cols
        tot_w = sum(eff_widths)
        mults = [round((cw / tot_w) * n_cols, 3) for cw in eff_widths]
        # Absorb rounding drift on widest column so sum == n_cols exactly
        drift = round(n_cols - sum(mults), 3)
        widest = max(range(n_cols), key=lambda i: mults[i])
        mults[widest] = round(mults[widest] + drift, 3)
        col_tokens = [
            rf">{{{align_tex_cmd[aligns[i]]}\arraybackslash\hsize={m:.3f}\hsize}}X"
            for i, m in enumerate(mults)
        ]
    else:
        col_tokens = [align_col_tok[a] for a in aligns]

    if table_style == "full_grid":
        col_spec = "|" + "|".join(col_tokens) + "|"
    elif table_style == "open_sides":
        col_spec = "|".join(col_tokens)
    else:
        col_spec = " ".join(col_tokens)

    # Dynamically tighten \tabcolsep & font density for wide multi-column tables so 10–20 column
    # statistical tables fit cleanly without wrapping short labels into tall vertical towers!
    density_tex = ""
    if n_cols >= 12:
        density_tex = (
            r"\setlength{\tabcolsep}{1.2bp}\renewcommand{\arraystretch}{1.12}"
            r"\fontsize{6.8bp}{8.2bp}\selectfont"
        )
    elif n_cols >= 8:
        density_tex = (
            r"\setlength{\tabcolsep}{2.2bp}\renewcommand{\arraystretch}{1.18}"
            r"\fontsize{7.8bp}{9.5bp}\selectfont"
        )
    elif n_cols >= 6:
        density_tex = r"\setlength{\tabcolsep}{3.5bp}"

    tex_lines: list[str] = [
        r"\par\vspace{4bp}",
        r"{\centering\BookTableStyle",
    ]
    if caption:
        tex_lines.append(
            rf"\BookTableCaption{{{_escape_table_cell_tex(caption, preserve_wide_gaps=True)}}}"
        )
    if density_tex:
        tex_lines.append(density_tex)
    tex_lines.append(rf"\begin{{tabularx}}{{{width_frac:.2f}\textwidth}}{{{col_spec}}}")

    if table_style == "full_grid":
        tex_lines.append(r"\hline")
    else:
        tex_lines.append(r"\toprule")

    # Precompute extra bottom row padding when narrow-column `\multirow{r}{=}` vertical headers
    # contain more characters than `r` normal single-line rows can vertically hold (prevents overlap!).
    row_extra_pt: dict[int, float] = {}
    if n_cols >= 10:
        for r_i, row in enumerate(grid):
            for cell in row:
                if not cell.covered and cell.rowspan > 1 and cell.colspan == 1 and len(cell.text) >= 3:
                    end_r = min(len(grid) - 1, r_i + cell.rowspan - 1)
                    # Estimate needed vertical span (~8.0bp per stacked CJK char in compact 6.8bp table font)
                    need_bp = len(cell.text) * 8.0
                    avail_bp = cell.rowspan * 11.0
                    if need_bp > avail_bp:
                        row_extra_pt[end_r] = max(row_extra_pt.get(end_r, 0.0), round(need_bp - avail_bp, 1))

    for r_idx, row in enumerate(grid):
        cells_tex: list[str] = []
        c_idx = 0
        while c_idx < n_cols:
            cell = row[c_idx]
            if cell.covered:
                # Covered by rowspan above -> emit empty placeholder; covered by colspan -> already skipped
                cells_tex.append("")
                c_idx += 1
                continue
            txt = _escape_table_cell_tex(cell.text)
            if cell.rowspan > 1:
                # Use `=` width spec so multirow text inherits the exact tabularx column width
                # and wraps cleanly inside narrow columns instead of colliding across neighbors!
                mw_w = "*" if cell.colspan > 1 else "="
                mw_body = rf"\centering {txt}" if (mw_w == "=" and txt) else txt
                txt = rf"\multirow{{{cell.rowspan}}}{{{mw_w}}}{{{mw_body}}}"
            if cell.colspan > 1:
                align_mc = "|c|" if table_style == "full_grid" else "c"
                txt = rf"\multicolumn{{{cell.colspan}}}{{{align_mc}}}{{{txt}}}"
                cells_tex.append(txt)
                c_idx += cell.colspan
            else:
                cells_tex.append(txt)
                c_idx += 1

        extra_gap = row_extra_pt.get(r_idx, 0.0)
        row_end = rf" \\[{extra_gap:.1f}bp]" if extra_gap > 0.0 else r" \\"
        row_str = " & ".join(cells_tex) + row_end
        tex_lines.append(row_str)

        is_last = r_idx == len(grid) - 1
        if is_last:
            tex_lines.append(r"\hline" if table_style == "full_grid" else r"\bottomrule")
        elif r_idx == 0:
            if table_style in {"full_grid", "open_sides"}:
                tex_lines.append(r"\hline")
            else:
                tex_lines.append(r"\midrule")
        elif table_style in {"full_grid", "open_sides"}:
            tex_lines.append(r"\hline")

    tex_lines.append(r"\end{tabularx}\par}")
    if note:
        tex_lines.append(rf"\BookTableNote{{{_escape_table_cell_tex(note)}}}")
    else:
        tex_lines.append(r"\vspace{4bp}")
    return "\n".join(tex_lines)


def reconstruct_table(
    work_gray: np.ndarray,
    region: NonTextRegion,
    scale_pt_per_px: float,
    vl_runner: Any,
    *,
    caption: str = "",
    caption_bbox_bp: tuple[float, float, float, float] | None = None,
    note: str = "",
    note_bbox_bp: tuple[float, float, float, float] | None = None,
) -> ReconstructedNonText:
    """Reconstruct a detected table region into structured cells and zero-raster LaTeX."""
    h, w = work_gray.shape
    x0, y0, x1, y1 = region.bbox_px
    pad = 12
    cx0, cy0 = max(0, int(x0) - pad), max(0, int(y0) - pad)
    cx1, cy1 = min(w, int(x1) + pad), min(h, int(y1) + pad)
    crop = Image.fromarray(work_gray[cy0:cy1, cx0:cx1])

    grid: list[list[TableCell]] = []
    if vl_runner is not None:
        try:
            resp = vl_runner.read(crop, "Table Recognition:", max_new_tokens=768)
            grid = parse_otsl_table(str(resp.get("text", "")))
        except (OSError, RuntimeError, ValueError):
            grid = []

    t_style = region.table_style or "booktabs"
    table_crop = work_gray[cy0:cy1, cx0:cx1]
    col_widths, col_aligns = (
        _estimate_table_col_geometry(table_crop, len(grid[0]))
        if (grid and grid[0])
        else (None, None)
    )
    row_heights = _estimate_table_row_heights(table_crop, len(grid)) if grid else None
    latex_str = (
        render_table_latex(
            grid,
            t_style,
            caption=caption,
            note=note,
            col_widths=col_widths,
            col_alignments=col_aligns,
        )
        if grid
        else None
    )
    bbox_bp = (
        round(x0 * scale_pt_per_px, 2),
        round(y0 * scale_pt_per_px, 2),
        round(x1 * scale_pt_per_px, 2),
        round(y1 * scale_pt_per_px, 2),
    )
    return ReconstructedNonText(
        region_index=region.region_index,
        kind="table",
        bbox_bp=bbox_bp,
        caption=caption,
        caption_bbox_bp=caption_bbox_bp,
        note=note,
        note_bbox_bp=note_bbox_bp,
        table_style=t_style,
        table_rows=grid,
        table_latex=latex_str,
        col_widths_frac=col_widths,
        row_heights_frac=row_heights,
        col_alignments=col_aligns,
        width_bp=round((x1 - x0) * scale_pt_per_px, 2),
        height_bp=round((y1 - y0) * scale_pt_per_px, 2),
    )


def query_mllm_diagram_tikz(
    crop_path: Path,
    vlm_config: VLMConfig,
) -> str | None:
    """Optional MLLM hook: translate a clean mathematical/structural diagram into editable TikZ code."""
    api_key = os.environ.get(vlm_config.api_key_env, "")
    if not vlm_config.base_url or not vlm_config.model or not api_key or not crop_path.is_file():
        return None
    prompt = (
        "Convert this scanned textbook diagram into clean, self-contained LaTeX TikZ code "
        "(\\begin{tikzpicture}...\\end{tikzpicture}) preserving all axes, curves, boxes, arrows, "
        "open/filled circles, and labels accurately. Output ONLY the tikzpicture environment."
    )
    b64 = base64.b64encode(crop_path.read_bytes()).decode("ascii")
    payload = {
        "model": vlm_config.model,
        "thinking": {"type": vlm_config.thinking_mode or "disabled"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 1500,
    }
    url = vlm_config.base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=getattr(vlm_config, "timeout", 120)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw = str(data["choices"][0]["message"]["content"]).strip()
        raw = re.sub(r"^```(?:latex|tex)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
        if r"\begin{tikzpicture}" in raw and r"\end{tikzpicture}" in raw:
            return raw
    except (OSError, ValueError, KeyError, IndexError):
        return None
    return None


def _extract_diagram_text_labels(
    roi: np.ndarray,
) -> list[dict[str, Any]]:
    """Detect high-confidence embedded text labels inside a diagram crop via PP-OCRv6."""
    rh, rw = roi.shape[:2]
    if rh < 24 or rw < 24:
        return []
    try:
        engine = _get_rapidocr_engine()
        res = engine(cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR))
    except (OSError, RuntimeError, ValueError):
        return []
    if res is None or res.boxes is None or res.txts is None or res.scores is None:
        return []

    out: list[dict[str, Any]] = []
    for box, txt, sc in zip(res.boxes, res.txts, res.scores, strict=False):
        s_txt = str(txt).strip()
        conf = float(sc)
        if not s_txt or conf < 0.85:
            continue
        # Separate multi-character CJK labels (e.g. flowchart boxes) OR clean multi-character
        # detached ASCII/math labels (e.g. `y=|x|`, `y=f(x)`); single-char axis ticks stay traced
        # so axes/curves are never accidentally clipped.
        n_cjk = sum(1 for c in s_txt if _is_cjk_ideograph(c))
        is_clean_ascii_label = (
            n_cjk == 0
            and conf >= 0.90
            and 3 <= len(s_txt) <= 18
            and any(c.isalpha() for c in s_txt)
            and all(c.isascii() and (c.isalnum() or c in "=()[]|+-,./_") for c in s_txt)
        )
        if n_cjk < 2 and not is_clean_ascii_label:
            continue
        pts = np.asarray(box, dtype=np.float32)
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        bw, bh = x1 - x0, y1 - y0
        if bw < 8 or bh < 8 or bw > 0.92 * rw or bh > 0.92 * rh:
            continue
        out.append(
            {
                "text": s_txt,
                "conf": conf,
                "bbox": (x0, y0, x1, y1),
                "vertical": bh > 1.75 * bw and len(s_txt) >= 3 and n_cjk >= 2,
                "require_strict_detached": is_clean_ascii_label,
            }
        )
    return out


def _build_diagram_text_items(
    labels: list[dict[str, Any]],
    scale_pt_per_px: float,
    font_spec: FontSpec,
) -> list[dict[str, Any]]:
    """Place separated diagram labels as real selectable embedded OpenType vector glyphs."""
    items: list[dict[str, Any]] = []
    for idx, lb in enumerate(labels):
        txt = str(lb["text"])
        x0, y0, x1, y1 = lb["bbox"]
        bx0, by0, bx1, by1 = (v * scale_pt_per_px for v in (x0, y0, x1, y1))
        bw_bp, bh_bp = max(bx1 - bx0, 4.0), max(by1 - by0, 4.0)
        cx_bp = 0.5 * (bx0 + bx1)
        cy_bp = 0.5 * (by0 + by1)

        if lb["vertical"]:
            n_ch = max(len(txt), 1)
            font_sz = float(np.clip(min(bw_bp * 0.92, (bh_bp / n_ch) * 0.92), 5.5, 14.0))
            step_y = bh_bp / n_ch
            glyph_dicts: list[dict[str, Any]] = []
            for k, ch in enumerate(txt):
                try:
                    sp = shape_text(ch, font_spec, font_sz)
                except (OSError, RuntimeError, ValueError) as exc:
                    logging.getLogger(__name__).debug("Skipping vertical diagram glyph %r: %s", ch, exc)
                    continue
                if not sp.glyphs:
                    continue
                g = sp.glyphs[0]
                gx = cx_bp - 0.5 * sp.x_advance + g.x_offset
                gy = by0 + (k + 0.80) * step_y - g.y_offset
                glyph_dicts.append({"glyph_id": g.glyph_id, "unicode": g.unicode, "x": gx, "y": gy})
            if glyph_dicts:
                items.append(
                    {
                        "type": "glyphs",
                        "font_id": font_spec.id,
                        "size": round(font_sz, 3),
                        "color": "000000",
                        "glyphs": glyph_dicts,
                        "layer": 1,
                        "owner_id": f"diagram-label-{idx}",
                        "_label_idx": idx,
                    }
                )
        else:
            n_ch = max(len(txt), 1)
            # Fit font size cleanly inside detected text box
            font_sz = float(np.clip(min(bh_bp * 0.88, (bw_bp / n_ch) * 1.05), 5.5, 14.0))
            try:
                sp = shape_text(txt, font_spec, font_sz)
            except (OSError, RuntimeError, ValueError) as exc:
                logging.getLogger(__name__).debug("Skipping horizontal diagram label %r: %s", txt, exc)
                continue
            if not sp.glyphs:
                continue
            # Shrink proportionally if shaped width exceeds box width by > 6%
            if sp.x_advance > bw_bp * 1.06 and sp.x_advance > 1e-3:
                font_sz = max(5.0, font_sz * (bw_bp * 1.02 / sp.x_advance))
                sp = shape_text(txt, font_spec, font_sz)
            cur_x = cx_bp - 0.5 * sp.x_advance
            base_y = cy_bp + 0.34 * font_sz
            glyph_dicts = []
            for g in sp.glyphs:
                glyph_dicts.append(
                    {
                        "glyph_id": g.glyph_id,
                        "unicode": g.unicode,
                        "x": round(cur_x + g.x_offset, 3),
                        "y": round(base_y - g.y_offset, 3),
                    }
                )
                cur_x += g.x_advance
            items.append(
                {
                    "type": "glyphs",
                    "font_id": font_spec.id,
                    "size": round(font_sz, 3),
                    "color": "000000",
                    "glyphs": glyph_dicts,
                    "layer": 1,
                    "owner_id": f"diagram-label-{idx}",
                    "_label_idx": idx,
                }
            )
    return items


_RE_STANDALONE_FIG_CAPTION = re.compile(
    r"^\s*[\(（]?\s*(?:图\s*[\d一二三四五六七八九十]+(?:[\-—–.\s·]\d+)*"
    r"|Fig(?:ure)?\.?\s*\d+(?:[.\-]\d+)*|Diagram\s*\d+|Chart\s*\d+)",
    re.IGNORECASE,
)


def _strip_detached_bottom_caption(
    roi: np.ndarray,
    dens: np.ndarray,
    *,
    caption_hint: str = "",
    caption_y0_rel_px: float | None = None,
) -> tuple[np.ndarray, np.ndarray, str, int]:
    """Detach and trim a standalone bottom figure caption (`图 N-M` / `Fig. ...`) before vector contour tracing.

    Prevents ghost raster-traced caption ink from remaining baked into pure-vector figure PDFs when
    PP-DocLayout's figure bbox absorbs the caption line below the diagram.
    """
    rh, rw = roi.shape[:2]
    if rh < 70 or rw < 70:
        return roi, dens, "", 0

    # Fast exact geometry trim if an external `caption_bbox_bp` already overlaps the bottom 32% of this crop
    if caption_y0_rel_px is not None and (0.62 * rh) <= caption_y0_rel_px <= (rh - 8):
        cut_y = max(int(0.55 * rh), int(caption_y0_rel_px) - 3)
        return roi[:cut_y, :], dens[:cut_y, :], caption_hint.strip(), rh - cut_y

    # Otherwise detect a whitespace-separated single-line ink band in the bottom 35% of `roi`
    row_has_ink = (dens > 0.30).sum(axis=1) >= max(2, int(0.008 * rw))
    active = np.where(row_has_ink)[0]
    if len(active) < 8:
        return roi, dens, "", 0

    b1 = int(active[-1]) + 1
    b0 = b1 - 1
    blank_run = 0
    for r_i in range(b1 - 1, -1, -1):
        if row_has_ink[r_i]:
            b0 = r_i
            blank_run = 0
        else:
            blank_run += 1
            if blank_run >= 2:
                break

    band_h = b1 - b0
    if b0 < int(0.65 * rh) or band_h < 6 or band_h > max(36, int(0.22 * rh)):
        return roi, dens, "", 0

    # Find lowest active diagram row strictly above `b0`
    above_active = active[active < b0]
    if len(above_active) == 0:
        return roi, dens, "", 0
    gap_top = int(above_active[-1])
    gap_h = b0 - gap_top
    if gap_h < 2 or gap_top < int(0.35 * rh):
        return roi, dens, "", 0

    # Verify via RapidOCR that the detached bottom strip is genuinely a figure caption (never an axis label!)
    # Surround with clean white border so PP-OCR detector never misses tight single-line text!
    strip = roi[max(0, b0 - 3) : min(rh, b1 + 3), :]
    sh_s, sw_s = strip.shape[:2]
    if sh_s < 6 or sw_s < 16:
        return roi, dens, "", 0
    up_s = 2.0 if sh_s < 45 else 1.2
    up_img = cv2.resize(strip, (round(sw_s * up_s), round(sh_s * up_s)), interpolation=cv2.INTER_CUBIC)
    up_img = cv2.copyMakeBorder(up_img, 18, 18, 24, 24, cv2.BORDER_CONSTANT, value=255)
    bgr = cv2.cvtColor(up_img, cv2.COLOR_GRAY2BGR)
    txts: list[str] = []
    try:
        eng = _get_rapidocr_engine()
        res = eng(bgr)
        if res is not None and getattr(res, "txts", None):
            txts = [str(t).strip() for t in res.txts if str(t).strip()]
        elif isinstance(res, tuple) and res[0]:
            txts = [str(item[1]).strip() for item in res[0] if len(item) >= 2 and str(item[1]).strip()]
    except Exception:  # noqa: BLE001
        return roi, dens, "", 0

    joined = " ".join(txts).strip()
    if not joined:
        return roi, dens, "", 0

    is_caption = bool(_RE_STANDALONE_FIG_CAPTION.match(joined))
    if not is_caption and caption_hint.strip():
        # Match numeric figure tag (e.g. `N-M`) if OCR dropped the leading label on tiny font
        hint_nums = re.findall(r"\d+(?:[\-—–.]\d+)+", caption_hint)
        if hint_nums and any(hn in joined.replace(" ", "") for hn in hint_nums):
            is_caption = True

    if not is_caption:
        return roi, dens, "", 0

    cut_y = min(b0 - 2, gap_top + max(4, gap_h // 3))
    cut_y = max(int(0.40 * rh), min(rh - 4, cut_y))
    return roi[:cut_y, :], dens[:cut_y, :], joined, rh - cut_y


def reconstruct_vector_diagram(
    work_gray: np.ndarray,
    region: NonTextRegion,
    scale_pt_per_px: float,
    output_pdf_path: str | Path,
    *,
    caption: str = "",
    caption_bbox_bp: tuple[float, float, float, float] | None = None,
    vlm_config: VLMConfig | None = None,
    cjk_font_path: str | None = None,
    cjk_font_face_index: int = 0,
    separate_text: bool = True,
) -> ReconstructedNonText:
    """Vectorize a bimodal scanned line diagram into a 100% zero-raster pure-vector PDF.

    When `separate_text=True` and embedded CJK labels are detected (e.g. flowchart boxes), performs
    connected-component-safe text erasure BEFORE contour tracing (preserving enclosing frames/axes)
    and overlays the labels back as crisp, selectable embedded OpenType vector glyphs!
    Automatically detaches and strips standalone bottom caption ink (`图 N-M` / `Fig. ...`) so the
    typeset caption never duplicates traced caption outlines inside the figure PDF.
    """
    h, w = work_gray.shape
    x0, y0, x1, y1 = region.bbox_px
    # Normalize all pixel kernels and area thresholds to physical scale (reference = 144 DPI = 2.0 px/pt)
    px_per_pt = 1.0 / max(float(scale_pt_per_px), 1e-4)
    scale_ratio = max(0.35, min(4.0, px_per_pt / 2.0))

    def _odd_k(k_ref: int, min_k: int = 3) -> int:
        v = max(min_k, round(k_ref * scale_ratio))
        return v if v % 2 == 1 else v + 1

    pad = max(3, round(8 * scale_ratio))
    cx0, cy0 = max(0, int(x0) - pad), max(0, int(y0) - pad)
    cx1, cy1 = min(w, int(x1) + pad), min(h, int(y1) + pad)

    # Ink-boundary-safe auto-expansion: if PP-DocLayout clipped through an axis label (e.g. `O, a, b, x`)
    # or arrowhead right on the crop border, expand up to ~8% (<=22pt) until clean whitespace rows/cols!
    init_roi = work_gray[cy0:cy1, cx0:cx1]
    if init_roi.size > 0:
        paper_est = float(np.percentile(init_roi, 95))
        ink_thresh = max(60.0, paper_est - 32.0)
        max_exp = min(
            max(14, round(44 * scale_ratio)),
            max(max(10, round(20 * scale_ratio)), int(0.09 * max(cy1 - cy0, cx1 - cx0))),
        )

        # Expand bottom if bottom 2 rows still carry active ink (rescues clipped x-axis tick labels without crossing into captions!)
        if cy1 < h and int((work_gray[max(cy0, cy1 - 2) : cy1, cx0:cx1] < ink_thresh).sum()) >= 3:
            blank_run = 0
            for _ in range(max_exp):
                if cy1 >= h:
                    break
                if int((work_gray[cy1, cx0:cx1] < ink_thresh).sum()) >= 2:
                    cy1 += 1
                    blank_run = 0
                else:
                    blank_run += 1
                    cy1 += 1
                    if blank_run >= 2:
                        break
        # Expand right if right 2 cols carry active ink (rescues clipped x-axis arrow/label!)
        if cx1 < w and int((work_gray[cy0:cy1, max(cx0, cx1 - 2) : cx1] < ink_thresh).sum()) >= 3:
            blank_run = 0
            for _ in range(max_exp):
                if cx1 >= w:
                    break
                if int((work_gray[cy0:cy1, cx1] < ink_thresh).sum()) >= 2:
                    cx1 += 1
                    blank_run = 0
                else:
                    blank_run += 1
                    cx1 += 1
                    if blank_run >= 4:
                        break
        # Expand left/top gently if clipped
        if cx0 > 0 and int((work_gray[cy0:cy1, cx0 : min(cx1, cx0 + 2)] < ink_thresh).sum()) >= 3:
            blank_run = 0
            for _ in range(max_exp // 2):
                if cx0 <= 0:
                    break
                if int((work_gray[cy0:cy1, cx0 - 1] < ink_thresh).sum()) >= 2:
                    cx0 -= 1
                    blank_run = 0
                else:
                    blank_run += 1
                    cx0 -= 1
                    if blank_run >= 4:
                        break
        if cy0 > 0 and int((work_gray[cy0 : min(cy1, cy0 + 2), cx0:cx1] < ink_thresh).sum()) >= 3:
            blank_run = 0
            for _ in range(max_exp // 2):
                if cy0 <= 0:
                    break
                if int((work_gray[cy0 - 1, cx0:cx1] < ink_thresh).sum()) >= 2:
                    cy0 -= 1
                    blank_run = 0
                else:
                    blank_run += 1
                    cy0 -= 1
                    if blank_run >= 4:
                        break
        x0, y0, x1, y1 = float(cx0), float(cy0), float(cx1), float(cy1)

    roi = work_gray[cy0:cy1, cx0:cx1]
    rh, rw = roi.shape

    # Normalize to clean [0, 1] ink density (removes yellow/gray scanned paper background completely)
    paper = float(np.percentile(roi, 95))
    ink = float(np.percentile(roi, 2))
    span = max(paper - ink, 35.0)
    dens = np.clip((paper - roi.astype(np.float32)) / span, 0.0, 1.0)

    # Strip any detached bottom figure caption (`图 N-M`, `Fig. N.M`) BEFORE contour tracing!
    cap_y0_rel_px: float | None = None
    if caption_bbox_bp is not None and scale_pt_per_px > 0:
        cap_y0_rel_px = (float(caption_bbox_bp[1]) / scale_pt_per_px) - float(cy0)
    roi, dens, stripped_cap, trimmed_px = _strip_detached_bottom_caption(
        roi,
        dens,
        caption_hint=caption,
        caption_y0_rel_px=cap_y0_rel_px,
    )
    if trimmed_px > 0:
        rh, rw = roi.shape
        y1 = max(y0 + 10.0, y1 - float(trimmed_px))
        if not caption.strip() and stripped_cap:
            caption = stripped_cap

    # 2x smooth upscale -> detect light-gray halftone shaded fills (e.g. shaded areas under math curves!)
    up_scale = 2
    dens_up = cv2.resize(dens, (rw * up_scale, rh * up_scale), interpolation=cv2.INTER_CUBIC)
    dens_up = cv2.GaussianBlur(dens_up, (0, 0), sigmaX=0.55)

    # Check if this diagram contains smooth mid-gray shaded fills (halftone regions with density ~0.18..0.52)
    # Use a physical ~2.5pt erosion on the mid-gray mask to distinguish genuine interior shaded fills
    # from thin low-contrast diagonal watermark text strokes across any DPI!
    k_er = _odd_k(5, min_k=3)
    dens_blur = cv2.GaussianBlur(dens, (k_er, k_er), 0)
    raw_gray_mask = ((dens_blur > 0.16) & (dens_blur < 0.52) & (dens < 0.65)).astype(np.uint8)
    smooth_gray_frac = float(raw_gray_mask.mean())
    eroded_gray_frac = float(
        cv2.erode(raw_gray_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er))).mean()
    )
    gray_commands: list[list[Any]] = []
    if smooth_gray_frac >= 0.055 and eroded_gray_frac >= 0.022:
        # Build clean smooth gray polygon fill mask (layer 0) and raise black line-art threshold above halftone dots!
        k_up_bl = _odd_k(9, min_k=5)
        k_up_mo = _odd_k(7, min_k=3)
        bl_up = cv2.GaussianBlur(dens_up, (k_up_bl, k_up_bl), 0)
        gray_mask = ((bl_up >= 0.17) & (dens_up < 0.62)).astype(np.uint8) * 255
        gray_mask = cv2.morphologyEx(
            gray_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_up_mo, k_up_mo))
        )
        gray_mask = cv2.morphologyEx(
            gray_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_up_mo, k_up_mo))
        )
        g_cnts, _ = cv2.findContours(gray_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        pt_per_up_g = scale_pt_per_px / up_scale
        min_gray_area = max(30.0, 120.0 * (scale_ratio**2))
        eps_gray = max(0.6, 1.2 * scale_ratio)
        for gcnt in g_cnts:
            if len(gcnt) < 3 or cv2.contourArea(gcnt) < min_gray_area:
                continue
            gapprox = cv2.approxPolyDP(gcnt, epsilon=eps_gray, closed=True)
            gpts = gapprox.reshape(-1, 2)
            if len(gpts) < 3:
                continue
            gray_commands.append(
                ["M", round(float(gpts[0, 0]) * pt_per_up_g, 3), round(float(gpts[0, 1]) * pt_per_up_g, 3)]
            )
            for gpt in gpts[1:]:
                gray_commands.append(
                    ["L", round(float(gpt[0]) * pt_per_up_g, 3), round(float(gpt[1]) * pt_per_up_g, 3)]
                )
            gray_commands.append(["Z"])
        # Keep crisp black strokes/curves/labels strictly above halftone dot density
        bw_up = (dens_up >= 0.62).astype(np.uint8) * 255
        # Suppress tiny isolated halftone dots (normalized to physical area) trapped inside the smooth gray fill!
        min_ht_dot = max(10, round(42.0 * (scale_ratio**2)))
        n_g, gl_lbl, gl_st, _ = cv2.connectedComponentsWithStats(bw_up, connectivity=8)
        for gi in range(1, n_g):
            if gl_st[gi, cv2.CC_STAT_AREA] < min_ht_dot:
                gx, gy, gw_c, gh_c = gl_st[gi, :4]
                if np.mean(gray_mask[gy : gy + gh_c, gx : gx + gw_c] > 0) > 0.5:
                    bw_up[gl_lbl == gi] = 0
    elif smooth_gray_frac >= 0.04 and eroded_gray_frac < 0.022:
        # Thin faint midtone strokes (e.g. diagonal watermark over a crisp diagram): suppress from
        # gray polygons AND raise dark line threshold slightly above watermark density!
        bw_up = (dens_up >= 0.54).astype(np.uint8) * 255
    else:
        bw_up = (dens_up >= 0.44).astype(np.uint8) * 255

    # Remove dust specks (normalized to physical ~0.75 pt^2 area)
    min_dust = max(4, round(12.0 * (scale_ratio**2)))
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(bw_up, connectivity=8)
    for i in range(1, n_cc):
        if cc_stats[i, cv2.CC_STAT_AREA] < min_dust:
            bw_up[cc_labels == i] = 0

    # Connected-component-safe text separation: shape replacement OpenType glyphs FIRST, and ONLY
    # erase glyph components in `bw_up` for labels whose replacement vector glyphs actually succeeded!
    fonts_dict: dict[str, FontSpec] = {}
    text_items: list[dict[str, Any]] = []
    if separate_text and cjk_font_path and Path(cjk_font_path).is_file():
        det_labels = _extract_diagram_text_labels(roi)
        if det_labels:
            f_spec = FontSpec(
                id="diagram_cjk",
                path=str(Path(cjk_font_path).resolve()),
                sha256=file_sha256(cjk_font_path),
                face_index=cjk_font_face_index,
            )
            shaped_items = _build_diagram_text_items(det_labels, scale_pt_per_px, f_spec)
            shaped_by_idx = {int(it.pop("_label_idx")): it for it in shaped_items}
            if shaped_by_idx:
                n_cc2, cc_lab2, cc_st2, _ = cv2.connectedComponentsWithStats(bw_up, connectivity=8)
                for lb_idx, item in shaped_by_idx.items():
                    lb = det_labels[lb_idx]
                    lx0, ly0, lx1, ly1 = (v * up_scale for v in lb["bbox"])
                    lbw, lbh = lx1 - lx0, ly1 - ly0
                    pad_cc = max(2.5, 5.0 * scale_ratio)
                    cids_inside: list[int] = []
                    has_protruding = False
                    for cid in range(1, n_cc2):
                        cx_l = float(cc_st2[cid, cv2.CC_STAT_LEFT])
                        cy_t = float(cc_st2[cid, cv2.CC_STAT_TOP])
                        cw_c = float(cc_st2[cid, cv2.CC_STAT_WIDTH])
                        ch_c = float(cc_st2[cid, cv2.CC_STAT_HEIGHT])
                        cx_r, cy_b = cx_l + cw_c, cy_t + ch_c
                        strictly_in = (
                            cx_l >= lx0 - pad_cc
                            and cy_t >= ly0 - pad_cc
                            and cx_r <= lx1 + pad_cc
                            and cy_b <= ly1 + pad_cc
                            and not (cw_c > 0.92 * lbw and ch_c > 0.92 * lbh)
                        )
                        if strictly_in:
                            cids_inside.append(cid)
                        elif lb.get("require_strict_detached") and (
                            min(cx_r, lx1) > max(cx_l, lx0) and min(cy_b, ly1) > max(cy_t, ly0)
                        ):
                            # Check whether this protruding component actually puts ink inside the label box
                            iy0, iy1 = max(0, int(ly0)), min(bw_up.shape[0], int(ly1))
                            ix0, ix1 = max(0, int(lx0)), min(bw_up.shape[1], int(lx1))
                            if iy1 > iy0 and ix1 > ix0 and np.any(cc_lab2[iy0:iy1, ix0:ix1] == cid):
                                has_protruding = True
                                break
                    if cids_inside and not has_protruding:
                        for cid in cids_inside:
                            bw_up[cc_lab2 == cid] = 0
                        text_items.append(item)
                if text_items:
                    fonts_dict[f_spec.id] = f_spec

    contours, _hier = cv2.findContours(bw_up, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    pt_per_up = scale_pt_per_px / up_scale

    commands: list[list[Any]] = []
    min_vec_area = max(1.5, 4.0 * (scale_ratio**2))
    eps_black = max(0.35, 0.65 * scale_ratio)
    for cnt in contours:
        if len(cnt) < 3 or cv2.contourArea(cnt) < min_vec_area:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon=eps_black, closed=True)
        pts = approx.reshape(-1, 2)
        if len(pts) < 3:
            continue
        commands.append(["M", round(float(pts[0, 0]) * pt_per_up, 3), round(float(pts[0, 1]) * pt_per_up, 3)])
        for pt in pts[1:]:
            commands.append(["L", round(float(pt[0]) * pt_per_up, 3), round(float(pt[1]) * pt_per_up, 3)])
        commands.append(["Z"])

    w_bp = round(rw * scale_pt_per_px, 3)
    h_bp = round(rh * scale_pt_per_px, 3)
    out_pdf = Path(output_pdf_path).resolve()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    page_items: list[dict[str, Any]] = []
    if gray_commands:
        page_items.append(
            {
                "type": "path",
                "commands": gray_commands,
                "stroke": None,
                "fill": "BFBFBF",
                "fill_rule": "evenodd",
                "layer": 0,
                "owner_id": f"diagram-shade-{region.region_index}",
            }
        )
    if commands:
        page_items.append(
            {
                "type": "path",
                "commands": commands,
                "stroke": None,
                "fill": "000000",
                "fill_rule": "evenodd",
                "layer": 1,
                "owner_id": f"diagram-{region.region_index}",
            }
        )
    page_items.extend(text_items)
    emit_native_pdf(
        [{"id": "fig", "width": w_bp, "height": h_bp, "items": page_items}],
        fonts_dict,
        out_pdf,
    )

    tikz_code: str | None = None
    if vlm_config is not None:
        tmp_png = out_pdf.with_suffix(".preview.png")
        cv2.imwrite(str(tmp_png), roi)
        tikz_code = query_mllm_diagram_tikz(tmp_png, vlm_config)

    bbox_bp = (
        round(x0 * scale_pt_per_px, 2),
        round(y0 * scale_pt_per_px, 2),
        round(x1 * scale_pt_per_px, 2),
        round(y1 * scale_pt_per_px, 2),
    )
    return ReconstructedNonText(
        region_index=region.region_index,
        kind="vector_diagram",
        bbox_bp=bbox_bp,
        caption=caption,
        caption_bbox_bp=caption_bbox_bp,
        asset_path=str(out_pdf),
        tikz_code=tikz_code,
        width_bp=w_bp,
        height_bp=h_bp,
        color_mode="vector",
    )


def _detect_photo_frame_and_trim(
    roi_gray: np.ndarray,
    paper_luma: float,
) -> tuple[tuple[int, int, int, int], Literal["framed", "full_bleed", "borderless_cutout"], float]:
    """Trim outer scanner paper margins and classify a scalar figure as framed, full-bleed, or borderless cutout.

    Returns `((tx0, ty0, tx1, ty1), frame_style, border_stroke_px)`.
    """
    rh, rw = roi_gray.shape[:2]
    if rh < 24 or rw < 24:
        return (0, 0, rw, rh), "full_bleed", 0.0

    # 1. Tight outer paper-margin trim (removes accidental white scanner margin outside the graphic)
    non_paper = (paper_luma - roi_gray.astype(np.float32)) >= 14.0
    row_cov = non_paper.mean(axis=1)
    col_cov = non_paper.mean(axis=0)
    ys = np.where(row_cov >= 0.015)[0]
    xs = np.where(col_cov >= 0.015)[0]
    if ys.size >= 16 and xs.size >= 16:
        tx0, tx1 = int(xs[0]), int(xs[-1]) + 1
        ty0, ty1 = int(ys[0]), int(ys[-1]) + 1
    else:
        tx0, ty0, tx1, ty1 = 0, 0, rw, rh

    sub = roi_gray[ty0:ty1, tx0:tx1]
    sh, sw = sub.shape[:2]
    if sh < 20 or sw < 20:
        return (tx0, ty0, tx1, ty1), "full_bleed", 0.0

    # 2. Check perimeter non-paper occupancy (distinguishes rectangular photos from borderless cutouts)
    b = max(2, min(5, min(sh, sw) // 20))
    sub_np = (paper_luma - sub.astype(np.float32)) >= 16.0
    edge_covs = [
        float(sub_np[:b, :].any(axis=0).mean()),
        float(sub_np[-b:, :].any(axis=0).mean()),
        float(sub_np[:, :b].any(axis=1).mean()),
        float(sub_np[:, -b:].any(axis=1).mean()),
    ]
    min_edge_cov = min(edge_covs)
    mean_edge_cov = float(np.mean(edge_covs))

    if min_edge_cov < 0.62 or mean_edge_cov < 0.72:
        # Irregular / organic figure surrounded by paper -> borderless cutout (needs paper purification!)
        return (tx0, ty0, tx1, ty1), "borderless_cutout", 0.0

    # 3. Distinguish hairline-framed figures (dark thin printed border + lighter inner margin) vs full-bleed photo
    dark = (paper_luma - sub.astype(np.float32)) >= 55.0
    inner_m = min(10, max(4, min(sh, sw) // 16))
    border_dark_covs = [
        float(dark[:b, :].any(axis=0).mean()),
        float(dark[-b:, :].any(axis=0).mean()),
        float(dark[:, :b].any(axis=1).mean()),
        float(dark[:, -b:].any(axis=1).mean()),
    ]
    if min(border_dark_covs) >= 0.82 and sh > 2 * inner_m + 10 and sw > 2 * inner_m + 10:
        # Measure thin dark border thickness on top & left edges
        top_dark_rows = int(np.sum(dark[: min(8, b + 3), :].mean(axis=1) >= 0.75))
        left_dark_cols = int(np.sum(dark[:, : min(8, b + 3)].mean(axis=0) >= 0.75))
        # Also verify the strip right inside the border is NOT equally pitch-black solid border
        in_top = float(dark[top_dark_rows + 1 : top_dark_rows + 4, inner_m:-inner_m].mean())
        in_left = float(dark[inner_m:-inner_m, left_dark_cols + 1 : left_dark_cols + 4].mean())
        if 1 <= top_dark_rows <= 6 and 1 <= left_dark_cols <= 6 and (in_top < 0.65 or in_left < 0.65):
            # Cleanly trim off the crooked scanned border pixels so Typst draws a razor-sharp vector frame!
            trim_t = top_dark_rows
            trim_l = left_dark_cols
            trim_b = max(1, min(6, int(np.sum(dark[-min(8, b + 3) :, :].mean(axis=1) >= 0.75))))
            trim_r = max(1, min(6, int(np.sum(dark[:, -min(8, b + 3) :].mean(axis=0) >= 0.75))))
            stroke_px = float(np.median([trim_t, trim_b, trim_l, trim_r]))
            return (
                (tx0 + trim_l, ty0 + trim_t, max(tx0 + trim_l + 8, tx1 - trim_r), max(ty0 + trim_t + 8, ty1 - trim_b)),
                "framed",
                stroke_px,
            )

    return (tx0, ty0, tx1, ty1), "full_bleed", 0.0


def _purify_borderless_paper_gray(img_gray: np.ndarray, paper_luma: float) -> np.ndarray:
    """Flat-field normalize paper background to pure #FFFFFF (255) with smooth soft-shoulder roll-off.

    Eliminates ugly gray rectangular sticker patches ('贴膏药') when inserting borderless scanned
    illustrations/shaded figures onto a pure white digital master page.
    """
    arr = img_gray.astype(np.float32)
    # Use outer 4px border pixels to lock local paper white point safely
    border_px = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    local_paper = max(165.0, float(np.percentile(border_px, 85)), paper_luma - 12.0)
    norm = np.clip(arr * (255.0 / max(local_paper, 1.0)), 0.0, 255.0)
    # Smooth C1 soft-shoulder white lift over [236..255] -> 255 (preserves soft pencil/watercolor shading!)
    lo_knee = 236.0
    hi_knee = 248.0
    mask_mid = (norm >= lo_knee) & (norm < hi_knee)
    t = (norm[mask_mid] - lo_knee) / (hi_knee - lo_knee)
    # Hermite lift blending smoothly into pure white 255
    lift = t * t * (3.0 - 2.0 * t)
    norm[mask_mid] = norm[mask_mid] + (255.0 - norm[mask_mid]) * lift
    norm[norm >= hi_knee] = 255.0
    return norm.astype(np.uint8)


def _purify_borderless_paper_rgb(img_rgb: np.ndarray, paper_rgb: np.ndarray) -> np.ndarray:
    """Flat-field normalize RGB paper tint to pure #FFFFFF with smooth shoulder, preserving color hues."""
    arr = img_rgb.astype(np.float32)
    # White-balance to local paper RGB (eliminates yellowed/gray scanner paper tint cleanly!)
    border_rgb = np.vstack([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]])
    local_p = np.maximum(np.percentile(border_rgb, 85, axis=0), np.maximum(paper_rgb - 12.0, 150.0))
    wb = np.clip(arr * (255.0 / local_p.reshape(1, 1, 3)), 0.0, 255.0)
    # Lift near-white neutral paper pixels smoothly to (255, 255, 255) without bleaching pale colors
    luma = 0.299 * wb[:, :, 0] + 0.587 * wb[:, :, 1] + 0.114 * wb[:, :, 2]
    chroma = wb.max(axis=2) - wb.min(axis=2)
    lo_knee, hi_knee = 236.0, 248.0
    neutral = chroma <= 18.0
    t = np.clip((luma - lo_knee) / (hi_knee - lo_knee), 0.0, 1.0)
    alpha = np.where(neutral, t * t * (3.0 - 2.0 * t), 0.0)[:, :, None]
    out = wb * (1.0 - alpha) + 255.0 * alpha
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def reconstruct_photo(
    work_gray: np.ndarray,
    region: NonTextRegion,
    scale_pt_per_px: float,
    output_png_path: str | Path,
    *,
    caption: str = "",
    caption_bbox_bp: tuple[float, float, float, float] | None = None,
    work_rgb: np.ndarray | None = None,
    min_target_dpi: float = 300.0,
    max_target_dpi: float = 450.0,
) -> ReconstructedNonText:
    """Publishing-grade restoration & spec-compliant packaging for non-vectorizable scalar figures.

    Handles color illustrations, continuous-tone photos, halftone prints, and borderless shaded figures:
      1. Tight outer margin trim & automatic frame classification (`framed` / `full_bleed` / `borderless_cutout`);
      2. Halftone descreening + LAB/luminance tonal calibration + restrained unsharp clarity;
      3. Borderless flat-field paper purification (zero gray '贴膏药' sticker box on white pages);
      4. Strict print-resolution enforcement (`300..450 DPI`) + embedded PNG DPI metadata.
    """
    h, w = work_gray.shape[:2]
    x0, y0, x1, y1 = region.bbox_px
    cx0, cy0 = max(0, int(x0)), max(0, int(y0))
    cx1, cy1 = min(w, int(x1)), min(h, int(y1))
    roi_gray = work_gray[cy0:cy1, cx0:cx1]
    if roi_gray.size == 0:
        roi_gray = np.full((32, 32), 255, dtype=np.uint8)

    paper_luma = float(np.percentile(work_gray, 95))
    (tx0, ty0, tx1, ty1), frame_style, border_px = _detect_photo_frame_and_trim(roi_gray, paper_luma)

    # Exact trimmed physical coordinates on the page
    fx0 = cx0 + tx0
    fy0 = cy0 + ty0
    fx1 = max(fx0 + 8, cx0 + tx1)
    fy1 = max(fy0 + 8, cy0 + ty1)
    trim_gray = work_gray[fy0:fy1, fx0:fx1]

    use_color = bool(region.has_color and work_rgb is not None and work_rgb.shape[:2] == work_gray.shape[:2])
    color_mode: Literal["gray", "rgb"] = "rgb" if use_color else "gray"

    if use_color and work_rgb is not None:
        paper_rgb = np.array(
            [max(80.0, float(np.percentile(work_rgb[:, :, c], 95))) for c in range(3)],
            dtype=np.float32,
        )
        trim_rgb = work_rgb[fy0:fy1, fx0:fx1]
        if region.is_halftone:
            # Edge-preserving halftone descreening
            clean_rgb = cv2.bilateralFilter(trim_rgb, d=7, sigmaColor=24, sigmaSpace=24)
            clean_rgb = cv2.GaussianBlur(clean_rgb, (0, 0), sigmaX=0.75)
        else:
            clean_rgb = cv2.bilateralFilter(trim_rgb, d=5, sigmaColor=14, sigmaSpace=14)

        if frame_style == "borderless_cutout":
            restored_arr = _purify_borderless_paper_rgb(clean_rgb, paper_rgb)
        else:
            # White-balance to page paper + gentle LAB luminance stretch (preserves true hues!)
            wb = np.clip(clean_rgb.astype(np.float32) * (255.0 / paper_rgb.reshape(1, 1, 3)), 0, 255).astype(
                np.uint8
            )
            lab = cv2.cvtColor(wb, cv2.COLOR_RGB2LAB)
            l_ch = lab[:, :, 0].astype(np.float32)
            lo_l = float(np.percentile(l_ch, 1.5))
            hi_l = float(np.percentile(l_ch, 98.5))
            if hi_l - lo_l >= 25.0:
                l_st = np.clip((l_ch - lo_l) * (252.0 / (hi_l - lo_l)) + 2.0, 0.0, 255.0)
                lab[:, :, 0] = l_st.astype(np.uint8)
            restored_arr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            # Restrained unsharp clarity
            blur = cv2.GaussianBlur(restored_arr, (0, 0), sigmaX=1.0)
            restored_arr = cv2.addWeighted(restored_arr, 1.30, blur, -0.30, 0)
    else:
        if region.is_halftone:
            clean_g = cv2.bilateralFilter(trim_gray, d=7, sigmaColor=24, sigmaSpace=24)
            clean_g = cv2.GaussianBlur(clean_g, (0, 0), sigmaX=0.80)
        else:
            clean_g = cv2.bilateralFilter(trim_gray, d=5, sigmaColor=15, sigmaSpace=15)

        if frame_style == "borderless_cutout":
            restored_arr = _purify_borderless_paper_gray(clean_g, paper_luma)
        else:
            lo = float(np.percentile(clean_g, 1.5))
            hi = float(np.percentile(clean_g, 98.5))
            stretched = np.clip((clean_g.astype(np.float32) - lo) * (252.0 / max(hi - lo, 28.0)) + 2.0, 0, 255).astype(
                np.uint8
            )
            blur = cv2.GaussianBlur(stretched, (0, 0), sigmaX=1.0)
            restored_arr = cv2.addWeighted(stretched, 1.32, blur, -0.32, 0)

    # Strict publishing print-resolution enforcement (300..450 DPI)
    w_bp = max(8.0, round((fx1 - fx0) * scale_pt_per_px, 2))
    h_bp = max(8.0, round((fy1 - fy0) * scale_pt_per_px, 2))
    rh_c, rw_c = restored_arr.shape[:2]
    cur_dpi = rw_c / max(w_bp / 72.0, 0.05)
    target_dpi = cur_dpi
    if cur_dpi < min_target_dpi and rw_c >= 16 and rh_c >= 16:
        scale_up = min(2.5, min_target_dpi / max(cur_dpi, 36.0))
        new_w, new_h = max(16, round(rw_c * scale_up)), max(16, round(rh_c * scale_up))
        restored_arr = cv2.resize(restored_arr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        # Subtle micro-sharpen after Lanczos upsampling
        blur_u = cv2.GaussianBlur(restored_arr, (0, 0), sigmaX=0.8)
        restored_arr = cv2.addWeighted(restored_arr, 1.18, blur_u, -0.18, 0)
        target_dpi = new_w / max(w_bp / 72.0, 0.05)
    elif cur_dpi > max_target_dpi and rw_c >= 64 and rh_c >= 64:
        scale_dn = max_target_dpi / cur_dpi
        new_w, new_h = max(32, round(rw_c * scale_dn)), max(32, round(rh_c * scale_dn))
        restored_arr = cv2.resize(restored_arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        target_dpi = new_w / max(w_bp / 72.0, 0.05)

    out_png = Path(output_png_path).resolve()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    pil_mode = "RGB" if color_mode == "rgb" else "L"
    pil_out = Image.fromarray(restored_arr, mode=pil_mode)
    dpi_i = max(72, round(target_dpi))
    pil_out.save(str(out_png), format="PNG", dpi=(dpi_i, dpi_i), optimize=True)

    border_stroke_bp = round(max(0.40, min(0.90, border_px * scale_pt_per_px)), 2) if frame_style == "framed" else 0.0
    bbox_bp = (
        round(fx0 * scale_pt_per_px, 2),
        round(fy0 * scale_pt_per_px, 2),
        round(fx1 * scale_pt_per_px, 2),
        round(fy1 * scale_pt_per_px, 2),
    )
    return ReconstructedNonText(
        region_index=region.region_index,
        kind="photo",
        bbox_bp=bbox_bp,
        caption=caption,
        caption_bbox_bp=caption_bbox_bp,
        asset_path=str(out_png),
        width_bp=w_bp,
        height_bp=h_bp,
        color_mode=color_mode,
        frame_style=frame_style,
        border_stroke_bp=border_stroke_bp,
        effective_dpi=round(float(target_dpi), 1),
    )
