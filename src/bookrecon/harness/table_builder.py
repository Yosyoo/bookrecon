"""BookRecon v15 High-Resolution Complex Table Sub-Inspector & Deterministic Grid Builder.

Handles arbitrary complex book tables (wide multi-column statistical tables, 2-4 level
merged headers with `colspan`/`rowspan`, vertical CJK header columns via `#vcell(...)`,
full-grid / open-sides / booktabs border conventions, and multi-table dense pages):

  1. Crops each complex table directly from the native 300-DPI scan (with caption/note padding)
     at crisp readable resolution (up to 1800px wide) so tiny 6pt vertical CJK headers are legible.
  2. Extracts a strictly typed `StructuredTableSpec` JSON via VLM.
  3. Runs a deterministic 2D occupancy-matrix grid validator (`validate_table_grid`) that verifies
     EVERY row fills exact `n_cols` slots accounting for active `rowspan`s — running 1 targeted
     VLM repair call if any row is ragged, then deterministically guaranteeing rectangularity.
  4. Emits a locked, compact-aware Typst 0.15 `#table-block(...)` snippet using `#vcell(...)`
     for vertical CJK headers and proportional `fr` column widths.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..vlm_client import call_mllm_vision, vlm_is_configured


class TableCellSpec(BaseModel):
    text: str = ""
    colspan: int = 1
    rowspan: int = 1
    vertical: bool = False
    align: Literal["l", "c", "r"] = "c"
    bold: bool = False


class StructuredTableSpec(BaseModel):
    caption: str = ""
    caption_align: Literal["left", "center"] = "center"
    note: str = ""
    n_cols: int = 1
    n_header_rows: int = 1
    table_style: Literal["full_grid", "open_sides", "booktabs"] = "full_grid"
    body_h_rules: bool = True
    measured_font_pt: float | None = None
    col_weights: list[float] = Field(default_factory=list)
    rows: list[list[TableCellSpec]] = Field(default_factory=list)


def validate_table_grid(spec: StructuredTableSpec) -> tuple[bool, list[str]]:
    """Deterministically verify 2D grid occupancy across all rows with `colspan`/`rowspan`."""
    errors: list[str] = []
    n_cols = int(spec.n_cols)
    n_rows = len(spec.rows)
    if n_cols < 1 or n_rows < 1:
        return False, [f"Empty table grid (n_rows={n_rows}, n_cols={n_cols})"]

    occ = [[False] * n_cols for _ in range(n_rows)]
    for r, row in enumerate(spec.rows):
        c = 0
        for ci, cell in enumerate(row):
            while c < n_cols and occ[r][c]:
                c += 1
            if c >= n_cols:
                errors.append(
                    f"Row {r + 1} overflows n_cols={n_cols} at cell #{ci + 1} ({cell.text!r})"
                )
                break
            cs = max(1, int(cell.colspan))
            rs = max(1, int(cell.rowspan))
            if c + cs > n_cols:
                errors.append(
                    f"Row {r + 1} cell #{ci + 1} ({cell.text!r}) col={c + 1} colspan={cs} exceeds n_cols={n_cols}"
                )
                cs = n_cols - c
            if r + rs > n_rows:
                errors.append(
                    f"Row {r + 1} cell #{ci + 1} ({cell.text!r}) rowspan={rs} exceeds remaining rows={n_rows - r}"
                )
                rs = n_rows - r
            # Check collision with an earlier rowspan
            collided = False
            for rr in range(r, r + rs):
                for cc in range(c, c + cs):
                    if occ[rr][cc]:
                        collided = True
                    occ[rr][cc] = True
            if collided:
                errors.append(
                    f"Row {r + 1} cell #{ci + 1} ({cell.text!r}) overlaps an active rowspan at col={c + 1}"
                )
            c += cs

        missing = sum(1 for flag in occ[r] if not flag)
        if missing > 0:
            errors.append(
                f"Row {r + 1} filled {n_cols - missing}/{n_cols} columns (missing {missing} cell slot(s))"
            )

    return len(errors) == 0, errors


def repair_table_grid_deterministic(spec: StructuredTableSpec) -> StructuredTableSpec:
    """Guarantee a 100% valid, non-overlapping rectangular grid for Typst `#table(...)`."""
    n_rows = len(spec.rows)
    if n_rows == 0:
        return spec
    n_cols = max(1, int(spec.n_cols))
    occ = [[False] * n_cols for _ in range(n_rows)]
    fixed_rows: list[list[TableCellSpec]] = []

    for r, row in enumerate(spec.rows):
        out_row: list[TableCellSpec] = []
        c = 0
        for cell in row:
            while c < n_cols and occ[r][c]:
                c += 1
            if c >= n_cols:
                break
            # Clamp colspan to contiguous free slots on this row
            max_cs = 0
            while c + max_cs < n_cols and not occ[r][c + max_cs]:
                max_cs += 1
            cs = max(1, min(int(cell.colspan), max_cs))
            # Clamp rowspan so it doesn't exceed grid or collide below
            max_rs = min(int(cell.rowspan), n_rows - r)
            rs = 1
            for test_rs in range(1, max(1, max_rs) + 1):
                rr = r + test_rs - 1
                if any(occ[rr][cc] for cc in range(c, c + cs)):
                    break
                rs = test_rs
            for rr in range(r, r + rs):
                for cc in range(c, c + cs):
                    occ[rr][cc] = True
            out_row.append(cell.model_copy(update={"colspan": cs, "rowspan": rs}))
            c += cs

        # Pad any remaining unoccupied slots in row `r` with clean empty cells
        while True:
            while c < n_cols and occ[r][c]:
                c += 1
            if c >= n_cols:
                break
            occ[r][c] = True
            out_row.append(TableCellSpec(text="", colspan=1, rowspan=1))
            c += 1
        fixed_rows.append(out_row)

    n_hdr = max(1, min(int(spec.n_header_rows), n_rows))
    return spec.model_copy(update={"n_cols": n_cols, "n_header_rows": n_hdr, "rows": fixed_rows})


def _escape_plain_segment(t: str) -> str:
    for ch in ("\\", "#", "$", "*", "_", "[", "]", "<", ">", "@", "~", "`"):
        t = t.replace(ch, f"\\{ch}")
    return t


def _escape_typst_cell_text(s: str, *, use_mitex: bool = False) -> str:
    """Escape plain text cleanly for Typst content `[...]` inside a table cell.

    When `use_mitex=True`, balanced inline `$...$` LaTeX math spans inside cells are rendered via
    `#mi("...")` so mathematical tables render crisp vector math instead of literal `$` escapes.
    """
    t = s.strip()
    if not t:
        return ""
    if use_mitex and t.count("$") >= 2 and t.count("$") % 2 == 0:
        parts: list[str] = []
        last = 0
        for m in re.finditer(r"\$([^$\n]+?)\$", t):
            if m.start() > last:
                parts.append(_escape_plain_segment(t[last : m.start()]))
            latex_inner = m.group(1).strip()
            if latex_inner:
                parts.append(f'#mi("{_escape_typst_string(latex_inner)}")')
            last = m.end()
        if last < len(t):
            parts.append(_escape_plain_segment(t[last:]))
        return "".join(parts)
    return _escape_plain_segment(t)


def _escape_typst_string(s: str) -> str:
    """Escape a string literal for Typst `\"...\"`."""
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def _estimate_col_weights(spec: StructuredTableSpec) -> list[float]:
    """Compute balanced proportional column weights (`fr`) from measured gridlines or cell text widths."""
    n_cols = max(1, spec.n_cols)
    if (
        len(spec.col_weights) == n_cols
        and all(w > 0.1 for w in spec.col_weights)
        and (max(spec.col_weights) - min(spec.col_weights)) >= 0.08
    ):
        mn = min(spec.col_weights)
        return [round(max(0.5, min(12.0, w / max(mn, 1e-6))), 2) for w in spec.col_weights]

    # Measure effective display width of single-column cells per logical column
    col_lens = [1.5] * n_cols
    n_rows = len(spec.rows)
    occ = [[False] * n_cols for _ in range(n_rows)]
    for r, row in enumerate(spec.rows):
        c = 0
        for cell in row:
            while c < n_cols and occ[r][c]:
                c += 1
            if c >= n_cols:
                break
            cs = max(1, min(cell.colspan, n_cols - c))
            rs = max(1, min(cell.rowspan, n_rows - r))
            for rr in range(r, r + rs):
                for cc in range(c, c + cs):
                    occ[rr][cc] = True
            if cs == 1:
                txt = cell.text.strip()
                if cell.vertical:
                    eff = 1.4
                else:
                    # CJK chars weigh ~1.0, ASCII digits/letters weigh ~0.55
                    eff = sum(1.0 if ord(ch) > 127 else 0.56 for ch in txt)
                col_lens[c] = max(col_lens[c], min(eff, 11.0))
            c += cs

    mn = max(1.2, min(col_lens))
    return [round(max(0.85, min(3.8, cl / mn)), 2) for cl in col_lens]


def emit_complex_table_typst(
    spec: StructuredTableSpec,
    *,
    n_tables_on_page: int = 1,
    box_height_bp: float = 0.0,
    box_width_bp: float = 0.0,
    use_mitex: bool = False,
) -> tuple[str, list[str]]:
    """Emit a verified, compact-aware Typst 0.15 `#table-block(...)` call + extracted plain cell texts."""
    clean = repair_table_grid_deterministic(spec)
    n_cols = clean.n_cols
    n_rows = len(clean.rows)
    n_hdr = clean.n_header_rows
    weights = _estimate_col_weights(clean)

    # Prefer pixel-measured table glyph font size when available; fall back to grid-density heuristic only when absent
    compact = n_cols >= 10 or n_tables_on_page >= 2 or n_rows >= 14
    if clean.measured_font_pt is not None and 5.4 <= clean.measured_font_pt <= 10.0:
        size_pt = round(float(clean.measured_font_pt), 1)
        if n_cols >= 14:
            inset_x, inset_y = 1.2, 1.8
        elif n_cols >= 10:
            inset_x, inset_y = 1.6, 2.0
        elif n_cols >= 7:
            inset_x, inset_y = 2.4, 2.4
        else:
            inset_x, inset_y = 3.2, 2.4
    elif n_cols >= 14:
        size_pt = 5.8 if n_tables_on_page >= 2 else 6.4
        inset_x, inset_y = 1.2, 1.8
    elif n_cols >= 10:
        size_pt = 6.3 if n_tables_on_page >= 2 else 7.0
        inset_x, inset_y = 1.6, 2.0
    elif n_cols >= 7:
        size_pt = 7.0 if n_tables_on_page >= 2 else 7.6
        inset_x, inset_y = 2.4, 2.4
    else:
        size_pt = 7.6 if n_tables_on_page >= 3 else (8.0 if n_tables_on_page == 2 else 8.4)
        inset_x, inset_y = 3.6, 2.8

    # Physics-based text-area & row-height fitting against scanned table bbox (prevents dense-paragraph overflow!)
    if box_height_bp > 20.0 and n_rows >= 4:
        pt_per_row = box_height_bp / float(n_rows)
        if pt_per_row < 11.5:
            size_pt = min(size_pt, 6.2)
            inset_y = min(inset_y, 1.5)
            compact = True
        elif pt_per_row < 18.0 and n_rows >= 10:
            size_pt = min(size_pt, 6.6)
            inset_y = min(inset_y, 1.7)
            compact = True
    if box_height_bp > 40.0 and box_width_bp > 60.0:
        total_eff_chars = sum(
            sum(1.0 if ord(ch) > 127 else 0.55 for ch in cell.text.strip())
            for row in clean.rows
            for cell in row
        )
        # Estimate vertical footprint needed for current `size_pt` (chars * em^2 * leading_factor)
        usable_area = max(1.0, (box_width_bp - 2.0 * n_cols * inset_x) * (box_height_bp - 2.0 * n_rows * inset_y))
        if total_eff_chars > 40.0:
            est_needed = total_eff_chars * (size_pt ** 2) * 1.65
            if est_needed > 0.78 * usable_area:
                ratio = (0.76 * usable_area / max(est_needed, 1.0)) ** 0.5
                size_pt = round(max(6.0, min(size_pt, size_pt * ratio)), 1)
                inset_x = round(min(inset_x, 2.6), 1)
                inset_y = round(min(inset_y, 2.0), 1)
                compact = True

    cols_expr = "(" + ", ".join(f"{w:.2f}fr" for w in weights) + ")"

    if clean.table_style == "booktabs":
        stroke_expr = (
            f"(x, y) => (left: none, right: none, "
            f"top: if y == 0 {{ 0.9pt + black }} else if y == {n_hdr} {{ 0.5pt + black }} else {{ none }}, "
            f"bottom: if y == {n_rows - 1} {{ 0.9pt + black }} else {{ none }})"
        )
    elif clean.table_style == "open_sides":
        body_top = "0.35pt + luma(90)" if clean.body_h_rules else "none"
        stroke_expr = (
            f"(x, y) => ("
            f"left: if x == 0 {{ none }} else {{ 0.4pt + black }}, "
            f"right: none, "
            f"top: if y == 0 {{ 0.9pt + black }} else if y <= {n_hdr} {{ 0.45pt + black }} else {{ {body_top} }}, "
            f"bottom: if y == {n_rows - 1} {{ 0.9pt + black }} else {{ none }})"
        )
    else:
        # Classic closed full-grid statistical table (outer box + internal dividers)
        body_top = "0.38pt + black" if clean.body_h_rules else "none"
        stroke_expr = (
            f"(x, y) => ("
            f"left: 0.42pt + black, "
            f"right: if x == {n_cols - 1} {{ 0.42pt + black }} else {{ none }}, "
            f"top: if y == 0 {{ 0.85pt + black }} else if y <= {n_hdr} {{ 0.42pt + black }} else {{ {body_top} }}, "
            f"bottom: if y == {n_rows - 1} {{ 0.85pt + black }} else {{ none }})"
        )

    align_map = {"l": "left + horizon", "c": "center + horizon", "r": "right + horizon"}
    cell_lines: list[str] = []
    plain_texts: list[str] = []

    if clean.caption.strip():
        plain_texts.append(clean.caption.strip())
    if clean.note.strip():
        plain_texts.append(clean.note.strip())

    for r_idx, row in enumerate(clean.rows):
        row_items: list[str] = []
        for cell in row:
            raw_t = cell.text.strip()
            if raw_t:
                plain_texts.append(raw_t)
            # Use `#vcell("...")` when cell is vertical and contains >=2 CJK/printable chars
            use_vcell = bool(cell.vertical and len(raw_t) >= 2 and re.search(r"[\u4e00-\u9fff]", raw_t))
            if use_vcell:
                content_expr = f'[#vcell("{_escape_typst_string(raw_t)}")]'
            else:
                esc_t = _escape_typst_cell_text(raw_t, use_mitex=use_mitex)
                if cell.bold and esc_t:
                    content_expr = f"[#strong[{esc_t}]]"
                else:
                    content_expr = f"[{esc_t}]"

            needs_wrapper = cell.colspan > 1 or cell.rowspan > 1 or cell.align != "c"
            if needs_wrapper:
                args: list[str] = []
                if cell.colspan > 1:
                    args.append(f"colspan: {cell.colspan}")
                if cell.rowspan > 1:
                    args.append(f"rowspan: {cell.rowspan}")
                if cell.align != "c":
                    args.append(f"align: {align_map.get(cell.align, 'center + horizon')}")
                row_items.append(f"table.cell({', '.join(args)}){content_expr}")
            else:
                row_items.append(content_expr)
        cell_lines.append("    " + ", ".join(row_items) + ",")

    tbl_lines = [
        "  #table(",
        f"    columns: {cols_expr},",
        "    align: center + horizon,",
        f"    inset: (x: {inset_x:.1f}pt, y: {inset_y:.1f}pt),",
        f"    stroke: {stroke_expr},",
        *cell_lines,
        "  )",
    ]

    blk_args: list[str] = []
    if clean.caption.strip():
        blk_args.append(f"caption: [{_escape_typst_cell_text(clean.caption.strip())}]")
        if clean.caption_align == "left":
            blk_args.append("caption-align: left")
    if clean.note.strip():
        blk_args.append(f"note: [{_escape_typst_cell_text(clean.note.strip())}]")
    blk_args.append(f"size: {size_pt:.1f}pt")
    if compact:
        blk_args.append("compact: true")

    snippet = f"#table-block({', '.join(blk_args)})[\n" + "\n".join(tbl_lines) + "\n]"
    return snippet, plain_texts


def _parse_table_json(raw: str) -> StructuredTableSpec | None:
    if not raw:
        return None
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        if not isinstance(data, dict) or not data.get("rows"):
            return None
        # Normalize lenient shorthand cell formats (`"foo"` -> `{"text": "foo"}`)
        norm_rows: list[list[dict[str, Any]]] = []
        for row in data["rows"]:
            if not isinstance(row, list):
                continue
            nrow: list[dict[str, Any]] = []
            for item in row:
                if isinstance(item, str):
                    nrow.append({"text": item})
                elif isinstance(item, (int, float)):
                    nrow.append({"text": str(item)})
                elif isinstance(item, dict):
                    nrow.append(
                        {
                            "text": str(item.get("text", "")),
                            "colspan": max(1, int(item.get("colspan", 1) or 1)),
                            "rowspan": max(1, int(item.get("rowspan", 1) or 1)),
                            "vertical": bool(item.get("vertical", False)),
                            "align": item.get("align", "c") if item.get("align") in ("l", "c", "r") else "c",
                            "bold": bool(item.get("bold", False)),
                        }
                    )
            if nrow:
                norm_rows.append(nrow)
        if not norm_rows:
            return None
        data["rows"] = norm_rows
        if not data.get("n_cols"):
            data["n_cols"] = max(sum(c["colspan"] for c in r) for r in norm_rows)
        if data.get("table_style") not in ("full_grid", "open_sides", "booktabs"):
            data["table_style"] = "full_grid"
        if data.get("caption_align") not in ("left", "center"):
            data["caption_align"] = "center"
        return StructuredTableSpec.model_validate(data)
    except Exception:  # noqa: BLE001
        return None


def _detect_table_grid_and_annotate(
    crop_gray: np.ndarray,
    tbl_top_px: int,
    tbl_bot_px: int,
) -> tuple[np.ndarray, int | None, int | None, str | None, list[float] | None]:
    """Pure-CV morphological vertical/horizontal gridline counter + crisp numbered column/row ruler overlay.

    Measures exact physical leaf columns (`cv_n_cols`), proportional column widths (`cv_col_weights`),
    and row bands (`cv_n_rows`) on ruled tables (both `full_grid` and `open_sides`, including 2-col
    single-divider tables) and overlays numbered red column headers `1..N` and row markers `R1..M`
    in a clean margin strip so the VLM never miscounts wide merged tables!
    """
    ch, cw = crop_gray.shape[:2]
    y0 = max(0, min(ch - 10, tbl_top_px))
    y1 = max(y0 + 10, min(ch, tbl_bot_px))
    sub = crop_gray[y0:y1, :]
    sh_s, sw_s = sub.shape[:2]
    bgr = cv2.cvtColor(crop_gray, cv2.COLOR_GRAY2BGR)
    if sh_s < 24 or sw_s < 40:
        return bgr, None, None, None, None

    paper = float(np.percentile(sub, 92))
    ink = (sub.astype(np.float32) < max(60.0, paper - 22.0)).astype(np.uint8)

    # Detect horizontal rules (>= 14% of width to catch sub-header spans too!)
    h_k = max(18, int(0.14 * sw_s))
    h_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    h_open = cv2.morphologyEx(h_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_k, 1)))
    row_active = np.where(h_open.sum(axis=1) >= h_k)[0]
    h_groups: list[list[int]] = []
    for y in row_active:
        if not h_groups or y - h_groups[-1][-1] > max(4, int(0.015 * sh_s)):
            h_groups.append([int(y)])
        else:
            h_groups[-1].append(int(y))
    h_centers = [int(np.mean(g)) for g in h_groups]

    # Horizontal span of the table frame (from wide horizontal rules >= 45% width)
    wide_h = cv2.morphologyEx(
        h_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, int(0.45 * sw_s)), 1))
    )
    wide_xs = np.where(wide_h.any(axis=0))[0]
    if len(wide_xs) < 20:
        return bgr, None, None, None, None
    hx0, hx1 = int(wide_xs[0]), int(wide_xs[-1])

    # Detect vertical rules (>= 18% of table height)
    v_k = max(12, int(0.18 * sh_s))
    v_closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    v_open = cv2.morphologyEx(v_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_k)))
    col_active = np.where(v_open.sum(axis=0) >= v_k)[0]
    v_groups: list[list[int]] = []
    for x in col_active:
        if not v_groups or x - v_groups[-1][-1] > max(4, int(0.006 * sw_s)):
            v_groups.append([int(x)])
        else:
            v_groups[-1].append(int(x))
    v_centers = [int(np.mean(g)) for g in v_groups if (hx0 - 12) <= int(np.mean(g)) <= (hx1 + 12)]

    if len(v_centers) < 1:
        cv_style = "booktabs" if len(h_centers) >= 2 else None
        return bgr, None, (len(h_centers) - 1 if len(h_centers) >= 2 else None), cv_style, None

    has_left_border = abs(v_centers[0] - hx0) <= max(14, int(0.025 * sw_s))
    has_right_border = abs(v_centers[-1] - hx1) <= max(14, int(0.025 * sw_s))
    if has_left_border and has_right_border and len(v_centers) >= 3:
        cv_style = "full_grid"
        col_bounds = v_centers
    else:
        internal_v = [x for x in v_centers if (hx0 + 12) < x < (hx1 - 12)]
        if not internal_v:
            cv_style = "booktabs" if len(h_centers) >= 2 else None
            return bgr, None, (len(h_centers) - 1 if len(h_centers) >= 2 else None), cv_style, None
        cv_style = "open_sides"
        col_bounds = [hx0, *internal_v, hx1]

    cv_n_cols = len(col_bounds) - 1
    cv_n_rows = (len(h_centers) - 1) if len(h_centers) >= 2 else None
    if cv_n_cols < 2 or cv_n_cols > 40:
        return bgr, None, cv_n_rows, cv_style, None

    col_widths_px = [max(4.0, float(col_bounds[i + 1] - col_bounds[i])) for i in range(cv_n_cols)]
    min_cw = max(4.0, min(col_widths_px))
    cv_col_weights = [round(w / min_cw, 2) for w in col_widths_px]

    # Add a clean white top column-ruler banner (28px) & left row-ruler strip (34px) — ZERO overlap with table ink!
    top_bar_h = 28
    left_bar_w = 34
    canvas = np.full((ch + top_bar_h, cw + left_bar_w, 3), 255, dtype=np.uint8)
    canvas[top_bar_h:, left_bar_w:] = bgr

    # Draw numbered column indices `1 .. cv_n_cols` aligned strictly with every physical vertical interval
    for ci in range(cv_n_cols):
        cx0 = left_bar_w + col_bounds[ci]
        cx1 = left_bar_w + col_bounds[ci + 1]
        cx_mid = (cx0 + cx1) // 2
        cv2.line(canvas, (cx0, 0), (cx0, top_bar_h + y0), (190, 190, 240), 1)
        lbl = str(ci + 1)
        f_sc = 0.42 if (cx1 - cx0) >= 34 else 0.34
        tw_px = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, f_sc, 1)[0][0]
        cv2.putText(
            canvas,
            lbl,
            (max(cx0 + 1, cx_mid - tw_px // 2), 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            f_sc,
            (15, 15, 210),
            1,
            cv2.LINE_AA,
        )
    cv2.line(canvas, (left_bar_w + col_bounds[-1], 0), (left_bar_w + col_bounds[-1], top_bar_h + y0), (190, 190, 240), 1)

    # Draw row indices `R1 .. RM` along the left strip aligned with horizontal rules
    if cv_n_rows is not None and 2 <= cv_n_rows <= 60:
        for ri in range(cv_n_rows):
            ry0 = top_bar_h + y0 + h_centers[ri]
            ry1 = top_bar_h + y0 + h_centers[ri + 1]
            ry_mid = (ry0 + ry1) // 2 + 4
            cv2.line(canvas, (0, ry0), (left_bar_w + hx0, ry0), (220, 200, 190), 1)
            cv2.putText(
                canvas,
                f"R{ri + 1}",
                (4, min(canvas.shape[0] - 4, max(top_bar_h + 12, ry_mid))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (180, 40, 20),
                1,
                cv2.LINE_AA,
            )

    return canvas, cv_n_cols, cv_n_rows, cv_style, cv_col_weights


def _measure_table_cell_font_pt(
    crop_gray: np.ndarray,
    tbl_top_px: int,
    tbl_bot_px: int,
    px_per_pt: float,
) -> float | None:
    """Measure median glyph/em font size (pt) directly from cell-interior ink inside a table crop.

    Strips long horizontal/vertical table gridlines morphologically so only interior text glyphs
    contribute, then converts the 75th-percentile glyph height (robust to punctuation/radicals)
    to points.
    """
    if crop_gray is None or crop_gray.size == 0 or px_per_pt < 0.8:
        return None
    ch, _cw = crop_gray.shape[:2]
    y0 = max(0, min(ch - 10, tbl_top_px))
    y1 = max(y0 + 10, min(ch, tbl_bot_px))
    sub = crop_gray[y0:y1, :]
    sh_s, sw_s = sub.shape[:2]
    if sh_s < 20 or sw_s < 30:
        return None

    paper = float(np.percentile(sub, 92))
    ink = (sub.astype(np.float32) < max(60.0, paper - 24.0)).astype(np.uint8)
    # Strip horizontal & vertical rules before measuring glyph components
    h_rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(18, int(0.10 * sw_s)), 1)))
    v_rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, int(0.10 * sh_s)))))
    rule_mask = cv2.dilate(cv2.bitwise_or(h_rules, v_rules), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    glyph_ink = cv2.bitwise_and(ink, cv2.bitwise_not(rule_mask))
    # Lightly merge split CJK strokes into character-sized boxes
    k_merge = max(2, min(5, round(0.16 * px_per_pt)))
    merged = cv2.dilate(glyph_ink, cv2.getStructuringElement(cv2.MORPH_RECT, (k_merge, k_merge)))
    n_lbl, _labels, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

    min_h_px = max(4.0, 3.8 * px_per_pt)
    max_h_px = 13.0 * px_per_pt
    heights_pt: list[float] = []
    for i in range(1, n_lbl):
        bw_c = float(stats[i, cv2.CC_STAT_WIDTH])
        bh_c = float(stats[i, cv2.CC_STAT_HEIGHT])
        if min_h_px <= bh_c <= max_h_px and (0.25 * bh_c) <= bw_c <= (3.8 * bh_c):
            # Subtract dilation padding `(k_merge - 1)` to recover true ink glyph height
            true_h = max(3.0, bh_c - float(k_merge - 1))
            heights_pt.append(true_h / px_per_pt)

    if len(heights_pt) < 8:
        return None
    # 75th percentile suppresses tiny commas/dots/periods; 1.08 maps ink cap-height to CJK em-box
    est_pt = float(np.percentile(heights_pt, 75)) * 1.08
    return round(max(5.6, min(9.6, est_pt)), 1)


def extract_complex_table_from_scan(
    scan_gray: np.ndarray,
    bbox_bp: tuple[float, float, float, float],
    page_w_bp: float,
    page_h_bp: float,
    vlm_config: VLMConfig,
    *,
    caption_hint: str = "",
    note_hint: str = "",
) -> StructuredTableSpec | None:
    """High-res 300-DPI table crop + CV gridline ruler -> VLM structured JSON -> deterministic grid validation + repair."""
    if not vlm_is_configured(vlm_config) or scan_gray.size == 0:
        return None

    sh, sw = scan_gray.shape[:2]
    sx = sw / max(page_w_bp, 1.0)
    sy = sh / max(page_h_bp, 1.0)
    bx0, by0, bx1, by1 = bbox_bp

    # Pad above to catch table caption, keep bottom pad tight (+6pt) so we NEVER swallow trailing body paragraphs!
    px0 = max(0, int((bx0 - 10.0) * sx))
    px1 = min(sw, int((bx1 + 10.0) * sx))
    py0 = max(0, int((by0 - 26.0) * sy))
    py1 = min(sh, int((by1 + 6.0) * sy))
    if px1 - px0 < 30 or py1 - py0 < 24:
        return None

    raw_crop = scan_gray[py0:py1, px0:px1]
    tbl_top_rel = max(0, int((by0 - 4.0) * sy) - py0)
    tbl_bot_rel = min(raw_crop.shape[0], int((by1 + 4.0) * sy) - py0)
    cw, ch = raw_crop.shape[1], raw_crop.shape[0]
    # Ensure crisp width (~1600px, max 1.8x upscale) so 6pt vertical CJK characters are crystal clear
    target_w = min(1800, max(cw, min(1600, round(cw * 1.6))))
    scale = target_w / float(cw) if abs(target_w - cw) > 20 else 1.0
    if abs(scale - 1.0) > 1e-3:
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        crop_rs = cv2.resize(raw_crop, (target_w, max(32, round(ch * scale))), interpolation=interp)
        tbl_top_rel = round(tbl_top_rel * scale)
        tbl_bot_rel = round(tbl_bot_rel * scale)
    else:
        crop_rs = raw_crop

    crop_bgr, cv_n_cols, cv_n_rows, cv_style, cv_col_weights = _detect_table_grid_and_annotate(
        crop_rs, tbl_top_rel, tbl_bot_rel
    )
    measured_font_pt = _measure_table_cell_font_pt(crop_rs, tbl_top_rel, tbl_bot_rel, px_per_pt=sy * scale)

    hint_lines: list[str] = []
    if caption_hint or note_hint:
        hint_lines.append(f"OCR hints (verify directly on crop!): caption={caption_hint!r}, note={note_hint!r}")
    if cv_n_cols is not None:
        hint_lines.append(
            f"OBJECTIVE PHYSICAL GRIDLINE MEASUREMENT (numbered red ruler along top/left of image!): "
            f"EXACT leaf columns = {cv_n_cols} (columns 1 through {cv_n_cols}!), "
            + (f"detected horizontal row bands = {cv_n_rows} (R1..R{cv_n_rows}), " if cv_n_rows else "")
            + (f"outer border style = `{cv_style}`." if cv_style else "")
            + f" You MUST set `n_cols: {cv_n_cols}` and account for EVERY SINGLE COLUMN 1..{cv_n_cols} from left to right (do NOT drop the rightmost columns or misalign data rows!)."
        )
    hint_block = ("\n".join(hint_lines) + "\n") if hint_lines else ""

    from .prompts import build_table_extract_prompt, build_table_repair_prompt

    prompt = build_table_extract_prompt(
        hint_block=hint_block,
        cv_n_cols=cv_n_cols,
        cv_style=cv_style,
    )

    raw = call_mllm_vision(prompt, [crop_bgr], vlm_config, max_tokens=8192, temperature=0.0)
    spec = _parse_table_json(raw or "")
    if spec is None:
        return None

    # Fill missing caption from hint; drop non-caption prose intro sentences ending in `:`/`：`
    cap_clean = spec.caption.strip()
    if len(cap_clean) >= 14 and cap_clean[-1] in ("：", ":"):
        cap_clean = ""
    if not cap_clean and caption_hint.strip():
        cand_h = caption_hint.strip()
        if not (len(cand_h) >= 14 and cand_h[-1] in ("：", ":")):
            cap_clean = cand_h
    clean_note = spec.note.strip()
    if clean_note and clean_note[-1] in ("，", ",", "、", "：", ":", "（", "("):
        clean_note = ""
    if not clean_note and note_hint.strip():
        clean_note = note_hint.strip()
    updates: dict[str, Any] = {"caption": cap_clean, "note": clean_note}
    if cv_style in ("full_grid", "open_sides", "booktabs"):
        updates["table_style"] = cv_style
    if cv_col_weights and len(cv_col_weights) == spec.n_cols:
        updates["col_weights"] = cv_col_weights
    if measured_font_pt is not None:
        updates["measured_font_pt"] = measured_font_pt
    spec = spec.model_copy(update=updates)

    ok, errs = validate_table_grid(spec)
    # Also trigger targeted repair if VLM miscounted physical gridline columns (`cv_n_cols`) or dropped rows!
    if cv_n_cols is not None and cv_n_cols >= 3 and spec.n_cols != cv_n_cols:
        ok = False
        errs.insert(
            0,
            f"COLUMN COUNT MISMATCH: Physical vertical gridlines measure EXACTLY {cv_n_cols} columns (labeled 1..{cv_n_cols} in red at top of image), but your JSON set n_cols={spec.n_cols}! Recount columns 1..{cv_n_cols} carefully (check rightmost columns & leftmost row-label columns)!",
        )
    if cv_n_rows is not None and cv_n_rows >= 3 and len(spec.rows) < cv_n_rows:
        ok = False
        errs.append(
            f"ROW COUNT MISMATCH: Physical horizontal gridlines measure {cv_n_rows} row bands (R1..R{cv_n_rows}), but your JSON only has {len(spec.rows)} rows! Check if a header cell's rowspan spilled into the first data row!"
        )

    if not ok:
        repair_prompt = build_table_repair_prompt(
            errs=errs,
            target_cols=cv_n_cols or spec.n_cols,
            prev_json=spec.model_dump_json(),
        )
        raw_fix = call_mllm_vision(repair_prompt, [crop_bgr], vlm_config, max_tokens=8192, temperature=0.0)
        fixed = _parse_table_json(raw_fix or "")
        if fixed is not None:
            fix_updates: dict[str, Any] = {}
            if not fixed.caption.strip() and spec.caption.strip():
                fix_updates["caption"] = spec.caption
            elif len(fixed.caption.strip()) >= 14 and fixed.caption.strip()[-1] in ("：", ":"):
                fix_updates["caption"] = ""
            fn_clean = fixed.note.strip()
            if fn_clean and fn_clean[-1] in ("，", ",", "、", "：", ":", "（", "("):
                fn_clean = ""
            fix_updates["note"] = fn_clean
            if cv_style in ("full_grid", "open_sides", "booktabs"):
                fix_updates["table_style"] = cv_style
            if cv_col_weights and len(cv_col_weights) == fixed.n_cols:
                fix_updates["col_weights"] = cv_col_weights
            if measured_font_pt is not None:
                fix_updates["measured_font_pt"] = measured_font_pt
            fixed = fixed.model_copy(update=fix_updates)
            if cv_style in ("full_grid", "open_sides", "booktabs"):
                fixed = fixed.model_copy(update={"table_style": cv_style})  # type: ignore[arg-type]
            ok2, errs2 = validate_table_grid(fixed)
            col_ok2 = cv_n_cols is None or fixed.n_cols == cv_n_cols
            col_ok1 = cv_n_cols is None or spec.n_cols == cv_n_cols
            if (col_ok2 and not col_ok1) or ok2 or len(errs2) < len(errs):
                spec = fixed

    return repair_table_grid_deterministic(spec)
