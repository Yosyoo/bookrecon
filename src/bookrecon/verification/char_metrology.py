"""Character-level source box measurement and spatial error-signature diagnosis (V17.4).

Upgrades source character positioning from uniform line-box division (`estimated_from_line_box`)
to physical connected-component + projection-profile glyph segmentation (`measured`) whenever
the scan line cleanly resolves character intervals, and extracts diagnostic spatial error
signatures (`uniform_dx`, `intra_line_dx_slope`, `vertical_dy_slope`, `first_line_indent_dx`,
`latin_step_dx`) for deterministic error attribution.
"""

from __future__ import annotations

import math
from statistics import median
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel

CharPositionKind = Literal["measured", "estimated_from_line_box"]


class MeasuredCharBox(BaseModel):
    """Physical (or explicitly marked estimated) bounding box of one source character in PDF points."""

    char: str
    x0_pt: float
    y0_pt: float
    x1_pt: float
    y1_pt: float
    cx_pt: float
    cy_pt: float
    kind: CharPositionKind = "measured"


class CharAlignmentPair(BaseModel):
    """One matched `(source, render)` character position pair for residual signature analysis."""

    char: str
    src_cx_pt: float
    src_cy_pt: float
    ren_cx_pt: float
    ren_cy_pt: float
    line_index: int = 0
    x_offset_in_line_pt: float = 0.0
    is_paragraph_first_line: bool = False
    is_line_end: bool = False


class CharErrorSignature(BaseModel):
    """Diagnostic decomposition of character-level `(dx, dy)` residuals across a page."""

    sample_count: int = 0
    uniform_dx_pt: float | None = None
    uniform_dy_pt: float | None = None
    intra_line_dx_slope: float | None = None  # pt error per pt along a line (tracking/font-width)
    vertical_dy_slope: float | None = None  # pt error per pt down the page (leading drift)
    first_line_extra_dx_pt: float | None = None  # paragraph first-line indent error
    latin_abs_dx_excess_pt: float | None = None  # Latin vs CJK horizontal error step
    line_end_jump_pt: float | None = None  # extra error at line endings (wrap/width)


def _segment_line_glyph_intervals_px(
    line_gray: np.ndarray,
    expected_count: int,
    *,
    expected_cjk_ratio: float = 0.7,
) -> list[tuple[int, int]] | None:
    """Segment a single grayscale text line into ordered `(x0_px, x1_px)` physical glyph intervals.

    Handles:
      - CJK split radicals (e.g. left-right components separated by 1-2px whitespace) by merging
        adjacent sub-components whose combined span fits within `1.12 * expected_pitch_px`.
      - Touching glyph pairs by splitting intervals wider than `1.65 * expected_pitch_px` at
        their deepest interior vertical-projection valley.
    """
    if line_gray.size == 0 or expected_count <= 0:
        return None
    lh, lw = line_gray.shape[:2]
    if lh < 4 or lw < 4:
        return None

    p5, p95 = float(np.percentile(line_gray, 5)), float(np.percentile(line_gray, 95))
    if p95 - p5 < 18.0:
        return None

    thresh_val, _ = cv2.threshold(line_gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    eff_t = min(float(thresh_val), max(110.0, p95 - 20.0))
    bw = (line_gray <= eff_t).astype(np.uint8)
    col_proj = bw.sum(axis=0)
    if int(col_proj.sum()) < max(6, expected_count * 2):
        return None

    # Raw horizontal ink intervals
    active = col_proj > 0
    diff = np.diff(np.concatenate(([0], active.astype(np.int8), [0])))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    raw: list[list[int]] = [[int(s), int(e)] for s, e in zip(starts, ends, strict=False) if e > s]
    if not raw:
        return None

    # Expected nominal character pitch in pixels
    expected_pitch = float(lw) / max(1.0, float(expected_count))
    max_merged_w = max(4.0, expected_pitch * (1.14 if expected_cjk_ratio >= 0.5 else 0.92))
    max_merge_gap = max(1.0, expected_pitch * 0.34)

    # Pass 1: Merge CJK left/right radicals and diacritic fragments when we have MORE intervals than chars
    merged: list[list[int]] = [raw[0]]
    for seg in raw[1:]:
        prev = merged[-1]
        gap = seg[0] - prev[1]
        comb_w = seg[1] - prev[0]
        if gap <= max_merge_gap and comb_w <= max_merged_w and len(raw) > expected_count:
            prev[1] = seg[1]
        else:
            merged.append(seg)

    # Pass 2: Split wide touching glyph runs at interior vertical projection minima
    split_thresh = max(6.0, expected_pitch * 1.68)
    final_segs: list[tuple[int, int]] = []
    for x0, x1 in merged:
        w_seg = x1 - x0
        if w_seg > split_thresh and len(merged) < expected_count:
            k_parts = max(2, min(6, round(w_seg / max(expected_pitch, 1.0))))
            cur_x = x0
            for p_idx in range(1, k_parts):
                target_x = x0 + round(p_idx * w_seg / k_parts)
                win_lo = max(cur_x + 2, target_x - max(2, round(expected_pitch * 0.28)))
                win_hi = min(x1 - 2, target_x + max(2, round(expected_pitch * 0.28)))
                if win_hi > win_lo:
                    cut = win_lo + int(np.argmin(col_proj[win_lo : win_hi + 1]))
                else:
                    cut = target_x
                if cut > cur_x:
                    final_segs.append((cur_x, cut))
                    cur_x = cut
            if x1 > cur_x:
                final_segs.append((cur_x, x1))
        else:
            final_segs.append((x0, x1))

    # Iterative radical merge if still slightly over-segmented
    while len(final_segs) > expected_count and len(final_segs) >= 2:
        best_i = -1
        best_cost = 1e9
        for i in range(len(final_segs) - 1):
            comb = final_segs[i + 1][1] - final_segs[i][0]
            gap = final_segs[i + 1][0] - final_segs[i][1]
            cost = comb + 1.5 * gap
            if comb <= max_merged_w * 1.25 and cost < best_cost:
                best_cost = cost
                best_i = i
        if best_i < 0:
            break
        final_segs[best_i : best_i + 2] = [(final_segs[best_i][0], final_segs[best_i + 1][1])]

    if len(final_segs) != expected_count:
        return None
    return final_segs


def measure_line_char_boxes(
    scan_gray: np.ndarray,
    line_bbox_bp: tuple[float, float, float, float],
    text: str,
    *,
    page_width_bp: float,
    page_height_bp: float,
) -> list[MeasuredCharBox]:
    """Measure physical character boxes along one scanned line, with honest fallback if unresolvable."""
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return []

    x0_bp, y0_bp, x1_bp, y1_bp = (float(v) for v in line_bbox_bp)
    h_img, w_img = scan_gray.shape[:2]
    sx = w_img / max(page_width_bp, 1.0)
    sy = h_img / max(page_height_bp, 1.0)

    px0 = max(0, min(w_img - 1, math.floor(x0_bp * sx)))
    py0 = max(0, min(h_img - 1, math.floor(y0_bp * sy)))
    px1 = max(px0 + 1, min(w_img, math.ceil(x1_bp * sx)))
    py1 = max(py0 + 1, min(h_img, math.ceil(y1_bp * sy)))
    crop = scan_gray[py0:py1, px0:px1]

    cjk_count = sum(1 for ch in chars if ord(ch) > 127)
    segs = _segment_line_glyph_intervals_px(
        crop,
        len(chars),
        expected_cjk_ratio=cjk_count / max(len(chars), 1),
    )

    cy_default = 0.5 * (y0_bp + y1_bp)
    if segs is not None:
        boxes: list[MeasuredCharBox] = []
        for ch, (gx0, gx1) in zip(chars, segs, strict=False):
            cx0 = (px0 + gx0) / sx
            cx1 = (px0 + gx1) / sx
            boxes.append(
                MeasuredCharBox(
                    char=ch,
                    x0_pt=round(cx0, 2),
                    y0_pt=round(y0_bp, 2),
                    x1_pt=round(cx1, 2),
                    y1_pt=round(y1_bp, 2),
                    cx_pt=round(0.5 * (cx0 + cx1), 2),
                    cy_pt=round(cy_default, 2),
                    kind="measured",
                )
            )
        return boxes

    # Honest proportional width fallback (CJK=1.0, ASCII=0.55) explicitly marked as estimated
    weights = [1.0 if ord(ch) > 127 else 0.55 for ch in chars]
    total_w = sum(weights) or 1.0
    line_w = max(1.0, x1_bp - x0_bp)
    cur_x = x0_bp
    est: list[MeasuredCharBox] = []
    for ch, wt in zip(chars, weights, strict=False):
        cw = line_w * (wt / total_w)
        est.append(
            MeasuredCharBox(
                char=ch,
                x0_pt=round(cur_x, 2),
                y0_pt=round(y0_bp, 2),
                x1_pt=round(cur_x + cw, 2),
                y1_pt=round(y1_bp, 2),
                cx_pt=round(cur_x + 0.5 * cw, 2),
                cy_pt=round(cy_default, 2),
                kind="estimated_from_line_box",
            )
        )
        cur_x += cw
    return est


def _ols_slope(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 4:
        return None
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    var_x = float(np.var(x_arr))
    if var_x < 1e-4:
        return None
    cov = float(np.mean((x_arr - x_arr.mean()) * (y_arr - y_arr.mean())))
    return cov / var_x


def analyze_char_error_signatures(pairs: list[CharAlignmentPair]) -> CharErrorSignature:
    """Decompose matched character `(dx, dy)` errors into interpretable typographic signatures."""
    if not pairs:
        return CharErrorSignature(sample_count=0)

    dxs = [p.ren_cx_pt - p.src_cx_pt for p in pairs]
    dys = [p.ren_cy_pt - p.src_cy_pt for p in pairs]

    # Per-line intra-line horizontal error slope (captures font width / tracking drift)
    by_line: dict[int, list[CharAlignmentPair]] = {}
    for p in pairs:
        by_line.setdefault(p.line_index, []).append(p)
    line_slopes: list[float] = []
    for l_pairs in by_line.values():
        if len(l_pairs) >= 5:
            sl = _ols_slope(
                [p.x_offset_in_line_pt for p in l_pairs],
                [p.ren_cx_pt - p.src_cx_pt for p in l_pairs],
            )
            if sl is not None:
                line_slopes.append(sl)
    intra_slope = round(float(median(line_slopes)), 5) if line_slopes else None

    # Vertical baseline drift slope across page height (captures leading pitch error)
    vert_slope_raw = _ols_slope([p.src_cy_pt for p in pairs], dys)
    vert_slope = round(float(vert_slope_raw), 5) if vert_slope_raw is not None else None

    # Paragraph first-line extra horizontal offset (captures 2em vs 0em indent error)
    first_dxs = [p.ren_cx_pt - p.src_cx_pt for p in pairs if p.is_paragraph_first_line]
    cont_dxs = [p.ren_cx_pt - p.src_cx_pt for p in pairs if not p.is_paragraph_first_line]
    first_extra = (
        round(float(median(first_dxs) - median(cont_dxs)), 2)
        if len(first_dxs) >= 3 and len(cont_dxs) >= 5
        else None
    )

    # Latin / digit vs CJK horizontal step error
    latin_abs = [abs(p.ren_cx_pt - p.src_cx_pt) for p in pairs if ord(p.char) <= 127]
    cjk_abs = [abs(p.ren_cx_pt - p.src_cx_pt) for p in pairs if ord(p.char) > 127]
    latin_excess = (
        round(float(median(latin_abs) - median(cjk_abs)), 2)
        if len(latin_abs) >= 4 and len(cjk_abs) >= 4
        else None
    )

    # Line-end jump error (captures width / wrap boundary divergence)
    end_err = [math.hypot(p.ren_cx_pt - p.src_cx_pt, p.ren_cy_pt - p.src_cy_pt) for p in pairs if p.is_line_end]
    mid_err = [
        math.hypot(p.ren_cx_pt - p.src_cx_pt, p.ren_cy_pt - p.src_cy_pt) for p in pairs if not p.is_line_end
    ]
    end_jump = (
        round(float(median(end_err) - median(mid_err)), 2)
        if len(end_err) >= 3 and len(mid_err) >= 6
        else None
    )

    return CharErrorSignature(
        sample_count=len(pairs),
        uniform_dx_pt=round(float(median(dxs)), 2),
        uniform_dy_pt=round(float(median(dys)), 2),
        intra_line_dx_slope=intra_slope,
        vertical_dy_slope=vert_slope,
        first_line_extra_dx_pt=first_extra,
        latin_abs_dx_excess_pt=latin_excess,
        line_end_jump_pt=end_jump,
    )
