"""Low-cost, content-agnostic page layout feature extraction for whole-book page-type discovery.

Extracts pure geometric, spatial-distribution, line-rhythm, and visual-structure descriptors
at ~72 DPI (~5 ms/page on CPU) so an entire 400+ page book can be profiled in a few seconds
without OCR, without book-title priors, and without page-number heuristics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
from pydantic import BaseModel, Field

_V_BINS = 8
_H_BINS = 6


class PageLayoutFeatures(BaseModel):
    """Content-agnostic visual & geometric layout descriptor for one scanned book page."""

    page_number: int
    width_bp: float
    height_bp: float
    aspect_ratio: float = 0.72

    # Margin & frame geometry (fractions of page size)
    margin_left_frac: float = 0.12
    margin_right_frac: float = 0.12
    margin_top_frac: float = 0.10
    margin_bottom_frac: float = 0.10
    content_width_frac: float = 0.76
    content_height_frac: float = 0.80

    # Ink density & whitespace topology
    ink_ratio: float = 0.0
    is_blank: bool = False
    top_whitespace_frac: float = 0.10
    bottom_whitespace_frac: float = 0.10
    max_internal_gap_frac: float = 0.0
    vertical_bins: list[float] = Field(default_factory=lambda: [0.0] * _V_BINS)
    horizontal_bins: list[float] = Field(default_factory=lambda: [0.0] * _H_BINS)

    # Text-line & rhythm statistics
    line_count: int = 0
    median_line_height_frac: float = 0.0
    line_height_iqr_frac: float = 0.0
    median_line_pitch_frac: float = 0.0
    line_width_median_frac: float = 0.0
    line_width_iqr_frac: float = 0.0
    centered_line_frac: float = 0.0
    right_edge_consistency: float = 0.0
    left_indent_variety: float = 0.0
    short_line_frac: float = 0.0

    # Structural visual cues (pure CV, language- & content-agnostic)
    has_header_band: bool = False
    has_footer_band: bool = False
    has_header_rule: bool = False
    horizontal_rule_count: int = 0
    vertical_rule_count: int = 0
    grid_intersection_count: int = 0
    has_table_grid: bool = False
    table_dominance_score: float = 0.0
    body_text_flow_frac: float = 0.0
    large_nontext_area_frac: float = 0.0
    two_column_valley_score: float = 0.0
    leader_dot_line_frac: float = 0.0
    ragged_indented_score: float = 0.0

    def to_feature_vector(self, *, mirror_invariant: bool = True) -> np.ndarray:
        """Convert descriptor into a fixed-length numeric vector for unsupervised clustering.

        When `mirror_invariant=True`, odd/even mirrored left/right margins and horizontal bins
        are symmetrized so recto and verso body pages cluster together naturally.
        """
        m_min = min(self.margin_left_frac, self.margin_right_frac)
        m_max = max(self.margin_left_frac, self.margin_right_frac)
        m_asym = abs(self.margin_left_frac - self.margin_right_frac)

        h_bins = list(self.horizontal_bins)
        if len(h_bins) != _H_BINS:
            h_bins = (h_bins + [0.0] * _H_BINS)[:_H_BINS]
        if mirror_invariant:
            # Pair outer/mid/inner horizontal bands so odd/even parity does not split identical templates.
            h_feat = [
                0.5 * (h_bins[i] + h_bins[_H_BINS - 1 - i]) for i in range(_H_BINS // 2)
            ] + [
                abs(h_bins[i] - h_bins[_H_BINS - 1 - i]) for i in range(_H_BINS // 2)
            ]
        else:
            h_feat = h_bins

        v_bins = list(self.vertical_bins)
        if len(v_bins) != _V_BINS:
            v_bins = (v_bins + [0.0] * _V_BINS)[:_V_BINS]

        vec = [
            # Frame & whitespace (weighted cleanly via z-scoring in clustering)
            m_min if mirror_invariant else self.margin_left_frac,
            m_max if mirror_invariant else self.margin_right_frac,
            m_asym,
            self.margin_top_frac,
            self.margin_bottom_frac,
            self.content_width_frac,
            self.content_height_frac,
            min(0.40, self.ink_ratio),
            self.top_whitespace_frac,
            self.bottom_whitespace_frac,
            self.max_internal_gap_frac,
            # Line rhythm
            math.log1p(max(0, self.line_count)) / 4.2,
            self.median_line_height_frac * 20.0,
            self.line_height_iqr_frac * 25.0,
            self.median_line_pitch_frac * 15.0,
            self.line_width_median_frac,
            self.line_width_iqr_frac,
            self.centered_line_frac,
            self.right_edge_consistency,
            self.left_indent_variety,
            self.short_line_frac,
            # Structural signals
            1.0 if self.has_header_band else 0.0,
            1.0 if self.has_footer_band else 0.0,
            1.0 if self.has_header_rule else 0.0,
            min(1.0, self.horizontal_rule_count / 6.0),
            min(1.0, self.vertical_rule_count / 4.0),
            min(1.0, self.grid_intersection_count / 12.0),
            1.0 if self.has_table_grid else 0.0,
            self.table_dominance_score,
            self.body_text_flow_frac,
            min(1.0, self.large_nontext_area_frac * 2.5),
            self.two_column_valley_score,
            self.leader_dot_line_frac,
            self.ragged_indented_score,
            # Spatial occupancy distributions
            *v_bins,
            *h_feat,
        ]
        return np.asarray(vec, dtype=np.float64)


def _binarize_page(gray: np.ndarray) -> np.ndarray:
    """Robustly binarize a grayscale scan (ink=1, paper=0), separating true dark print from light watermarks."""
    if gray.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    h, w = gray.shape[:2]
    # Trim 1.5% scanner border edge before measuring page background/ink quantiles.
    bx = max(1, round(w * 0.015))
    by = max(1, round(h * 0.015))
    interior = gray[by : max(by + 1, h - by), bx : max(bx + 1, w - bx)]
    if interior.size == 0:
        return np.zeros((h, w), dtype=np.uint8)
    p_dark = float(np.percentile(interior, 0.3))
    p_paper = float(np.percentile(interior, 95))
    # True blank page (or watermark-only blank page): even the darkest 0.3% of pixels lack real dark print ink.
    if (p_paper - p_dark < 22.0 and p_dark > 195.0) or (p_dark > 152.0 and float(np.mean(interior < 135)) < 0.0004):
        return np.zeros((h, w), dtype=np.uint8)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    thresh_val, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # Guard against low-contrast diagonal watermarks (gray ~165..225) pulling Otsu threshold too high:
    # cap threshold relative to dark-ink mode so faint gray watermarks stay paper=0.
    dark_cap = max(125.0, min(172.0, p_dark + 0.48 * (p_paper - p_dark)))
    eff_thresh = min(float(thresh_val), max(120.0, p_paper - 22.0), dark_cap)
    bw = (blur <= eff_thresh).astype(np.uint8)
    bw[:by, :] = 0
    bw[h - by :, :] = 0
    bw[:, :bx] = 0
    bw[:, w - bx :] = 0
    return bw


def _extract_horizontal_bands(
    row_proj: np.ndarray,
    min_ink_cols: int,
    *,
    max_single_line_px: int = 32,
) -> list[tuple[int, int]]:
    """Extract contiguous horizontal ink bands `(y0, y1)`, splitting fused multi-line blocks at valleys."""
    active = row_proj >= min_ink_cols
    if not np.any(active):
        return []
    diff = np.diff(np.concatenate(([0], active.astype(np.int8), [0])))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    raw = [(int(s), int(e)) for s, e in zip(starts, ends, strict=False) if e > s]

    out: list[tuple[int, int]] = []
    for s, e in raw:
        bh = e - s
        if bh <= max_single_line_px:
            out.append((s, e))
            continue
        # Sub-split fused tightly-spaced text blocks at deep local minima (< 25% of block peak)
        sub = row_proj[s:e].astype(np.float64)
        peak = float(sub.max())
        if peak <= 0.0:
            out.append((s, e))
            continue
        sub_active = sub >= max(float(min_ink_cols), 0.22 * peak)
        sdiff = np.diff(np.concatenate(([0], sub_active.astype(np.int8), [0])))
        ss = np.where(sdiff == 1)[0]
        se = np.where(sdiff == -1)[0]
        sub_bands = [(s + int(a), s + int(b)) for a, b in zip(ss, se, strict=False) if b - a >= 2]
        if len(sub_bands) >= 2:
            out.extend(sub_bands)
        else:
            out.append((s, e))
    return out


def _detect_rules(bw: np.ndarray) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """Detect long horizontal `(y, x0, x1)` and vertical `(x, y0, y1)` rules via morphology."""
    h, w = bw.shape[:2]
    min_hw = max(20, int(w * 0.22))
    min_vh = max(24, int(h * 0.06))

    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (min_hw, 1))
    h_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk)
    h_rules: list[tuple[int, int, int]] = []
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(h_mask, connectivity=8)
    for i in range(1, n_lbl):
        x, y, rw, rh, _ = stats[i]
        if rw >= min_hw and rh <= max(4, int(h * 0.0065)):
            h_rules.append((int(y + rh // 2), int(x), int(x + rw)))

    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_vh))
    v_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk)
    v_rules: list[tuple[int, int, int]] = []
    n_vl, _, vstats, _ = cv2.connectedComponentsWithStats(v_mask, connectivity=8)
    for i in range(1, n_vl):
        x, y, rw, rh, _ = vstats[i]
        if rh >= min_vh and rw <= max(6, int(w * 0.012)):
            v_rules.append((int(x + rw // 2), int(y), int(y + rh)))

    return h_rules, v_rules


def _estimate_large_nontext_frac(bw: np.ndarray) -> float:
    """Estimate fraction of page area occupied by large non-text figures/illustrations."""
    h, w = bw.shape[:2]
    page_area = float(max(1, h * w))
    # Close small gaps inside illustrations/diagrams while keeping text lines thin.
    k = max(3, round(min(h, w) * 0.008))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    total = 0.0
    for i in range(1, n_lbl):
        _, _, cw, ch, area = stats[i]
        # Non-text graphics are tall (> 4.5% page height) AND wide (> 12% page width)
        # with moderate bounding-box fill (rejecting giant page frames or thin single text lines).
        if ch >= 0.045 * h and cw >= 0.12 * w:
            box_area = float(cw * ch)
            fill = float(area) / max(box_area, 1.0)
            if 0.06 <= fill <= 0.92 and box_area <= 0.72 * page_area:
                total += box_area
    return min(1.0, total / page_area)


def _detect_leader_dot_line(line_crop: np.ndarray) -> bool:
    """Detect whether a single text line contains a horizontal leader run (dots/dashes -> TOC)."""
    lh, lw = line_crop.shape[:2]
    if lw < 40 or lh < 3:
        return False
    col_proj = line_crop.sum(axis=0) > 0
    # Leader lines have alternating tiny ink pulses and short gaps spanning >= 15% of line width,
    # concentrated in the middle-to-right portion of the line.
    mid = col_proj[int(lw * 0.25) : int(lw * 0.92)]
    if mid.size < 20:
        return False
    transitions = int(np.sum(np.abs(np.diff(mid.astype(np.int8)))))
    # Also verify dot/dash height is small compared to full line height in the leader zone.
    if transitions < 16:
        return False
    # Check runs of ink inside `mid`: leader dots are narrow (1..4 px at 72 DPI) and regular.
    diff = np.diff(np.concatenate(([0], mid.astype(np.int8), [0])))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    run_lens = ends - starts
    if run_lens.size < 8:
        return False
    tiny_runs = int(np.sum(run_lens <= max(3, round(lh * 0.35))))
    return (tiny_runs / float(run_lens.size)) >= 0.65


def extract_page_layout_features(
    gray: np.ndarray,
    *,
    page_number: int,
    width_bp: float,
    height_bp: float,
) -> PageLayoutFeatures:
    """Extract content-agnostic layout features from a grayscale page image (scale-normalized to ~96 DPI)."""
    if gray.size > 0 and width_bp > 10.0 and height_bp > 10.0:
        target_w = max(120, round(width_bp * 96.0 / 72.0))
        target_h = max(160, round(height_bp * 96.0 / 72.0))
        ch, cw = gray.shape[:2]
        # Normalize high-DPI target scans (e.g. 240/300 DPI) to the same 96-DPI domain used by discovery
        if cw > int(target_w * 1.25) or ch > int(target_h * 1.25):
            gray = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
    h, w = gray.shape[:2]
    aspect = float(width_bp / max(height_bp, 1.0))
    bw = _binarize_page(gray)
    ink_ratio = float(bw.mean())

    # Vertical and horizontal normalized occupancy bins
    v_bins: list[float] = []
    for i in range(_V_BINS):
        y0 = round(i * h / _V_BINS)
        y1 = max(y0 + 1, round((i + 1) * h / _V_BINS))
        v_bins.append(round(float(bw[y0:y1, :].mean()), 5))
    h_bins: list[float] = []
    for i in range(_H_BINS):
        x0 = round(i * w / _H_BINS)
        x1 = max(x0 + 1, round((i + 1) * w / _H_BINS))
        h_bins.append(round(float(bw[:, x0:x1].mean()), 5))

    is_blank = ink_ratio < 0.0025
    if is_blank:
        return PageLayoutFeatures(
            page_number=page_number,
            width_bp=round(width_bp, 2),
            height_bp=round(height_bp, 2),
            aspect_ratio=round(aspect, 4),
            margin_left_frac=0.5,
            margin_right_frac=0.5,
            margin_top_frac=0.5,
            margin_bottom_frac=0.5,
            content_width_frac=0.0,
            content_height_frac=0.0,
            ink_ratio=round(ink_ratio, 6),
            is_blank=True,
            top_whitespace_frac=1.0,
            bottom_whitespace_frac=1.0,
            max_internal_gap_frac=1.0,
            vertical_bins=v_bins,
            horizontal_bins=h_bins,
        )

    # Bounding content frame via robust 1st/99th percentile ink coordinates
    ys, xs = np.nonzero(bw)
    x_min, x_max = float(np.percentile(xs, 1)), float(np.percentile(xs, 99))
    y_min, y_max = float(np.percentile(ys, 1)), float(np.percentile(ys, 99))
    margin_l = max(0.0, min(0.5, x_min / w))
    margin_r = max(0.0, min(0.5, (w - x_max) / w))
    margin_t = max(0.0, min(0.5, y_min / h))
    margin_b = max(0.0, min(0.5, (h - y_max) / h))
    content_w = max(0.0, (x_max - x_min) / w)
    content_h = max(0.0, (y_max - y_min) / h)

    # Detect rules and actual grid intersections (distinguishing real full-page tables from
    # ordinary prose pages that merely contain a local flowchart or boxed illustration!)
    h_rules, v_rules = _detect_rules(bw)
    has_header_rule = any(ry <= 0.14 * h and (rx1 - rx0) >= 0.45 * w for ry, rx0, rx1 in h_rules)
    body_h_rules = [r for r in h_rules if 0.12 * h <= r[0] <= 0.90 * h]
    body_v_rules = [r for r in v_rules if r[2] >= 0.12 * h and r[1] <= 0.90 * h]

    # Count genuine H x V grid intersections inside the body zone
    tol_px = max(4, round(min(h, w) * 0.008))
    grid_intersections = 0
    for hy, hx0, hx1 in body_h_rules:
        for vx, vy0, vy1 in body_v_rules:
            if (hx0 - tol_px) <= vx <= (hx1 + tol_px) and (vy0 - tol_px) <= hy <= (vy1 + tol_px):
                grid_intersections += 1

    # Estimate vertical span covered by body grid rules
    rule_y_coords = [r[0] for r in body_h_rules] + [r[1] for r in body_v_rules] + [r[2] for r in body_v_rules]
    rule_span_frac = (max(rule_y_coords) - min(rule_y_coords)) / max(h, 1.0) if len(rule_y_coords) >= 2 else 0.0
    wide_body_h_rules = [r for r in body_h_rules if (r[2] - r[1]) >= 0.45 * w]

    # Extract horizontal line bands (mild horizontal dilation connects characters in a line)
    dil_w = max(3, round(w * 0.012))
    line_mask = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (dil_w, 1)))
    row_proj = line_mask.sum(axis=1)
    bands = _extract_horizontal_bands(
        row_proj,
        min_ink_cols=max(3, int(w * 0.012)),
        max_single_line_px=max(12, round(h * 0.032)),
    )

    # Identify header and footer bands
    has_header_band = any(b1 <= 0.115 * h and (b1 - b0) <= 0.045 * h for b0, b1 in bands)
    has_footer_band = any(b0 >= 0.885 * h and (b1 - b0) <= 0.045 * h for b0, b1 in bands)

    # Body-zone bands (exclude header/footer margin bands and tiny 1px rule bands)
    body_bands = [
        (b0, b1)
        for b0, b1 in bands
        if b0 >= 0.095 * h
        and b1 <= 0.905 * h
        and (b1 - b0) >= max(2, round(h * 0.004))
    ]

    # Measure text-like lines (filter out very tall graphics bands)
    text_lines: list[tuple[int, int, int, int]] = []  # (x0, y0, x1, y1)
    leader_hits = 0
    for b0, b1 in body_bands:
        bh = b1 - b0
        if bh > 0.055 * h:
            continue
        sub = bw[b0:b1, :]
        col_ink = np.where(sub.sum(axis=0) > 0)[0]
        if col_ink.size < 2:
            continue
        lx0, lx1 = int(col_ink[0]), int(col_ink[-1])
        text_lines.append((lx0, b0, lx1, b1))
        if _detect_leader_dot_line(sub[:, lx0 : lx1 + 1]):
            leader_hits += 1

    # Compute whitespace gaps between body bands
    if body_bands:
        top_ws = float(body_bands[0][0]) / h
        bot_ws = float(h - body_bands[-1][1]) / h
        gaps = [
            float(body_bands[i + 1][0] - body_bands[i][1]) / h
            for i in range(len(body_bands) - 1)
            if body_bands[i + 1][0] > body_bands[i][1]
        ]
        max_gap = max(gaps) if gaps else 0.0
    else:
        top_ws = margin_t
        bot_ws = margin_b
        max_gap = 0.0

    line_count = len(text_lines)
    if line_count > 0:
        heights = np.asarray([(y1 - y0) / h for _, y0, _, y1 in text_lines], dtype=np.float64)
        widths = np.asarray([(x1 - x0) / w for x0, _, x1, _ in text_lines], dtype=np.float64)
        lefts = np.asarray([x0 / w for x0, _, _, _ in text_lines], dtype=np.float64)
        rights = np.asarray([x1 / w for _, _, x1, _ in text_lines], dtype=np.float64)
        centers = 0.5 * (lefts + rights)
        page_center = 0.5 * (margin_l + (1.0 - margin_r))

        med_lh = float(np.median(heights))
        iqr_lh = float(np.percentile(heights, 75) - np.percentile(heights, 25))
        med_lw = float(np.median(widths))
        iqr_lw = float(np.percentile(widths, 75) - np.percentile(widths, 25))

        # Baseline pitch from consecutive text lines
        if line_count >= 2:
            cy = np.asarray([0.5 * (y0 + y1) / h for _, y0, _, y1 in text_lines], dtype=np.float64)
            pitches = np.diff(cy)
            valid_p = pitches[(pitches > 0.008) & (pitches < 0.065)]
            med_pitch = float(np.median(valid_p)) if valid_p.size else float(np.median(pitches))
        else:
            med_pitch = 0.0

        # Centered lines: center near content center and width notably narrower than full content width
        centered_mask = (np.abs(centers - page_center) <= 0.045) & (widths <= max(0.15, content_w * 0.82))
        centered_frac = float(np.mean(centered_mask))

        # Right-edge consistency: fraction of lines ending within 3% of the 90th-percentile right edge
        r90 = float(np.percentile(rights, 90))
        right_cons = float(np.mean(np.abs(rights - r90) <= 0.03))

        # Left-indent variety relative to content left edge (invariant to odd/even binding shift!)
        rel_lefts = np.maximum(0.0, lefts - float(np.percentile(lefts, 10)))
        quant_lefts = np.round(rel_lefts / 0.025).astype(int)
        n_distinct_lefts = len(set(quant_lefts.tolist()))
        left_indent_variety = min(1.0, max(0, n_distinct_lefts - 1) / 5.0)

        short_line_frac = float(np.mean(widths < max(0.25, content_w * 0.55)))
        leader_frac = float(leader_hits) / float(line_count)

        # Ragged-right + multiple left indent levels (universal signature of code listings / structured outlines)
        ragged_indented = float(
            max(0.0, min(1.0, (1.0 - right_cons) * 0.55 + left_indent_variety * 0.45))
            if line_count >= 6
            else 0.0
        )
    else:
        med_lh = iqr_lh = med_pitch = med_lw = iqr_lw = 0.0
        centered_frac = right_cons = left_indent_variety = short_line_frac = 0.0
        leader_frac = ragged_indented = 0.0

    # Two-column central valley score in the interior vertical zone (15%..85% height)
    body_bw = bw[int(h * 0.15) : int(h * 0.85), :]
    two_col_score = 0.0
    if body_bw.size > 0 and content_w >= 0.45:
        col_density = body_bw.mean(axis=0)
        mid_lo = int(w * 0.42)
        mid_hi = max(mid_lo + 2, int(w * 0.58))
        left_d = float(col_density[int(w * 0.12) : mid_lo].mean()) if mid_lo > int(w * 0.12) else 0.0
        right_d = float(col_density[mid_hi : int(w * 0.88)].mean()) if int(w * 0.88) > mid_hi else 0.0
        if left_d >= 0.025 and right_d >= 0.025:
            # Find minimum valley width around center
            valley = col_density[mid_lo:mid_hi]
            min_valley = float(valley.min()) if valley.size else 1.0
            empty_cols = float(np.mean(valley <= 0.008)) if valley.size else 0.0
            balance = min(left_d, right_d) / max(left_d, right_d, 1e-6)
            if min_valley <= 0.008 and empty_cols >= 0.12:
                two_col_score = round(min(1.0, empty_cols * 2.5 * balance), 4)

    nontext_frac = _estimate_large_nontext_frac(bw)

    # Continuous prose-flow coverage: fraction of page height covered by regular text lines
    # (excluding 1-3px horizontal grid rules and tall graphics boxes!).
    prose_like_lines = [
        (lx0, ly0, lx1, ly1)
        for lx0, ly0, lx1, ly1 in text_lines
        if (lx1 - lx0) >= max(0.32 * w, 0.45 * content_w * w)
        and (0.0065 * h <= (ly1 - ly0) <= 0.036 * h)
    ]
    eff_prose_pitch = min(0.036, max(med_pitch, med_lh, 0.018)) if med_pitch > 0 else 0.022
    body_text_flow_frac = min(1.0, len(prose_like_lines) * eff_prose_pitch)

    # A page is genuinely tabular ONLY when grid/rule topology dominates the page rather than
    # being a local flowchart/diagram embedded inside a prose page!
    raw_table_signal = 0.0
    if grid_intersections >= 6 and rule_span_frac >= 0.25:
        raw_table_signal = min(1.0, 0.45 + 0.04 * grid_intersections + 0.4 * rule_span_frac)
    elif len(wide_body_h_rules) >= 4 and rule_span_frac >= 0.30:
        raw_table_signal = min(1.0, 0.35 + 0.08 * len(wide_body_h_rules) + 0.3 * rule_span_frac)
    elif len(wide_body_h_rules) >= 3 and len(body_v_rules) >= 2 and rule_span_frac >= 0.35:
        raw_table_signal = min(1.0, 0.40 + 0.35 * rule_span_frac)

    # Dampen table dominance when continuous prose flow covers a large share of the page
    table_dominance = round(max(0.0, raw_table_signal * (1.0 - 0.65 * min(1.0, body_text_flow_frac))), 4)
    has_table_grid = bool(
        (grid_intersections >= 8 and rule_span_frac >= 0.30 and body_text_flow_frac < 0.45)
        or (len(wide_body_h_rules) >= 4 and rule_span_frac >= 0.38 and body_text_flow_frac < 0.35)
        or (table_dominance >= 0.55 and body_text_flow_frac < 0.48)
    )

    return PageLayoutFeatures(
        page_number=page_number,
        width_bp=round(width_bp, 2),
        height_bp=round(height_bp, 2),
        aspect_ratio=round(aspect, 4),
        margin_left_frac=round(margin_l, 4),
        margin_right_frac=round(margin_r, 4),
        margin_top_frac=round(margin_t, 4),
        margin_bottom_frac=round(margin_b, 4),
        content_width_frac=round(content_w, 4),
        content_height_frac=round(content_h, 4),
        ink_ratio=round(ink_ratio, 6),
        is_blank=False,
        top_whitespace_frac=round(top_ws, 4),
        bottom_whitespace_frac=round(bot_ws, 4),
        max_internal_gap_frac=round(max_gap, 4),
        vertical_bins=v_bins,
        horizontal_bins=h_bins,
        line_count=line_count,
        median_line_height_frac=round(med_lh, 5),
        line_height_iqr_frac=round(iqr_lh, 5),
        median_line_pitch_frac=round(med_pitch, 5),
        line_width_median_frac=round(med_lw, 4),
        line_width_iqr_frac=round(iqr_lw, 4),
        centered_line_frac=round(centered_frac, 4),
        right_edge_consistency=round(right_cons, 4),
        left_indent_variety=round(left_indent_variety, 4),
        short_line_frac=round(short_line_frac, 4),
        has_header_band=has_header_band,
        has_footer_band=has_footer_band,
        has_header_rule=has_header_rule,
        horizontal_rule_count=len(h_rules),
        vertical_rule_count=len(v_rules),
        grid_intersection_count=grid_intersections,
        has_table_grid=has_table_grid,
        table_dominance_score=table_dominance,
        body_text_flow_frac=round(body_text_flow_frac, 4),
        large_nontext_area_frac=round(nontext_frac, 4),
        two_column_valley_score=round(two_col_score, 4),
        leader_dot_line_frac=round(leader_frac, 4),
        ragged_indented_score=round(ragged_indented, 4),
    )


def _select_discovery_pages(total_pages: int, max_pages: int | None) -> list[int]:
    """Select pages covering frontmatter, backmatter, AND full interior (never skips frontmatter!)."""
    if total_pages <= 0:
        return []
    if max_pages is None or total_pages <= max_pages:
        return list(range(1, total_pages + 1))

    picks: set[int] = set()
    # Always inspect initial frontmatter & trailing backmatter so title/copyright/TOC/blank pages are seen!
    front_n = min(total_pages, max(12, min(24, max_pages // 3)))
    back_n = min(total_pages, max(4, min(10, max_pages // 10)))
    picks.update(range(1, front_n + 1))
    picks.update(range(max(1, total_pages - back_n + 1), total_pages + 1))

    remaining = max(0, max_pages - len(picks))
    if remaining > 0 and front_n < total_pages - back_n:
        anchors = np.linspace(front_n + 1, total_pages - back_n, remaining, dtype=int)
        for p in anchors:
            picks.add(int(p))
    return sorted(picks)


def extract_book_layout_features(
    pdf_path: str | Path,
    *,
    page_numbers: Sequence[int] | None = None,
    excluded: Sequence[int] = (),
    max_pages: int | None = None,
    dpi: float = 96.0,
) -> tuple[int, list[PageLayoutFeatures]]:
    """Extract low-resolution layout features across an entire PDF (or chosen pages)."""
    src = Path(pdf_path)
    doc = pdfium.PdfDocument(str(src))
    try:
        total_pages = len(doc)
        if page_numbers is not None:
            pages = sorted({p for p in page_numbers if 1 <= p <= total_pages})
        else:
            pages = _select_discovery_pages(total_pages, max_pages)

        blocked = set(excluded)
        pages = [p for p in pages if p not in blocked]
        scale = dpi / 72.0
        results: list[PageLayoutFeatures] = []
        for pnum in pages:
            page = doc[pnum - 1]
            try:
                w_bp, h_bp = page.get_size()
                bm = page.render(scale=scale)
                arr = bm.to_numpy()
                if arr.ndim == 3:
                    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
                else:
                    gray = arr
                results.append(
                    extract_page_layout_features(
                        gray,
                        page_number=pnum,
                        width_bp=float(w_bp),
                        height_bp=float(h_bp),
                    )
                )
            finally:
                page.close()
        return total_pages, results
    finally:
        doc.close()
