"""Page-relative geometry and ordered body-line evidence. No pixel registration."""

from __future__ import annotations

import difflib
import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any, Literal

import cv2
import numpy as np
import pdfplumber
import pypdfium2 as pdfium
from pydantic import BaseModel, Field

from ..harness.text_regions import TextRegion, effective_text_width_bp, extract_text_regions
from ..util import file_hash
from ..verification.char_metrology import (
    CharAlignmentPair,
    CharErrorSignature,
    analyze_char_error_signatures,
    measure_line_char_boxes,
)


class Extent(BaseModel):
    """Percent of physical page size, with origin at the upper left."""

    top: float
    bottom: float
    left: float
    right: float


class LayoutIR(BaseModel):
    extent: Extent | None
    grid: Extent | None
    bands: int
    grid_rows: int = 0


class CharPositionMetrics(BaseModel):
    """Character-level alignment deviation between source lines/chars and rendered pdfplumber chars."""

    source_chars: int = 0
    matched_chars: int = 0
    measured_chars: int = 0
    estimated_chars: int = 0
    unmeasurable_chars: int = 0
    measured_char_ratio: float = 0.0
    match_coverage: float = 0.0
    unmatched_char_rate: float = 0.0
    cross_row_mismatch_count: int = 0
    p50_pt: float | None = None
    p90_pt: float | None = None
    p95_pt: float | None = None
    dx_p50_pt: float | None = None
    dy_p50_pt: float | None = None
    source_char_position_kind: Literal["measured", "mixed", "estimated_from_line_box"] = "estimated_from_line_box"
    char_centers_estimated: bool = True
    matched_source_spans: list[tuple[int, int]] = Field(default_factory=list)
    error_signature: CharErrorSignature | None = None


class LocalRegionMetrics(BaseModel):
    """Line-break, pitch, and directional displacement metrics scoped to one local text region (never feeds BODY_LEADING)."""

    region_id: str
    style_id: str = "body"
    eligible_breaks: int = 0
    matched_breaks: int = 0
    preserved_breaks: int = 0
    line_break_error_rate: float | None = None
    pitch_pairs: int = 0
    pitch_delta_pt: float | None = None
    source_lines: int = 0
    matched_lines: int = 0
    line_match_coverage: float = 0.0
    dx_pt: float | None = None
    dy_pt: float | None = None
    dy_top_pt: float | None = None
    dy_bottom_pt: float | None = None
    within_region_dy_drift_pt: float | None = None
    within_region_dy_slope: float | None = None
    displacement_reliable: bool = False
    displacement_kind: Literal[
        "aligned", "rigid_shift", "spacing_drift", "mixed_shift_and_spacing", "unreliable"
    ] = "unreliable"


class LayoutDelta(BaseModel):
    source: LayoutIR
    render: LayoutIR
    top_pp: float | None = None
    bottom_pp: float | None = None
    width_pp: float | None = None
    grid_height_pp: float | None = None
    eligible_breaks: int = 0
    matched_breaks: int = 0
    preserved_breaks: int = 0
    line_break_error_rate: float | None = None
    pitch_pairs: int = 0
    pitch_delta_pt: float | None = None
    char_pos: CharPositionMetrics | None = None
    local_regions: list[LocalRegionMetrics] = Field(default_factory=list)
    overflow_comparable_only: bool = False

    def penalty_without_char_pos(self) -> float:
        """Structural geometry penalty excluding `char_pos` (used to prevent char-match loss or noise from overriding structure)."""
        if (self.source.extent is None) != (self.render.extent is None):
            return 8.0
        edges = sum(abs(x or 0) for x in (self.top_pp, self.bottom_pp, self.width_pp))
        loss = min(5.0, edges / 3)
        if self.source.grid:
            loss += 2.0 if not self.render.grid else min(2.0, abs(self.grid_height_pp or 0) / 4)
        if self.eligible_breaks >= 3:
            loss += 3 * (1 - self.preserved_breaks / self.eligible_breaks)
        if self.pitch_delta_pt is not None:
            loss += min(1.0, abs(self.pitch_delta_pt))
        return min(8.0, loss)

    @property
    def penalty(self) -> float:
        # Bound the influence of noisy OCR and geometry relative to missing content.
        if (self.source.extent is None) != (self.render.extent is None):
            return 8.0
        edges = sum(abs(x or 0) for x in (self.top_pp, self.bottom_pp, self.width_pp))
        loss = min(5.0, edges / 3)
        if self.source.grid:
            loss += 2.0 if not self.render.grid else min(2.0, abs(self.grid_height_pp or 0) / 4)
        if self.eligible_breaks >= 3:
            loss += 3 * (1 - self.preserved_breaks / self.eligible_breaks)
        if self.pitch_delta_pt is not None:
            loss += min(1.0, abs(self.pitch_delta_pt))
        if (
            self.char_pos is not None
            and self.char_pos.p50_pt is not None
            and self.char_pos.match_coverage >= 0.4
            and self.char_pos.matched_chars >= 12
        ):
            loss += min(1.5, max(0.0, (self.char_pos.p50_pt - 4.0) / 10.0))
        return min(8.0, loss)

    def review(self) -> list[str]:
        flags = []
        if (self.source.extent is None) != (self.render.extent is None):
            flags.append("ink_presence")
        for name in ("top_pp", "bottom_pp", "width_pp", "grid_height_pp"):
            if abs(getattr(self, name) or 0) >= 3:
                flags.append(name)
        if self.source.grid and not self.render.grid:
            flags.append("grid_unmatched")
        if self.source.grid and self.render.grid and self.source.grid_rows != self.render.grid_rows:
            flags.append("grid_rows")
        if abs(self.pitch_delta_pt or 0) >= 0.5:
            flags.append("pitch_delta_pt")
        if self.eligible_breaks >= 3 and self.preserved_breaks < 0.95 * self.eligible_breaks:
            flags.append("breaks_or_alignment")
        if self.char_pos is not None:
            if self.char_pos.source_chars >= 20 and self.char_pos.match_coverage < 0.5:
                flags.append("char_match_low")
            elif (
                self.char_pos.matched_chars >= 12
                and self.char_pos.match_coverage >= 0.4
                and (
                    (self.char_pos.p50_pt is not None and self.char_pos.p50_pt >= 12.0)
                    or (self.char_pos.p95_pt is not None and self.char_pos.p95_pt >= 28.0)
                )
            ):
                flags.append("char_pos_drift")
        if any(
            (lr.eligible_breaks >= 3 and lr.preserved_breaks < 0.90 * lr.eligible_breaks)
            or abs(lr.pitch_delta_pt or 0.0) >= 0.8
            for lr in self.local_regions
        ):
            flags.append("local_region_layout")
        return flags


def _extent(x: int, y: int, w: int, h: int, width: int, height: int) -> Extent:
    return Extent(
        top=round(100 * y / height, 3),
        bottom=round(100 * (y + h) / height, 3),
        left=round(100 * x / width, 3),
        right=round(100 * (x + w) / width, 3),
    )


def measure_layout(gray: np.ndarray) -> LayoutIR:
    """Measure interior ink and the largest connected network of long rulings.

    Bands include math and graphics, so their count is diagnostic only. Rulings
    do not establish a semantic table role. Ignore trim edges and isolated folios.
    """
    h, w = gray.shape
    ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    ink[:, : round(0.03 * w)] = 0
    ink[:, round(0.97 * w) :] = 0
    ink[: round(0.05 * h)] = 0
    ink[round(0.95 * h) :] = 0
    active = ink.sum(axis=1) >= max(2, w * 0.004)
    starts, ends = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2).T
    bands = 0
    for a, b in zip(starts, ends):
        x, _, bw, _ = cv2.boundingRect(ink[a:b])
        if (b < 0.1 * h or a > 0.9 * h) and bw < 0.10 * w:
            active[a:b] = False
        else:
            bands += 1
    ink[~active] = 0
    # Estimate horizontal bounds from supported columns, excluding isolated specks.
    ink[:, ink.sum(axis=0) < max(2, 0.003 * h)] = 0
    x, y, bw, bh = cv2.boundingRect(ink)
    extent = _extent(x, y, bw, bh, w, h) if bw else None

    def lines(rows: int, cols: int) -> np.ndarray:
        return cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((rows, cols), np.uint8))

    horizontal = lines(1, max(2, round(w * 0.15)))
    vertical = lines(max(2, round(h * 0.04)), 1)
    contours, _ = cv2.findContours(
        horizontal | vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    grid = None
    grid_rows = 0
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw >= w * 0.25 and bh >= h * 0.04 and cv2.contourArea(contour) > bw * bh * 0.5:
            ruled = horizontal[y : y + bh, x : x + bw].sum(axis=1) >= bw * 0.5
            grid_rows = max(0, int(np.count_nonzero(np.diff(np.r_[False, ruled, False]))) // 2 - 1)
            grid = _extent(x, y, bw, bh, w, h)
            break
    return LayoutIR(extent=extent, grid=grid, bands=bands, grid_rows=grid_rows)


def _cjk(text: str) -> str:
    return re.sub(r"[^\u4e00-\u9fff]", "", text)


_RE_ALIGN_CHAR = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")


def _extract_source_char_centers(
    page: dict[str, Any],
    *,
    scan_gray: np.ndarray | None = None,
) -> tuple[list[tuple[str, float, float, int, float, bool, bool, str]], int, int, int]:
    """Return `(char_records, measured_count, estimated_count, unmeasurable_count)`.

    Each record is `(ch, cx_pt, cy_pt, line_idx, x_offset_in_line_pt, is_first_line, is_line_end, kind)`.
    When `scan_gray` is provided, uses physical connected-component + projection glyph segmentation
    (`measure_line_char_boxes`) and explicitly labels every character as `measured` or
    `estimated_from_line_box`.
    """
    raw_lines = [
        ln
        for ln in (page.get("lines") or [])
        if ln.get("source_bbox_bp") and len(ln["source_bbox_bp"]) == 4 and not ln.get("is_watermark_artifact")
    ]
    raw_lines.sort(key=lambda ln: (round(float(ln["source_bbox_bp"][1]), 1), float(ln["source_bbox_bp"][0])))

    pw_bp = float(page.get("width_bp") or 500.0)
    ph_bp = float(page.get("height_bp") or 700.0)
    has_scan = scan_gray is not None and isinstance(scan_gray, np.ndarray) and scan_gray.size > 0

    # Estimate typical body left edge to tag paragraph first-line indents for error signature analysis
    body_x0s = [
        float(ln["source_bbox_bp"][0])
        for ln in raw_lines
        if ln.get("style_id") not in ("header", "folio")
        and (float(ln["source_bbox_bp"][2]) - float(ln["source_bbox_bp"][0])) >= 0.35 * pw_bp
    ]
    base_left_x0 = float(np.percentile(body_x0s, 15)) if len(body_x0s) >= 3 else None

    chars: list[tuple[str, float, float, int, float, bool, bool, str]] = []
    measured_n = 0
    estimated_n = 0
    unmeasurable_n = 0

    for line_idx, ln in enumerate(raw_lines):
        if ln.get("style_id") in ("header", "folio"):
            continue
        x0, y0, x1, y1 = (float(v) for v in ln["source_bbox_bp"])
        lw = x1 - x0
        if lw <= 0 or y1 <= y0:
            continue
        is_first = bool(base_left_x0 is not None and 12.0 <= (x0 - base_left_x0) <= 36.0)

        explicit_chars = ln.get("chars")
        if isinstance(explicit_chars, list) and explicit_chars:
            line_recs: list[tuple[str, float, float]] = []
            for ch_item in explicit_chars:
                ch = str(ch_item.get("text") or ch_item.get("char") or "")
                if len(ch) != 1 or not _RE_ALIGN_CHAR.match(ch):
                    continue
                bb = ch_item.get("bbox_bp")
                if bb and len(bb) == 4:
                    cx = 0.5 * (float(bb[0]) + float(bb[2]))
                    cy = 0.5 * (float(bb[1]) + float(bb[3]))
                    line_recs.append((ch, cx, cy))
                elif all(k in ch_item for k in ("x0", "x1", "top", "bottom")):
                    cx = 0.5 * (float(ch_item["x0"]) + float(ch_item["x1"]))
                    cy = 0.5 * (float(ch_item["top"]) + float(ch_item["bottom"]))
                    line_recs.append((ch, cx, cy))
            for k_idx, (ch, cx, cy) in enumerate(line_recs):
                is_end = k_idx == len(line_recs) - 1
                chars.append((ch, cx, cy, line_idx, max(0.0, cx - x0), is_first, is_end, "measured"))
                measured_n += 1
            continue

        txt = str(ln.get("text") or "")
        if not txt.strip():
            continue

        # Physical scan-level character segmentation (V17.4 char_metrology)
        if has_scan:
            assert scan_gray is not None
            boxes = measure_line_char_boxes(
                scan_gray,
                (x0, y0, x1, y1),
                txt,
                page_width_bp=pw_bp,
                page_height_bp=ph_bp,
            )
            aligned_boxes = [b for b in boxes if len(b.char) == 1 and _RE_ALIGN_CHAR.match(b.char)]
            if aligned_boxes:
                for k_idx, b in enumerate(aligned_boxes):
                    is_end = k_idx == len(aligned_boxes) - 1
                    chars.append(
                        (b.char, b.cx_pt, b.cy_pt, line_idx, max(0.0, b.cx_pt - x0), is_first, is_end, b.kind)
                    )
                    if b.kind == "measured":
                        measured_n += 1
                    else:
                        estimated_n += 1
                continue
            unmeasurable_n += sum(1 for c in txt if _RE_ALIGN_CHAR.match(c))
            continue

        indexed_non_ws = [(orig_idx, c) for orig_idx, c in enumerate(txt) if not c.isspace()]
        if not indexed_non_ws:
            continue
        weights = [1.0 if ord(c) > 127 else 0.5 for _, c in indexed_non_ws]
        total_w = sum(weights)
        if total_w <= 0:
            continue
        net_w, _total_gap, valid_gaps = effective_text_width_bp(txt, lw, ln.get("explicit_gaps"))
        cy = 0.5 * (y0 + y1)
        acc = 0.0
        line_est: list[tuple[str, float, float]] = []
        for (orig_idx, c), wt in zip(indexed_non_ws, weights, strict=True):
            gap_before = sum(g for g_idx, g in valid_gaps if g_idx <= orig_idx)
            cx = x0 + gap_before + net_w * ((acc + 0.5 * wt) / total_w)
            acc += wt
            if _RE_ALIGN_CHAR.match(c):
                line_est.append((c, cx, cy))
        for k_idx, (c, cx, cy) in enumerate(line_est):
            is_end = k_idx == len(line_est) - 1
            chars.append((c, cx, cy, line_idx, max(0.0, cx - x0), is_first, is_end, "estimated_from_line_box"))
            estimated_n += 1

    return chars, measured_n, estimated_n, unmeasurable_n


def _extract_render_char_centers(
    pdf_lines: list[dict[str, Any]],
    pdf_chars: list[dict[str, Any]] | None = None,
) -> list[tuple[str, float, float]]:
    """Extract rendered `(ch, cx_pt, cy_pt)` from pdfplumber lines/chars."""
    source_list: list[dict[str, Any]] = []
    if pdf_lines and any(isinstance(ln.get("chars"), list) and ln["chars"] for ln in pdf_lines):
        for ln in pdf_lines:
            source_list.extend(ln.get("chars") or [])
    elif pdf_chars:
        source_list = list(pdf_chars)
    out: list[tuple[str, float, float]] = []
    for c in source_list:
        ch = str(c.get("text") or "")
        if len(ch) != 1 or not _RE_ALIGN_CHAR.match(ch):
            continue
        if not all(k in c for k in ("x0", "x1", "top", "bottom")):
            continue
        cx = 0.5 * (float(c["x0"]) + float(c["x1"]))
        cy = 0.5 * (float(c["top"]) + float(c["bottom"]))
        out.append((ch, cx, cy))
    return out


def align_source_and_render_chars(
    page: dict[str, Any],
    pdf_lines: list[dict[str, Any]],
    pdf_chars: list[dict[str, Any]] | None = None,
    *,
    scan_gray: np.ndarray | None = None,
) -> CharPositionMetrics | None:
    """Align source text against pdfplumber rendered characters and compute P50/P95 deviations & signatures."""
    src_chars, measured_n, estimated_n, unmeasurable_n = _extract_source_char_centers(
        page, scan_gray=scan_gray
    )
    ren_chars = _extract_render_char_centers(pdf_lines, pdf_chars)
    if not src_chars or not ren_chars:
        return None
    src_str = "".join(rec[0] for rec in src_chars)
    ren_str = "".join(c for c, _, _ in ren_chars)
    matcher = difflib.SequenceMatcher(None, src_str, ren_str, autojunk=False)
    min_block = 2 if len(src_str) >= 6 else 1
    dxs: list[float] = []
    dys: list[float] = []
    dists: list[float] = []
    raw_spans: list[tuple[int, int]] = []
    align_pairs: list[CharAlignmentPair] = []
    # Detect cross-row duplicate-char mismatches (e.g., short 2-char repeated TOC digits matching
    # rows > 120pt away while longer anchor blocks agree within < 60pt) — reported transparently!
    long_dys = [
        abs(ren_chars[b.b + k][2] - src_chars[b.a + k][2])
        for b in matcher.get_matching_blocks()
        if b.size >= 5
        for k in range(b.size)
    ]
    anchor_dy_med = float(np.median(long_dys)) if long_dys else None
    cross_row_mismatches = 0
    for block in matcher.get_matching_blocks():
        if block.size < min_block:
            continue
        if (
            block.size <= 3
            and anchor_dy_med is not None
            and anchor_dy_med < 60.0
            and abs(ren_chars[block.b][2] - src_chars[block.a][2]) > max(120.0, anchor_dy_med + 90.0)
        ):
            cross_row_mismatches += block.size
            continue
        raw_spans.append((block.a, block.a + block.size))
        for k in range(block.size):
            ch, sx, sy, line_idx, x_off, is_first, is_end, _kind = src_chars[block.a + k]
            _, rx, ry = ren_chars[block.b + k]
            dx = abs(rx - sx)
            dy = abs(ry - sy)
            dxs.append(dx)
            dys.append(dy)
            dists.append(math.hypot(dx, dy))
            align_pairs.append(
                CharAlignmentPair(
                    char=ch,
                    src_cx_pt=sx,
                    src_cy_pt=sy,
                    ren_cx_pt=rx,
                    ren_cy_pt=ry,
                    line_index=line_idx,
                    x_offset_in_line_pt=x_off,
                    is_paragraph_first_line=is_first,
                    is_line_end=is_end,
                )
            )

    merged_spans: list[tuple[int, int]] = []
    for s_idx, e_idx in sorted(raw_spans):
        if merged_spans and s_idx <= merged_spans[-1][1]:
            merged_spans[-1] = (merged_spans[-1][0], max(merged_spans[-1][1], e_idx))
        else:
            merged_spans.append((s_idx, e_idx))

    matched = len(dists)
    cov = round(matched / len(src_chars), 4)
    total_src = max(1, measured_n + estimated_n)
    meas_ratio = round(measured_n / total_src, 4)
    if measured_n > 0 and estimated_n == 0:
        kind: Literal["measured", "mixed", "estimated_from_line_box"] = "measured"
        any_estimated = False
    elif measured_n > 0 and estimated_n > 0:
        kind = "mixed"
        any_estimated = True
    else:
        kind = "estimated_from_line_box"
        any_estimated = True

    sig = analyze_char_error_signatures(align_pairs) if align_pairs else None
    return CharPositionMetrics(
        source_chars=len(src_chars),
        matched_chars=matched,
        measured_chars=measured_n,
        estimated_chars=estimated_n,
        unmeasurable_chars=unmeasurable_n,
        measured_char_ratio=meas_ratio,
        match_coverage=cov,
        unmatched_char_rate=round(max(0.0, 1.0 - cov), 4),
        cross_row_mismatch_count=cross_row_mismatches,
        p50_pt=round(float(np.percentile(dists, 50)), 3) if dists else None,
        p90_pt=round(float(np.percentile(dists, 90)), 3) if dists else None,
        p95_pt=round(float(np.percentile(dists, 95)), 3) if dists else None,
        dx_p50_pt=round(float(np.percentile(dxs, 50)), 3) if dxs else None,
        dy_p50_pt=round(float(np.percentile(dys, 50)), 3) if dys else None,
        source_char_position_kind=kind,
        char_centers_estimated=any_estimated,
        matched_source_spans=merged_spans,
        error_signature=sig,
    )


def _norm_line_alnum(text: str) -> str:
    return "".join(_RE_ALIGN_CHAR.findall(text)).lower()


def _extract_pdf_line_entries(pdf_lines: list[dict[str, Any]] | None) -> list[tuple[str, float, float]]:
    """Return `(norm_text, x0_pt, y_center_pt)` for rendered PDF lines in reading order."""
    if not pdf_lines:
        return []
    entries: list[tuple[str, float, float]] = []
    for ln in pdf_lines:
        norm = _norm_line_alnum(str(ln.get("text") or ""))
        if len(norm) < 4:
            continue
        top = ln.get("top")
        bottom = ln.get("bottom")
        x0 = ln.get("x0")
        chars = ln.get("chars")
        if x0 is None and isinstance(chars, list) and chars:
            xs = [float(c["x0"]) for c in chars if "x0" in c]
            x0 = min(xs) if xs else None
        if top is None or bottom is None or x0 is None:
            continue
        entries.append((norm, float(x0), 0.5 * (float(top) + float(bottom))))
    entries.sort(key=lambda row: (round(row[2], 1), row[1]))
    return entries


def _populate_region_displacement(
    m: LocalRegionMetrics,
    reg: TextRegion,
    by_id: dict[str, dict[str, Any]],
    pdf_entries: list[tuple[str, float, float]],
    *,
    page_count: int = 1,
    duplicate_source_norms: set[str] | frozenset[str] = frozenset(),
) -> set[int]:
    """Measure directional `(dx, dy)` (render - source; +right, +down) & within-region vertical drift."""
    src_entries: list[tuple[str, float, float]] = []
    for lid in reg.evidence_line_ids:
        ln = by_id.get(lid)
        if not ln:
            continue
        box = ln.get("source_bbox_bp")
        if not box or len(box) != 4:
            continue
        norm = _norm_line_alnum(str(ln.get("text") or ""))
        if len(norm) < 4:
            continue
        src_entries.append((norm, float(box[0]), 0.5 * (float(box[1]) + float(box[3]))))
    src_entries.sort(key=lambda row: (round(row[2], 1), row[1]))
    m.source_lines = len(src_entries)
    if not src_entries or not pdf_entries:
        return set()

    matched: list[tuple[int, int, float, float, float, float]] = []  # (s_idx, p_idx, sx0, syc, px0, pyc)
    ambiguous_lines = 0
    for s_idx, (s_norm, sx0, syc) in enumerate(src_entries):
        if s_norm in duplicate_source_norms:
            ambiguous_lines += 1
            continue
        exact_hits = [p_idx for p_idx, (p_norm, _, _) in enumerate(pdf_entries) if p_norm == s_norm]
        if len(exact_hits) == 1:
            p_idx = exact_hits[0]
            _, px0, pyc = pdf_entries[p_idx]
            matched.append((s_idx, p_idx, sx0, syc, px0, pyc))
            continue
        if len(exact_hits) >= 2:
            ambiguous_lines += 1
            continue

        fuzzy_hits: list[int] = []
        for p_idx, (p_norm, _, _) in enumerate(pdf_entries):
            min_len = min(len(s_norm), len(p_norm))
            max_len = max(len(s_norm), len(p_norm))
            if (
                ((s_norm in p_norm or p_norm in s_norm) and (min_len / max(max_len, 1)) >= 0.70)
                or difflib.SequenceMatcher(None, s_norm, p_norm, autojunk=False).ratio() >= 0.78
            ):
                fuzzy_hits.append(p_idx)
        if len(fuzzy_hits) == 1:
            p_idx = fuzzy_hits[0]
            _, px0, pyc = pdf_entries[p_idx]
            matched.append((s_idx, p_idx, sx0, syc, px0, pyc))
        elif len(fuzzy_hits) >= 2:
            ambiguous_lines += 1

    order_conflict = False
    prev_p_idx = -1
    for _, p_idx, _, _, _, _ in matched:
        if p_idx <= prev_p_idx:
            order_conflict = True
            break
        prev_p_idx = p_idx

    m.matched_lines = len(matched)
    m.line_match_coverage = round(len(matched) / max(len(src_entries), 1), 4)
    if matched and not order_conflict:
        dxs = [px0 - sx0 for _, _, sx0, _, px0, _ in matched]
        dys = [pyc - syc for _, _, _, syc, _, pyc in matched]
        sycs = [syc for _, _, _, syc, _, _ in matched]
        m.dx_pt = round(float(median(dxs)), 2)
        m.dy_pt = round(float(median(dys)), 2)
        m.dy_top_pt = round(float(dys[0]), 2)
        m.dy_bottom_pt = round(float(dys[-1]), 2)
        if len(matched) >= 2 and (sycs[-1] - sycs[0]) >= 4.0:
            y_arr = np.asarray(sycs, dtype=np.float64)
            dy_arr = np.asarray(dys, dtype=np.float64)
            y_mean = float(y_arr.mean())
            dy_mean = float(dy_arr.mean())
            denom = float(np.sum((y_arr - y_mean) ** 2))
            slope = float(np.sum((y_arr - y_mean) * (dy_arr - dy_mean)) / denom) if denom > 1e-9 else 0.0
            drift = slope * float(y_arr[-1] - y_arr[0])
            m.within_region_dy_slope = round(slope, 4)
            m.within_region_dy_drift_pt = round(drift, 2)

    reliable = bool(
        reg.reliable
        and page_count <= 1
        and not order_conflict
        and len(matched) >= 2
        and m.line_match_coverage >= 0.50
        and not (ambiguous_lines > 0 and (ambiguous_lines >= len(matched) or m.line_match_coverage < 0.65))
    )
    m.displacement_reliable = reliable
    matched_p_idxs = {p_idx for _, p_idx, _, _, _, _ in matched}
    if not reliable or m.dx_pt is None or m.dy_pt is None:
        m.displacement_kind = "unreliable"
        return matched_p_idxs

    drift_val = m.within_region_dy_drift_pt or 0.0
    top_val = m.dy_top_pt if m.dy_top_pt is not None else m.dy_pt
    has_spacing = abs(drift_val) >= 3.0 or (m.pitch_delta_pt is not None and abs(m.pitch_delta_pt) >= 0.8)
    has_shift = abs(m.dx_pt) >= 4.0 or (abs(m.dy_pt) >= 4.0 and (not has_spacing or abs(top_val) >= 4.0))
    if has_shift and has_spacing:
        m.displacement_kind = "mixed_shift_and_spacing"
    elif has_spacing:
        m.displacement_kind = "spacing_drift"
    elif has_shift:
        m.displacement_kind = "rigid_shift"
    else:
        m.displacement_kind = "aligned"
    return matched_p_idxs


def _compare_local_regions(
    page: dict[str, Any],
    rendered: list[tuple[str, float]],
    stream: str,
    breaks: dict[int, int],
    regions: dict[str, TextRegion] | None = None,
    *,
    pdf_lines: list[dict[str, Any]] | None = None,
    page_count: int = 1,
) -> list[LocalRegionMetrics]:
    """Measure line breaks, pitch, and directional displacement inside identified local text regions."""
    raw_lines = page.get("lines") or []
    if not raw_lines or (not rendered and not pdf_lines):
        return []
    reg_map = regions if regions is not None else extract_text_regions(page)
    if not reg_map:
        return []
    pw = float(page.get("width_bp", 450.0) or 450.0)
    by_id: dict[str, dict[str, Any]] = {}
    for orig_idx, ln in enumerate(raw_lines):
        lid = str(ln.get("line_id") or ln.get("id") or f"L{orig_idx + 1}")
        by_id[lid] = ln
    pdf_entries = _extract_pdf_line_entries(pdf_lines)

    # Identify source line texts that repeat across the page or across regions so directional evidence
    # never maps the same rendered lines uniquely to duplicate source regions.
    source_norm_counts: Counter[str] = Counter()
    for ln in raw_lines:
        box = ln.get("source_bbox_bp")
        if not box or len(box) != 4:
            continue
        norm = _norm_line_alnum(str(ln.get("text") or ""))
        if len(norm) >= 4:
            source_norm_counts[norm] += 1
    region_norm_rids: dict[str, set[str]] = {}
    for rid, reg in reg_map.items():
        for lid in reg.evidence_line_ids:
            ln = by_id.get(lid)
            if not ln:
                continue
            box = ln.get("source_bbox_bp")
            if not box or len(box) != 4:
                continue
            norm = _norm_line_alnum(str(ln.get("text") or ""))
            if len(norm) >= 4:
                region_norm_rids.setdefault(norm, set()).add(rid)
    duplicate_source_norms = {norm for norm, cnt in source_norm_counts.items() if cnt >= 2} | {
        norm for norm, rids in region_norm_rids.items() if len(rids) >= 2
    }

    out: list[LocalRegionMetrics] = []
    pdf_idx_claims: dict[int, list[LocalRegionMetrics]] = {}
    for rid, reg in reg_map.items():
        # Focus on locally distinct / non-body / narrow regions so main body is not duplicated
        if not (reg.differs_from_body or reg.style_id != "body" or reg.width_bp < 0.55 * pw):
            continue
        m = LocalRegionMetrics(region_id=rid, style_id=reg.style_id)
        reg_lines: list[tuple[float, float, str, Any]] = []
        for lid in reg.evidence_line_ids:
            ln = by_id.get(lid)
            if not ln:
                continue
            box = ln.get("source_bbox_bp")
            if not box or len(box) != 4:
                continue
            cjk = _cjk(ln.get("text") or "")
            if len(cjk) < 2:
                continue
            reg_lines.append(
                (
                    0.5 * (float(box[1]) + float(box[3])),
                    float(box[3]) - float(box[1]),
                    cjk,
                    ln.get("layout_block_id"),
                )
            )
        if len(reg_lines) >= 2 and rendered:
            reg_lines.sort(key=lambda row: row[0])
            reg_orig = "".join(row[2] for row in reg_lines)
            residuals: list[float] = []
            prev: tuple[int, int] | None = None
            for i, (first, second) in enumerate(itertools.pairwise(reg_lines)):
                dy = second[0] - first[0]
                if first[3] != second[3] or not 0.6 * min(first[1], second[1]) <= dy <= 2.4 * max(
                    first[1], second[1]
                ):
                    continue
                k1 = min(4, len(first[2]))
                k2 = min(4, len(second[2]))
                if k1 < 2 or k2 < 2:
                    continue
                key = first[2][-k1:] + second[2][:k2]
                if reg_orig.count(key) != 1:
                    continue
                m.eligible_breaks += 1
                if stream.count(key) != 1:
                    continue
                m.matched_breaks += 1
                j = breaks.get(stream.index(key) + k1)
                if j is None:
                    continue
                m.preserved_breaks += 1
                if prev == (i - 1, j - 1):
                    residuals.append(rendered[j][1] - rendered[j - 1][1] - (first[0] - reg_lines[i - 1][0]))
                prev = (i, j)
            m.pitch_pairs = len(residuals)
            if m.eligible_breaks > 0:
                m.line_break_error_rate = round(1.0 - m.preserved_breaks / m.eligible_breaks, 4)
            if len(residuals) >= 2:
                m.pitch_delta_pt = round(median(residuals), 3)
        matched_p_idxs = _populate_region_displacement(
            m,
            reg,
            by_id,
            pdf_entries,
            page_count=page_count,
            duplicate_source_norms=duplicate_source_norms,
        )
        for p_idx in matched_p_idxs:
            pdf_idx_claims.setdefault(p_idx, []).append(m)
        if m.eligible_breaks > 0 or m.source_lines > 0:
            out.append(m)

    for claimed_metrics in pdf_idx_claims.values():
        if len(claimed_metrics) >= 2:
            for m_item in claimed_metrics:
                m_item.displacement_reliable = False
                m_item.displacement_kind = "unreliable"
    return out


def compare_layout(
    source: LayoutIR,
    render: LayoutIR,
    page: dict[str, Any],
    pdf_lines: list[dict],
    pdf_chars: list[dict] | None = None,
    *,
    page_count: int = 1,
    regions: dict[str, TextRegion] | None = None,
    scan_gray: np.ndarray | None = None,
) -> LayoutDelta:
    """Match unique adjacent CJK line-end/start pairs and rendered characters, tolerating reflow.

    Count unmatched boundaries separately. Estimate pitch only between consecutive
    preserved boundaries, using PDF line centers in physical points. When source only has
    line boxes, character centers are explicitly labeled as estimated from line boxes.
    """
    d = LayoutDelta(source=source, render=render, overflow_comparable_only=(page_count > 1))
    a, b = source.extent, render.extent
    if a and b:
        d.top_pp = round(b.top - a.top, 3)
        d.bottom_pp = round(b.bottom - a.bottom, 3)
        d.width_pp = round((b.right - b.left) - (a.right - a.left), 3)
    a, b = source.grid, render.grid
    if a and b:
        d.grid_height_pp = round((b.bottom - b.top) - (a.bottom - a.top), 3)

    lines = []
    for line in page.get("lines", []):
        box = line.get("source_bbox_bp")
        if (
            not box
            or line.get("style_id") != "body"
            or line.get("layout_label") not in (None, "text")
        ):
            continue
        text = _cjk(line.get("text") or "")
        if len(text) >= 8 and box[2] - box[0] >= 0.5 * page["width_bp"]:
            lines.append(
                ((box[1] + box[3]) / 2, box[3] - box[1], text, line.get("layout_block_id"))
            )
    lines.sort(key=lambda row: row[0])
    rendered = [(s, (ln["top"] + ln["bottom"]) / 2) for ln in pdf_lines if (s := _cjk(ln["text"]))]
    stream = "".join(s for s, _ in rendered)
    original = "".join(row[2] for row in lines)
    breaks = {int(pos): i for i, pos in enumerate(np.cumsum([len(s) for s, _ in rendered]))}
    residuals = []
    prev = None
    for i, (first, second) in enumerate(itertools.pairwise(lines)):
        dy = second[0] - first[0]
        if first[3] != second[3] or not 0.7 * min(first[1], second[1]) <= dy <= 2 * max(
            first[1], second[1]
        ):
            continue
        key = first[2][-4:] + second[2][:4]
        if original.count(key) != 1:
            continue
        d.eligible_breaks += 1
        if stream.count(key) != 1:
            continue
        d.matched_breaks += 1
        j = breaks.get(stream.index(key) + 4)
        if j is None:
            continue
        d.preserved_breaks += 1
        if prev == (i - 1, j - 1):
            residuals.append(rendered[j][1] - rendered[j - 1][1] - (first[0] - lines[i - 1][0]))
        prev = i, j
    d.pitch_pairs = len(residuals)
    if d.eligible_breaks > 0:
        d.line_break_error_rate = round(1.0 - d.preserved_breaks / d.eligible_breaks, 4)
    if len(residuals) >= 3:
        d.pitch_delta_pt = round(median(residuals), 3)
    d.local_regions = _compare_local_regions(
        page, rendered, stream, breaks, regions=regions, pdf_lines=pdf_lines, page_count=page_count
    )
    d.char_pos = align_source_and_render_chars(page, pdf_lines, pdf_chars, scan_gray=scan_gray)
    return d


def audit_book(scan: Path, rebuilt: Path, program: Path) -> dict:
    """Offline audit of the assembled PDF in the recorded program order."""
    data = json.loads(program.read_text(encoding="utf-8"))
    if data["source_sha256"] != file_hash(scan):
        raise ValueError("Scan hash differs from the program source")
    pages = data["content"]["pages"]
    numbers = [p["page_number"] for p in pages]
    rows = []
    with (
        pdfium.PdfDocument(scan) as src,
        pdfium.PdfDocument(rebuilt) as dst,
        pdfplumber.open(rebuilt) as pdf,
    ):
        if (
            not numbers
            or len(numbers) != len(set(numbers))
            or not all(1 <= n <= len(src) for n in numbers)
        ):
            raise ValueError("Invalid or duplicate source page numbers")
        if len(dst) != len(pages):
            raise ValueError(
                f"Expected {len(pages)} physical pages, found {len(dst)}. Cannot align safely."
            )

        def render_gray(doc, idx):
            page = doc[idx]
            try:
                return np.asarray(page.render(scale=2).to_pil().convert("L"))
            finally:
                page.close()

        for i, page in enumerate(pages):
            src_g = render_gray(src, numbers[i] - 1)
            dst_g = render_gray(dst, i)
            delta = compare_layout(
                measure_layout(src_g),
                measure_layout(dst_g),
                page,
                pdf.pages[i].extract_text_lines(return_chars=True),
                pdf.pages[i].chars,
                scan_gray=src_g,
            )
            rows.append(
                dict(
                    page_number=numbers[i],
                    output_page=i + 1,
                    review=delta.review(),
                    **delta.model_dump(),
                )
            )
            pdf.pages[i].close()
    return {
        "source_sha256": data["source_sha256"],
        "pdf_sha256": file_hash(rebuilt),
        "pages": len(rows),
        "review_pages": [r["page_number"] for r in rows if r["review"]],
        "details": rows,
    }
