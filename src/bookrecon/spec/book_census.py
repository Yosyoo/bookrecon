"""Whole-Book Layout Census & Stratified Exemplar Selection (BookRecon v15).

Scans an entire book PDF (strided across the full page range with guaranteed odd/even
spread coverage) in a few seconds using pure computer vision + tiny folio-crop OCR:
  1. Measures book-wide consensus odd/even header & footer geometry, true frontmatter
     parity offset `(pdf_pnum - printed_folio) % 2`, opener header-suppression rules,
     body divider rules, and recurring structural archetypes (openers, tables, figures,
     theorem/sidebar boxes, footnotes, indented quotes, multi-column, display math).
  2. Selects 6-8 maximally diverse whole-book exemplar pages covering EVERY archetype
     present in the book, and builds high-res visual boards (Archetype Contact Sheet,
     Mirrored Odd/Even Header+Footer Sheet, and Native-Res Fine-Detail Crop Sheet) so
     Stage-1 VLM infers ONE rock-solid, book-wide locked `BookHierarchySpec` even when
     only a small page range or a single page is being reconstructed!
"""

from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pypdfium2 as pdfium
from pydantic import BaseModel, Field

from ..glyphs.atlas import _get_rapidocr_engine

_RE_FOLIO_DIGITS = re.compile(r"^\s*[·•‧∙.．\-—–\[\(【]*\s*(\d{1,4})\s*[·•‧∙.．\-—–\]\)】]*\s*$")


class PageArchetypeProfile(BaseModel):
    """Lightweight structural profile measured on one sampled page of a book."""

    page_number: int
    printed_folio: int | None = None
    printed_is_odd: bool = True
    ink_ratio: float = 0.0
    top_body_y_frac: float = 0.12
    left_margin_frac: float | None = None
    right_margin_frac: float | None = None
    bottom_margin_frac: float | None = None
    header_bottom_frac: float | None = None
    footer_top_frac: float | None = None
    has_header: bool = False
    header_rule_style: str = "none"
    header_align: str | None = None
    has_footer: bool = False
    footer_align: str | None = None
    footer_decoration: str = "plain"
    # Archetype scores in [0, 1+]
    opener_score: float = 0.0
    table_score: float = 0.0
    box_score: float = 0.0
    figure_score: float = 0.0
    footnote_score: float = 0.0
    indent_quote_score: float = 0.0
    multi_col_score: float = 0.0
    math_score: float = 0.0
    body_open_dividers: int = 0
    primary_archetype: str = "body"


class WholeBookCensus(BaseModel):
    """Book-wide statistical layout consensus & stratified exemplar selection."""

    source_pdf: str
    total_pages: int
    pages_scanned: int
    sampled_pages: list[int] = Field(default_factory=list)
    excluded_pages: list[int] = Field(default_factory=list)
    scan_seconds: float = 0.0
    printed_parity_flip: int = 0  # (pdf_pnum - printed_folio) % 2
    folio_samples_verified: int = 0

    # Book-wide consensus page master
    header_present_frac: float = 0.0
    header_rule_style: str = "none"
    header_rule_confidence: float = 0.0
    header_rule_votes: dict[str, int] = Field(default_factory=dict)
    header_odd_align: str | None = None
    header_even_align: str | None = None
    openers_suppress_header: bool = False

    footer_present: bool = False
    footer_present_frac: float = 0.0
    footer_odd_align: str | None = None
    footer_even_align: str | None = None
    footer_decoration: str = "plain"
    footer_decoration_votes: dict[str, int] = Field(default_factory=dict)

    body_divider_rule_pages: int = 0
    body_divider_rule_frac: float = 0.0
    footnote_marker_style: str = "unknown"  # "circled" | "arabic" | "unknown"

    # Book-wide consensus mirrored page margins (fractions of trim width/height across all body pages)
    margin_inner_frac: float | None = None
    margin_outer_frac: float | None = None
    margin_top_frac: float | None = None
    margin_bottom_frac: float | None = None
    header_bottom_frac: float | None = None
    footer_top_frac: float | None = None

    # Book-wide archetype inventory
    archetype_counts: dict[str, int] = Field(default_factory=dict)
    exemplar_pages: list[int] = Field(default_factory=list)
    exemplar_roles: dict[int, str] = Field(default_factory=dict)
    profiles: list[PageArchetypeProfile] = Field(default_factory=list)

    def is_printed_odd(self, pdf_pnum: int) -> bool:
        return ((pdf_pnum - self.printed_parity_flip) % 2) == 1

    def to_rule_geom_dict(self) -> dict[str, Any]:
        """Export consensus in the exact dict schema consumed by `infer_book_hierarchy_spec`."""
        return {
            "source": "whole_book_census",
            "total_book_pages": self.total_pages,
            "pages_analyzed": self.pages_scanned,
            "header_rule_style": self.header_rule_style,
            "header_rule_confidence": self.header_rule_confidence,
            "header_rule_votes": dict(self.header_rule_votes),
            "header_odd_align": self.header_odd_align,
            "header_even_align": self.header_even_align,
            "openers_suppress_header": self.openers_suppress_header,
            "footer_present": self.footer_present,
            "footer_odd_align": self.footer_odd_align,
            "footer_even_align": self.footer_even_align,
            "footer_decoration": self.footer_decoration,
            "footer_decoration_votes": dict(self.footer_decoration_votes),
            "body_divider_rule_pages": self.body_divider_rule_pages,
            "body_divider_rule_frac": self.body_divider_rule_frac,
            "footnote_marker_style": self.footnote_marker_style,
            "margin_inner_frac": self.margin_inner_frac,
            "margin_outer_frac": self.margin_outer_frac,
            "margin_top_frac": self.margin_top_frac,
            "margin_bottom_frac": self.margin_bottom_frac,
            "header_bottom_frac": self.header_bottom_frac,
            "footer_top_frac": self.footer_top_frac,
            "archetype_counts": dict(self.archetype_counts),
            "exemplar_roles": {str(k): v for k, v in self.exemplar_roles.items()},
            "page_has_header": {pr.page_number: pr.has_header for pr in self.profiles},
        }


def _select_strided_spread_pages(total_pages: int, max_sample_pages: int) -> list[int]:
    """Select evenly strided pages across the interior of the book with guaranteed odd+even spread pairs."""
    if total_pages <= 0:
        return []
    if total_pages <= max_sample_pages:
        return list(range(1, total_pages + 1))

    # Skip extreme front/back cover & copyright pages (first/last 3%, at least 4 pages on thick books)
    start = max(1, min(total_pages - 2, max(4 if total_pages >= 40 else 1, round(0.03 * total_pages))))
    end = min(total_pages, max(start + 1, total_pages - (4 if total_pages >= 40 else 0)))
    n_pairs = max(2, max_sample_pages // 2)
    anchors = np.linspace(start, end - 1, n_pairs, dtype=int)
    picks: set[int] = set()
    for a in anchors:
        p = int(a)
        picks.add(p)
        if p + 1 <= total_pages:
            picks.add(p + 1)
    return sorted(picks)[:max_sample_pages]


def _ocr_tiny_folio_crop(crop_gray: np.ndarray) -> tuple[int | None, str]:
    """Fast OCR on a tiny header/footer folio crop (~20ms) to extract printed page number & decoration."""
    if crop_gray.size == 0 or min(crop_gray.shape[:2]) < 8:
        return None, "plain"
    # Upscale tiny crop slightly for crisp RapidOCR digit reading
    h, w = crop_gray.shape[:2]
    scale = 2.0 if h < 45 else 1.3
    up = cv2.resize(crop_gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_CUBIC)
    bgr = cv2.cvtColor(up, cv2.COLOR_GRAY2BGR)
    try:
        eng = _get_rapidocr_engine()
        res = eng(bgr)
        txts: list[str] = []
        if res is not None and getattr(res, "txts", None):
            txts = [str(t).strip() for t in res.txts if str(t).strip()]
        elif isinstance(res, tuple) and res[0]:
            txts = [str(item[1]).strip() for item in res[0] if len(item) >= 2 and str(item[1]).strip()]
    except Exception:  # noqa: BLE001
        return None, "plain"

    for t in txts:
        m = _RE_FOLIO_DIGITS.match(t)
        if m:
            num = int(m.group(1))
            if re.search(r"[·•‧∙.．]\s*\d+\s*[·•‧∙.．]", t):
                return num, "dots"
            if re.search(r"[-—–]\s*\d+\s*[-—–]", t):
                return num, "dashes"
            if re.search(r"[\[\(【]\s*\d+\s*[\]\)】]", t):
                return num, "brackets"
            return num, "plain"
    return None, "plain"


def _probe_footnote_marker_style(page_gray: np.ndarray) -> str:
    """Fast OCR probe on the lower footnote strip of a footnote-bearing page to detect circled `①②③` vs arabic."""
    sh, sw = page_gray.shape[:2]
    if sh < 200 or sw < 120:
        return "unknown"
    # Footnotes sit between 55% and 91% of page height; check left half where markers live
    strip = page_gray[int(0.55 * sh) : int(0.91 * sh), int(0.05 * sw) : int(0.60 * sw)]
    if strip.size == 0:
        return "unknown"
    scale = 1.6 if strip.shape[0] < 380 else 1.0
    if scale > 1.05:
        strip = cv2.resize(
            strip,
            (round(strip.shape[1] * scale), round(strip.shape[0] * scale)),
            interpolation=cv2.INTER_CUBIC,
        )
    bgr = cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR)
    try:
        eng = _get_rapidocr_engine()
        res = eng(bgr)
        txts: list[str] = []
        if res is not None and getattr(res, "txts", None):
            txts = [str(t).strip() for t in res.txts if str(t).strip()]
        elif isinstance(res, tuple) and res[0]:
            txts = [str(item[1]).strip() for item in res[0] if len(item) >= 2 and str(item[1]).strip()]
    except Exception:  # noqa: BLE001
        return "unknown"

    joined = "\n".join(txts)
    if re.search(r"[①②③④⑤⑥⑦⑧⑨⑩]", joined):
        return "circled"
    if re.search(r"(?m)^\s*[1-9]\s+[\u4e00-\u9fffA-Za-z]", joined):
        return "arabic"
    return "unknown"


def _prose_extent(ink: np.ndarray, edge: int, line_height: float) -> tuple[int, int] | None:
    """Measure complete prose runs beyond the central archetype window."""
    _, width = ink.shape
    interior = ink[:, edge:width - edge]
    active = interior.sum(axis=1) >= max(3, int(0.005 * width))
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    rows = []
    for start, end in edges.reshape(-1, 2):
        if not 0.6 * line_height <= end - start <= 1.6 * line_height:
            continue
        xs = np.flatnonzero(interior[start:end].any(axis=0))
        if xs.size and xs[-1] - xs[0] >= 0.45 * width:
            rows.append((int(start), int(end)))
    if len(rows) < 4:
        return None
    # Isolated running heads and folios do not share the prose rhythm.
    steps = np.diff([start for start, _ in rows])
    pitch = float(np.percentile(steps, 25))
    pairs = np.flatnonzero((steps >= 0.75 * pitch) & (steps <= 1.25 * pitch))
    if len(pairs) < 2 or not line_height <= pitch <= 3 * line_height:
        return None
    return rows[pairs[0]][0], rows[pairs[-1] + 1][1]


def _analyze_single_page_profile(
    g: np.ndarray,
    pnum: int,
    *,
    probe_folio_ocr: bool = False,
) -> PageArchetypeProfile:
    """Measure header, footer, divider, and structural archetype signals on a single page scan."""
    sh, sw = g.shape[:2]
    if sh < 150 or sw < 100:
        return PageArchetypeProfile(page_number=pnum)

    paper = float(np.percentile(g, 92))
    ink = (g.astype(np.float32) < max(60.0, paper - 26.0)).astype(np.uint8)
    hair_ink = (g.astype(np.float32) < max(60.0, paper - 18.0)).astype(np.uint8)
    ex = max(4, int(0.03 * sw))
    ink_ratio = float(ink[int(0.10 * sh) : int(0.90 * sh), ex : sw - ex].mean())

    # --- 1. Header band (top-most whitespace-separated row cluster in [1.5%, 11.5%]) ---
    has_header = False
    hdr_rule_style = "none"
    hdr_align: str | None = None
    hy0 = max(2, int(0.015 * sh))
    hy_lim = max(hy0 + 20, int(0.115 * sh))
    top_zone = hair_ink[hy0:hy_lim, :].copy()
    top_zone[:, :ex] = 0
    top_zone[:, sw - ex :] = 0
    row_sums_top = top_zone.sum(axis=1)
    active_top = np.where(row_sums_top >= max(3, int(0.004 * sw)))[0]
    header_bottom_y = hy0
    if len(active_top) >= 3:
        h_start = int(active_top[0])
        gap_thresh = max(8, int(0.016 * sh))
        h_end = min(top_zone.shape[0], int(active_top[-1]) + 2)
        run_zero = 0
        for r_i in range(h_start, top_zone.shape[0]):
            if row_sums_top[r_i] < max(2, int(0.002 * sw)):
                run_zero += 1
                if run_zero >= gap_thresh:
                    h_end = r_i - run_zero + 2
                    break
            else:
                run_zero = 0
        h_band_end = min(top_zone.shape[0], h_end + max(6, int(0.008 * sh)))
        if (h_end - h_start) <= int(0.055 * sh):
            header_bottom_y = hy0 + h_band_end
            h_ink = top_zone[max(0, h_start - 2) : h_band_end, :].copy()
            h_bridged = cv2.morphologyEx(
                h_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
            )
            min_rw = max(14, int(0.028 * sw))
            h_open = cv2.morphologyEx(
                h_bridged, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_rw, 1))
            )
            tall_blobs = cv2.morphologyEx(
                h_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(6, int(0.004 * sh))))
            )
            h_rules = cv2.bitwise_and(h_open, cv2.bitwise_not(tall_blobs))

            n_lbl, _lbls, stats, _cents = cv2.connectedComponentsWithStats(h_rules)
            segs: list[tuple[int, int, int, int]] = []
            for idx in range(1, n_lbl):
                rx, ry, rw_s, rh_s, _area = stats[idx]
                if rw_s >= min_rw and rh_s <= max(6, int(0.004 * sh)):
                    segs.append((int(rx), int(rx + rw_s), int(ry), int(ry + rh_s)))

            rule_dil = cv2.dilate(h_rules, np.ones((3, 3), dtype=np.uint8))
            h_text = cv2.bitwise_and(
                ink[hy0 + max(0, h_start - 2) : hy0 + h_band_end, :],
                cv2.bitwise_not(rule_dil),
            )
            h_text[:, :ex] = 0
            h_text[:, sw - ex :] = 0
            tys, txs = np.where(h_text > 0)
            if len(txs) >= max(12, int(0.0004 * sw * sh / 10)):
                has_header = True
                tx0, tx1 = int(np.percentile(txs, 2)), int(np.percentile(txs, 98))
                ty0, ty1 = int(np.percentile(tys, 5)), int(np.percentile(tys, 95))
                t_cx = float(np.mean(txs)) / float(sw)
                if (tx1 - tx0) > 0.58 * sw:
                    mid_x0 = int(tx0 + 0.35 * (tx1 - tx0))
                    mid_x1 = int(tx0 + 0.65 * (tx1 - tx0))
                    hdr_align = "split" if int(h_text[:, mid_x0:mid_x1].sum()) < 6 else "center"
                elif t_cx < 0.42:
                    hdr_align = "left"
                elif t_cx > 0.58:
                    hdr_align = "right"
                else:
                    hdr_align = "center"

                if segs:
                    segs_sorted = sorted(segs, key=lambda s: 0.5 * (s[2] + s[3]))
                    y_groups: list[list[tuple[int, int, int, int]]] = []
                    for sg in segs_sorted:
                        yc = 0.5 * (sg[2] + sg[3])
                        if not y_groups or abs(yc - 0.5 * (y_groups[-1][0][2] + y_groups[-1][0][3])) > 5.0:
                            y_groups.append([sg])
                        else:
                            y_groups[-1].append(sg)
                    below_wide = 0
                    flanking = False
                    for grp in y_groups:
                        gy_mid = float(np.mean([0.5 * (s[2] + s[3]) for s in grp]))
                        total_w = sum(s[1] - s[0] for s in grp)
                        span_x0 = min(s[0] for s in grp)
                        span_x1 = max(s[1] for s in grp)
                        covers_mid = any(
                            s[0] <= (tx0 + 0.25 * (tx1 - tx0)) and s[1] >= (tx1 - 0.25 * (tx1 - tx0))
                            for s in grp
                        )
                        in_text_band = (ty0 - 3) <= gy_mid <= (ty1 + 5)
                        has_l = any(s[1] <= tx0 + max(10, int(0.015 * sw)) for s in grp)
                        has_r = any(s[0] >= tx1 - max(10, int(0.015 * sw)) for s in grp)
                        if in_text_band and not covers_mid and (has_l or has_r):
                            flanking = True
                        elif gy_mid >= ty1 - 3 and total_w >= 0.46 * sw and (span_x1 - span_x0) >= 0.52 * sw:
                            below_wide += 1
                    if flanking and below_wide == 0:
                        hdr_rule_style = "flanking_short"
                    elif below_wide >= 2:
                        hdr_rule_style = "double_below"
                    elif below_wide == 1:
                        hdr_rule_style = "full_below"

    # --- 2. Footer band (bottom-most whitespace-separated folio cluster in [88%, 98.5%]) ---
    has_footer = False
    ftr_align: str | None = None
    ftr_dec = "plain"
    printed_folio: int | None = None
    fy0 = int(0.88 * sh)
    fy1 = min(sh - 2, int(0.985 * sh))
    bot_zone = ink[fy0:fy1, :].copy()
    bot_zone[:, :ex] = 0
    bot_zone[:, sw - ex :] = 0
    row_sums_bot = bot_zone.sum(axis=1)
    active_bot = np.where(row_sums_bot >= 2)[0]
    footer_top_y = fy1
    if len(active_bot) >= 2:
        b_end = int(active_bot[-1]) + 1
        gap_thresh_f = max(6, int(0.012 * sh))
        b_start = max(0, int(active_bot[0]))
        run_zero = 0
        for r_i in range(b_end - 1, -1, -1):
            if row_sums_bot[r_i] < 2:
                run_zero += 1
                if run_zero >= gap_thresh_f:
                    b_start = r_i + run_zero
                    break
            else:
                run_zero = 0
        if (b_end - b_start) <= int(0.036 * sh):
            f_cluster = bot_zone[b_start:b_end, :]
            _fys, fxs = np.where(f_cluster > 0)
            if len(fxs) >= 8:
                fx0, fx1 = int(np.percentile(fxs, 2)), int(np.percentile(fxs, 98))
                f_span = (fx1 - fx0) / float(sw)
                if f_span <= 0.25:
                    has_footer = True
                    footer_top_y = fy0 + b_start
                    f_cx = float(np.mean(fxs)) / float(sw)
                    ftr_align = "left" if f_cx < 0.35 else ("right" if f_cx > 0.65 else "center")
                    # Pixel-level flanking-dot check
                    fn_lbl, _fl, fstats, _fc = cv2.connectedComponentsWithStats(f_cluster)
                    big_xs: list[tuple[int, int, int, int]] = []
                    dots_c: list[tuple[int, int]] = []
                    for fi in range(1, fn_lbl):
                        fx, fy, fw, fh, fa = fstats[fi]
                        if fh >= max(5, int(0.004 * sh)) and fa >= 6:
                            big_xs.append((int(fx), int(fx + fw), int(fy), int(fy + fh)))
                        elif 1 <= fw <= 10 and 1 <= fh <= 10 and 2 <= fa <= 65:
                            dots_c.append((int(fx + fw // 2), int(fy + fh // 2)))
                    if big_xs and len(dots_c) >= 2:
                        bx0, bx1 = min(b[0] for b in big_xs), max(b[1] for b in big_xs)
                        by_mid = 0.5 * (min(b[2] for b in big_xs) + max(b[3] for b in big_xs))
                        bh_d = max(5.0, max(b[3] for b in big_xs) - min(b[2] for b in big_xs))
                        l_dot = any(bx0 - 3.0 * bh_d <= dx < bx0 - 1 and abs(dy - by_mid) <= 0.50 * bh_d for dx, dy in dots_c)
                        r_dot = any(bx1 + 1 < dx <= bx1 + 3.0 * bh_d and abs(dy - by_mid) <= 0.50 * bh_d for dx, dy in dots_c)
                        if l_dot and r_dot:
                            ftr_dec = "dots"
                    if probe_folio_ocr:
                        pad = 10
                        c_y0 = max(0, fy0 + b_start - pad)
                        c_y1 = min(sh, fy0 + b_end + pad)
                        c_x0 = max(0, fx0 - 20)
                        c_x1 = min(sw, fx1 + 20)
                        f_num, ocr_dec = _ocr_tiny_folio_crop(g[c_y0:c_y1, c_x0:c_x1])
                        if f_num is not None:
                            printed_folio = f_num
                        if ocr_dec != "plain":
                            ftr_dec = ocr_dec

    # If no bottom folio OCR matched and probe requested, check header edge for in-header folio
    if probe_folio_ocr and printed_folio is None and has_header:
        c_y0 = max(0, hy0)
        c_y1 = min(sh, header_bottom_y + 4)
        for sx0, sx1 in ((ex, int(0.24 * sw)), (int(0.76 * sw), sw - ex)):
            f_num, _ = _ocr_tiny_folio_crop(g[c_y0:c_y1, sx0:sx1])
            if f_num is not None:
                printed_folio = f_num
                break

    # --- 3. Body Structural Archetype Analysis ([12%, 88%]) ---
    by0 = max(header_bottom_y + max(6, int(0.01 * sh)), int(0.11 * sh))
    by1 = min(footer_top_y - max(6, int(0.01 * sh)), int(0.89 * sh))
    if by1 <= by0 + 40:
        return PageArchetypeProfile(
            page_number=pnum,
            printed_folio=printed_folio,
            ink_ratio=round(ink_ratio, 4),
            has_header=has_header,
            header_rule_style=hdr_rule_style,
            header_align=hdr_align,
            has_footer=has_footer,
            footer_align=ftr_align,
            footer_decoration=ftr_dec,
        )

    body_ink = ink[by0:by1, :].copy()
    body_ink[:, :ex] = 0
    body_ink[:, sw - ex :] = 0
    body_hair = hair_ink[by0:by1, :].copy()
    body_hair[:, :ex] = 0
    body_hair[:, sw - ex :] = 0
    bh_px = by1 - by0

    # Body top content drop (chapter / section opener signal!)
    b_rows = np.where(body_ink.sum(axis=1) >= max(4, int(0.008 * sw)))[0]
    top_body_y_frac = float((by0 + int(b_rows[0])) / sh) if len(b_rows) > 0 else 0.50

    # Horizontal & vertical rules in body
    h_bridged_b = cv2.morphologyEx(
        body_hair, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
    )
    mid_wk = max(35, int(0.20 * sw))
    h_open_b = cv2.morphologyEx(
        h_bridged_b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (mid_wk, 1))
    )
    v_open_b = cv2.morphologyEx(
        body_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(16, int(0.025 * sh))))
    )

    # Connected horizontal lines
    n_hl, _hl, hstats, _hc = cv2.connectedComponentsWithStats(h_open_b)
    h_lines: list[tuple[int, int, int, int]] = []
    for i in range(1, n_hl):
        rx, ry, rw_s, rh_s, _ = hstats[i]
        if rw_s >= mid_wk and rh_s <= max(6, int(0.005 * sh)):
            h_lines.append((int(rx), int(rx + rw_s), int(ry), int(ry + rh_s)))

    n_vl, _vl, vstats, _vc = cv2.connectedComponentsWithStats(v_open_b)
    v_lines: list[tuple[int, int, int, int]] = []
    for i in range(1, n_vl):
        rx, ry, rw_s, rh_s, _ = vstats[i]
        if rh_s >= max(16, int(0.025 * sh)) and rw_s <= max(8, int(0.008 * sw)):
            v_lines.append((int(rx), int(rx + rw_s), int(ry), int(ry + rh_s)))

    # Classify horizontal rules: footnote separator vs table lattice vs closed box vs open body divider
    footnote_score = 0.0
    body_open_dividers = 0
    box_score = 0.0
    wide_h_count = 0
    for rx0, rx1, ry0, ry1 in h_lines:
        w_frac = (rx1 - rx0) / float(sw)
        y_abs_frac = (by0 + 0.5 * (ry0 + ry1)) / float(sh)
        # Footnote separator rule: short [16%..46%] width, flush at left text margin, lower half [48%..88%],
        # with NO sibling text/math ink to its right on the exact rule row band (rules out equation fraction bars!)
        if 0.16 <= w_frac <= 0.46 and rx0 < 0.23 * sw and 0.48 <= y_abs_frac <= 0.88:
            same_band_right = int(body_ink[max(0, ry0 - 2) : min(bh_px, ry1 + 2), min(sw, rx1 + 10) :].sum())
            if same_band_right < 18 and int(body_ink[min(bh_px - 1, ry1 + 3) :, :].sum()) > 60:
                footnote_score = max(footnote_score, 1.0)
        elif w_frac >= 0.48:
            wide_h_count += 1
            pad_y0, pad_y1 = max(0, ry0 - 10), min(bh_px, ry1 + 10)
            l_v = int(v_open_b[pad_y0:pad_y1, max(0, rx0 - 8) : min(sw, rx0 + 10)].sum()) > 8
            r_v = int(v_open_b[pad_y0:pad_y1, max(0, rx1 - 10) : min(sw, rx1 + 8)].sum()) > 8
            if l_v and r_v:
                box_score += 0.5
            elif not (l_v and r_v):
                body_open_dividers += 1

    # Table score: >=3 wide horizontal rules AND >=2 internal vertical dividers (or >=4 stacked wide horizontal rules)
    internal_v = sum(
        1 for vx0, vx1, vy0, vy1 in v_lines if 0.16 * sw <= 0.5 * (vx0 + vx1) <= 0.84 * sw
    )
    table_score = 0.0
    if wide_h_count >= 3 and (internal_v >= 2 or len(v_lines) >= 3):
        table_score = min(2.0, 0.35 * wide_h_count + 0.20 * internal_v)
    elif wide_h_count >= 4 and box_score == 0:
        table_score = min(1.5, 0.30 * wide_h_count)

    # Figure / diagram score: large connected component (after removing full-width table lines)
    fig_mask = cv2.bitwise_and(body_ink, cv2.bitwise_not(cv2.dilate(h_open_b, np.ones((3, 3), np.uint8))))
    fig_dil = cv2.dilate(fig_mask, np.ones((5, 5), dtype=np.uint8))
    n_fg, _fg, fg_stats, _ = cv2.connectedComponentsWithStats(fig_dil)
    figure_score = 0.0
    for i in range(1, n_fg):
        fx, fy, fw, fh, fa = fg_stats[i]
        if fw >= 0.16 * sw and fh >= 0.08 * sh and fh <= 0.55 * sh:
            # Exclude dense text blocks (text blocks have high fill in dilated mask > 0.55; line diagrams are sparse 0.05..0.48!)
            fill = float(fa) / max(float(fw * fh), 1.0)
            raw_fill = float(body_ink[fy : fy + fh, fx : fx + fw].mean())
            if 0.015 <= raw_fill <= 0.25 and fill <= 0.65 and table_score < 0.8:
                figure_score = max(figure_score, min(2.0, (fw * fh) / (0.04 * sw * sh)))

    # Text line band segmentation for opener / indented-quote / math / multi-col signals
    row_proj = body_ink.sum(axis=1) >= max(3, int(0.005 * sw))
    line_bands: list[tuple[int, int, int, int]] = []  # (y0, y1, x0, x1)
    in_run = False
    r0 = 0
    for yi, on in enumerate(row_proj):
        if on and not in_run:
            r0 = yi
            in_run = True
        elif not on and in_run:
            if yi - r0 >= max(5, int(0.004 * sh)):
                xs = np.where(body_ink[r0:yi, :].any(axis=0))[0]
                if len(xs) >= 4:
                    line_bands.append((r0, yi, int(xs[0]), int(xs[-1])))
            in_run = False

    # Estimate page left/right/bottom body margins from full-width prose lines (excluding tables/openers)
    left_m_frac: float | None = None
    right_m_frac: float | None = None
    bot_m_frac: float | None = None
    if len(line_bands) >= 6 and table_score < 0.8:
        wide_lbs = [lb for lb in line_bands if (lb[3] - lb[2]) >= 0.45 * sw]
        if len(wide_lbs) >= 4:
            lm = float(np.percentile([lb[2] for lb in wide_lbs], 10)) / float(sw)
            rm = (float(sw) - float(np.percentile([lb[3] for lb in wide_lbs], 90))) / float(sw)
            bm = (float(sh) - float(by0 + max(lb[1] for lb in line_bands))) / float(sh)
            height = float(np.median([end - start for start, end, _, _ in wide_lbs]))
            extent = _prose_extent(ink, ex, height)
            if extent is not None:
                top_body_y_frac = min(top_body_y_frac, extent[0] / sh)
                bm = min(bm, 1 - extent[1] / sh)
                # A rule-free candidate starting on the first regular prose row
                # is the body itself, even when it enters the header search zone.
                if has_header and hdr_rule_style == "none" and abs(hy0 + h_start - extent[0]) < height / 2:
                    has_header = False
                    hdr_align = None
            if 0.04 <= lm <= 0.28 and 0.04 <= rm <= 0.28:
                left_m_frac = round(lm, 4)
                right_m_frac = round(rm, 4)
            if 0.05 <= bm <= 0.26:
                bot_m_frac = round(bm, 4)

    # Missing running heads alone are common on ordinary prose pages.
    opener_score = 0.0
    if ink_ratio >= 0.025 and len(line_bands) >= 4 and top_body_y_frac >= 0.185:
        opener_score = 1.0 if has_header else 1.85

    # Indented quote score: >=4 consecutive text lines whose x0 is noticeably right of body's left margin
    indent_quote_score = 0.0
    math_score = 0.0
    if len(line_bands) >= 8 and table_score < 0.8:
        lefts = [lb[2] for lb in line_bands if (lb[3] - lb[2]) > 0.35 * sw]
        if lefts:
            base_left = float(np.percentile(lefts, 15))
            base_right = float(np.percentile([lb[3] for lb in line_bands], 85))
            # Count consecutive lines indented by 2.5%..8% of page width
            run_ind = 0
            max_run_ind = 0
            centered_short = 0
            for y0_b, y1_b, x0_b, x1_b in line_bands:
                lh = y1_b - y0_b
                lw = x1_b - x0_b
                ind_frac = (x0_b - base_left) / float(sw)
                if 0.022 <= ind_frac <= 0.085 and lw >= 0.45 * sw and lh <= int(0.024 * sh):
                    run_ind += 1
                    max_run_ind = max(max_run_ind, run_ind)
                else:
                    run_ind = 0
                # Centered display equation band
                if (
                    x0_b > base_left + 0.10 * sw
                    and x1_b < base_right - 0.08 * sw
                    and 0.06 * sw <= lw <= 0.62 * sw
                ):
                    centered_short += 1
            if max_run_ind >= 4:
                indent_quote_score = min(2.0, max_run_ind / 6.0)
            if centered_short >= 3:
                math_score = min(2.0, centered_short / 4.0)

    # Multi-column score: clean vertical white gutter in middle [42%..58%] of body with ink on both sides
    col_proj = body_ink.mean(axis=0)
    mid_c0, mid_c1 = int(0.42 * sw), int(0.58 * sw)
    gutter_cols = np.where(col_proj[mid_c0:mid_c1] < 0.008)[0]
    multi_col_score = 0.0
    if len(gutter_cols) >= max(8, int(0.015 * sw)):
        l_mass = float(body_ink[:, int(0.10 * sw) : mid_c0].mean())
        r_mass = float(body_ink[:, mid_c1 : int(0.90 * sw)].mean())
        if l_mass >= 0.03 and r_mass >= 0.03 and table_score < 0.8:
            multi_col_score = 1.0

    # Assign primary archetype label for clear exemplar tagging
    scored = [
        ("table", table_score),
        ("opener", opener_score),
        ("figure", figure_score),
        ("box", box_score),
        ("indent_quote", indent_quote_score),
        ("multi_col", multi_col_score),
        ("math", math_score),
        ("footnotes", footnote_score),
    ]
    best_arch, best_val = max(scored, key=lambda kv: kv[1])
    primary = best_arch if best_val >= 0.75 else "body"

    return PageArchetypeProfile(
        page_number=pnum,
        printed_folio=printed_folio,
        ink_ratio=round(ink_ratio, 4),
        top_body_y_frac=round(top_body_y_frac, 4),
        left_margin_frac=left_m_frac,
        right_margin_frac=right_m_frac,
        bottom_margin_frac=bot_m_frac,
        header_bottom_frac=round(header_bottom_y / float(sh), 4) if has_header else None,
        footer_top_frac=round(footer_top_y / float(sh), 4) if has_footer else None,
        has_header=has_header,
        header_rule_style=hdr_rule_style,
        header_align=hdr_align,
        has_footer=has_footer,
        footer_align=ftr_align,
        footer_decoration=ftr_dec,
        opener_score=round(opener_score, 3),
        table_score=round(table_score, 3),
        box_score=round(box_score, 3),
        figure_score=round(figure_score, 3),
        footnote_score=round(footnote_score, 3),
        indent_quote_score=round(indent_quote_score, 3),
        multi_col_score=round(multi_col_score, 3),
        math_score=round(math_score, 3),
        body_open_dividers=body_open_dividers,
        primary_archetype=primary,
    )


def scan_whole_book_census(
    pdf_path: str | Path,
    *,
    max_sample_pages: int = 44,
    scan_dpi: float = 144.0,
    max_exemplars: int = 6,
    excluded: Sequence[int] = (),
) -> WholeBookCensus:
    """Fast pure-CV Whole-Book Structural Census across an entire PDF (~4-8s for 450 pages)."""
    t0 = time.monotonic()
    src = Path(pdf_path)
    doc = pdfium.PdfDocument(str(src))
    total_pages = len(doc)
    blocked = set(excluded)
    sample_pages = [p for p in _select_strided_spread_pages(total_pages, max_sample_pages) if p not in blocked]
    if not sample_pages:
        sample_pages = [p for p in range(1, total_pages+1) if p not in blocked][:max_sample_pages]
    if not sample_pages:
        doc.close()
        raise ValueError("No pages available for whole-book census")
    seen_p = set(sample_pages)

    # Probe folio OCR on 10 evenly spaced sampled pages to lock frontmatter parity offset!
    ocr_probe_set = set(
        sample_pages
        if len(sample_pages) <= 10
        else [sample_pages[i] for i in np.linspace(0, len(sample_pages) - 1, 10, dtype=int)]
    )

    profiles: list[PageArchetypeProfile] = []
    fn_probe_grays: list[np.ndarray] = []
    scale = scan_dpi / 72.0
    try:
        for pnum in sample_pages:
            rgb = doc[pnum - 1].render(scale=scale).to_numpy()
            g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
            prof = _analyze_single_page_profile(g, pnum, probe_folio_ocr=(pnum in ocr_probe_set))
            profiles.append(prof)
            if prof.footnote_score >= 0.75 and len(fn_probe_grays) < 2:
                fn_probe_grays.append(g)

        # Fast secondary opener hunt if primary strided sample missed rare chapter openers on thick books
        if total_pages >= 80 and not any(pr.opener_score >= 0.85 for pr in profiles):
            extra_anchors = np.linspace(
                max(5, round(0.05 * total_pages)),
                max(6, total_pages - 8),
                18,
                dtype=int,
            )
            fast_scale = min(scale, 96.0 / 72.0)
            for ep in (int(x) for x in extra_anchors):
                if ep in blocked or ep in seen_p or ep < 1 or ep > total_pages:
                    continue
                seen_p.add(ep)
                rgb = doc[ep - 1].render(scale=fast_scale).to_numpy()
                g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
                prof = _analyze_single_page_profile(g, ep, probe_folio_ocr=False)
                if prof.opener_score >= 0.85:
                    profiles.append(prof)
                    break
    finally:
        doc.close()

    # Probe footnote marker style (`circled` vs `arabic`) on up to 2 footnote-bearing pages across the book
    fn_marker_votes: Counter[str] = Counter()
    for fg in fn_probe_grays:
        m_st = _probe_footnote_marker_style(fg)
        if m_st != "unknown":
            fn_marker_votes[m_st] += 1
    fn_marker_style = (
        "circled"
        if fn_marker_votes.get("circled", 0) >= 1
        else ("arabic" if fn_marker_votes.get("arabic", 0) >= 1 else "unknown")
    )

    # 1. Book-wide frontmatter parity consensus `(pdf_pnum - printed_folio) % 2`
    parity_votes: Counter[int] = Counter()
    for pr in profiles:
        if pr.printed_folio is not None:
            parity_votes[(pr.page_number - pr.printed_folio) % 2] += 1
    parity_flip = parity_votes.most_common(1)[0][0] if parity_votes else 0
    for pr in profiles:
        pr.printed_is_odd = ((pr.page_number - parity_flip) % 2) == 1

    # 2. Aggregate book-wide header/footer/divider consensus across ALL non-blank interior pages
    non_blank = [pr for pr in profiles if pr.ink_ratio >= 0.015] or profiles
    hdr_rule_votes: Counter[str] = Counter()
    hdr_odd_align: Counter[str] = Counter()
    hdr_even_align: Counter[str] = Counter()
    ftr_odd_align: Counter[str] = Counter()
    ftr_even_align: Counter[str] = Counter()
    ftr_dec_votes: Counter[str] = Counter()
    hdr_count = 0
    ftr_count = 0
    opener_pages = 0
    opener_no_hdr = 0
    body_div_pages = 0
    arch_counts: Counter[str] = Counter()
    inner_fracs: list[float] = []
    outer_fracs: list[float] = []
    top_fracs: list[float] = []
    bot_fracs: list[float] = []
    hdr_bot_fracs: list[float] = []
    ftr_top_fracs: list[float] = []

    for pr in non_blank:
        arch_counts[pr.primary_archetype] += 1
        if pr.header_bottom_frac is not None:
            hdr_bot_fracs.append(pr.header_bottom_frac)
        if pr.footer_top_frac is not None:
            ftr_top_fracs.append(pr.footer_top_frac)
        if pr.left_margin_frac is not None and pr.right_margin_frac is not None and pr.opener_score < 0.85:
            # Printed ODD (recto): inner = left (gutter), outer = right (fore-edge); EVEN (verso): mirrored!
            if pr.printed_is_odd:
                inner_fracs.append(pr.left_margin_frac)
                outer_fracs.append(pr.right_margin_frac)
            else:
                inner_fracs.append(pr.right_margin_frac)
                outer_fracs.append(pr.left_margin_frac)
            if 0.07 <= pr.top_body_y_frac <= 0.18:
                top_fracs.append(pr.top_body_y_frac)
            if pr.bottom_margin_frac is not None and pr.bottom_margin_frac <= 0.18:
                bot_fracs.append(pr.bottom_margin_frac)
        if pr.has_header:
            hdr_count += 1
            hdr_rule_votes[pr.header_rule_style] += 1
            if pr.header_align:
                (hdr_odd_align if pr.printed_is_odd else hdr_even_align)[pr.header_align] += 1
        if pr.opener_score >= 0.85:
            opener_pages += 1
            if not pr.has_header:
                opener_no_hdr += 1
        if pr.has_footer:
            ftr_count += 1
            if pr.footer_align:
                (ftr_odd_align if pr.printed_is_odd else ftr_even_align)[pr.footer_align] += 1
            ftr_dec_votes[pr.footer_decoration] += 1
        if pr.body_open_dividers >= 1 and pr.table_score < 0.8:
            body_div_pages += 1

    def _top(c: Counter[str], default: str | None = None) -> str | None:
        return c.most_common(1)[0][0] if c else default

    n_nb = max(len(non_blank), 1)
    hdr_rule = _top(hdr_rule_votes, "none") or "none"
    hdr_rule_conf = (
        round(hdr_rule_votes[hdr_rule] / max(sum(hdr_rule_votes.values()), 1), 3)
        if hdr_rule_votes
        else 0.0
    )
    # Prefer `dots`/`dashes`/`brackets` if detected on >= 35% of footer pages (dots are tiny at 144 DPI!)
    ftr_dec = "plain"
    if ftr_dec_votes:
        tot_fd = sum(ftr_dec_votes.values())
        for cand in ("dots", "dashes", "brackets"):
            if ftr_dec_votes[cand] >= max(2, round(0.30 * tot_fd)):
                ftr_dec = cand
                break

    # 3. Stratified Whole-Book Exemplar Selection (guaranteed odd+even mirror + every major archetype!)
    exemplars: list[int] = []
    roles: dict[int, str] = {}

    def _pick_best(cands: list[PageArchetypeProfile], key_fn: Any, role_name: str) -> None:
        avail = [c for c in cands if c.page_number not in roles and c.ink_ratio >= 0.025]
        if not avail:
            return
        best = max(avail, key=key_fn)
        exemplars.append(best.page_number)
        roles[best.page_number] = role_name

    # Slot 1 & 2: Cleanest PRINTED ODD and PRINTED EVEN body pages (guaranteed mirror pair!)
    body_cands = [
        p for p in non_blank
        if (p.has_header or p.left_margin_frac is not None)
        and p.table_score < 0.8 and p.opener_score < 0.85
    ]
    _pick_best(
        [p for p in body_cands if p.printed_is_odd],
        lambda p: (p.footnote_score > 0, -abs(p.ink_ratio - 0.11), p.math_score),
        "odd_body",
    )
    _pick_best(
        [p for p in body_cands if not p.printed_is_odd],
        lambda p: (p.footnote_score > 0, -abs(p.ink_ratio - 0.11), p.math_score),
        "even_body",
    )
    # Slot 3..6: Highest-scoring unique archetypes present in this book!
    archetype_slots = [
        ("opener", lambda p: p.opener_score, 0.85),
        ("table", lambda p: p.table_score, 0.70),
        ("figure", lambda p: p.figure_score, 0.65),
        ("indent_quote", lambda p: p.indent_quote_score, 0.65),
        ("box", lambda p: p.box_score, 0.75),
        ("multi_col", lambda p: p.multi_col_score, 0.75),
        ("math", lambda p: p.math_score, 0.75),
        ("footnotes", lambda p: p.footnote_score, 0.75),
    ]
    for rname, sfn, thresh in archetype_slots:
        if len(exemplars) >= max_exemplars:
            break
        qual = [p for p in non_blank if sfn(p) >= thresh and p.page_number not in roles]
        if qual:
            _pick_best(qual, sfn, rname)

    return WholeBookCensus(
        source_pdf=str(src),
        total_pages=total_pages,
        pages_scanned=len(profiles),
        sampled_pages=sorted(seen_p),
        excluded_pages=sorted(blocked),
        scan_seconds=round(time.monotonic() - t0, 2),
        printed_parity_flip=parity_flip,
        folio_samples_verified=sum(parity_votes.values()),
        header_present_frac=round(hdr_count / n_nb, 3),
        header_rule_style=hdr_rule,
        header_rule_confidence=hdr_rule_conf,
        header_rule_votes=dict(hdr_rule_votes),
        header_odd_align=_top(hdr_odd_align),
        header_even_align=_top(hdr_even_align),
        openers_suppress_header=(opener_pages >= 2 and opener_no_hdr >= max(1, opener_pages // 2)),
        footer_present=(ftr_count / n_nb) >= 0.45,
        footer_present_frac=round(ftr_count / n_nb, 3),
        footer_odd_align=_top(ftr_odd_align),
        footer_even_align=_top(ftr_even_align),
        footer_decoration=ftr_dec,
        footer_decoration_votes=dict(ftr_dec_votes),
        body_divider_rule_pages=body_div_pages,
        body_divider_rule_frac=round(body_div_pages / n_nb, 3),
        footnote_marker_style=fn_marker_style,
        margin_inner_frac=round(float(np.median(inner_fracs)), 4) if inner_fracs else None,
        margin_outer_frac=round(float(np.median(outer_fracs)), 4) if outer_fracs else None,
        margin_top_frac=round(float(np.percentile(top_fracs, 25)), 4) if top_fracs else None,
        margin_bottom_frac=round(float(np.percentile(bot_fracs, 25)), 4) if bot_fracs else None,
        header_bottom_frac=round(float(np.median(hdr_bot_fracs)), 4) if hdr_bot_fracs else None,
        footer_top_frac=round(float(np.median(ftr_top_fracs)), 4) if ftr_top_fracs else None,
        archetype_counts=dict(arch_counts),
        exemplar_pages=exemplars,
        exemplar_roles=roles,
        profiles=profiles,
    )


def render_whole_book_exemplars(
    pdf_path: str | Path,
    census: WholeBookCensus,
    dpi: float = 240.0,
) -> dict[int, np.ndarray]:
    """Render ONLY the selected 6-8 whole-book exemplar pages at crisp resolution for Stage-1 VLM."""
    doc = pdfium.PdfDocument(str(pdf_path))
    scale = dpi / 72.0
    out: dict[int, np.ndarray] = {}
    try:
        for pnum in census.exemplar_pages:
            if 1 <= pnum <= len(doc):
                rgb = doc[pnum - 1].render(scale=scale).to_numpy()
                out[pnum] = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    finally:
        doc.close()
    return out


def build_whole_book_visual_boards(
    exemplar_grays: dict[int, np.ndarray],
    census: WholeBookCensus,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Build (1) 2x3 Whole-Book Archetype Contact Sheet, and (2) Mirrored Odd/Even Header+Footer Strip Sheet."""
    picks = [p for p in census.exemplar_pages if p in exemplar_grays][:6]
    if not picks:
        return None, None

    # Board 1: 2x3 Archetype Contact Sheet (every tile tagged with TRUE printed parity + archetype role!)
    th = 720
    tiles: list[np.ndarray] = []
    for pn in picks:
        g = exemplar_grays[pn]
        tw = max(160, round(g.shape[1] * th / max(g.shape[0], 1)))
        bgr = cv2.cvtColor(cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        parity = "ODD" if census.is_printed_odd(pn) else "EVEN"
        role = census.exemplar_roles.get(pn, "body").upper()
        tag = f"p.{pn} ({parity}) [{role}]"
        cv2.rectangle(bgr, (0, 0), (min(tw, 285), 26), (242, 242, 248), -1)
        cv2.putText(bgr, tag, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 20, 185), 2, cv2.LINE_AA)
        tiles.append(bgr)
    mw = max(t.shape[1] for t in tiles)
    padded = [
        t if t.shape[1] == mw else np.hstack([t, np.full((th, mw - t.shape[1], 3), 255, dtype=np.uint8)])
        for t in tiles
    ]
    sep_v = np.full((th, 8, 3), 205, dtype=np.uint8)
    if len(padded) <= 3:
        row_items: list[np.ndarray] = []
        for idx, t in enumerate(padded):
            if idx > 0:
                row_items.append(sep_v)
            row_items.append(t)
        contact_sheet = np.hstack(row_items)
    else:
        while len(padded) < 6:
            padded.append(np.full((th, mw, 3), 255, dtype=np.uint8))
        r1 = np.hstack([padded[0], sep_v, padded[1], sep_v, padded[2]])
        r2 = np.hstack([padded[3], sep_v, padded[4], sep_v, padded[5]])
        contact_sheet = np.vstack([r1, np.full((8, r1.shape[1], 3), 205, dtype=np.uint8), r2])

    # Board 2: High-res Mirrored ODD + EVEN Header & Footer Zoom Sheet
    odds = [p for p in picks if census.is_printed_odd(p) and census.exemplar_roles.get(p) != "opener"][:2]
    evens = [p for p in picks if not census.is_printed_odd(p) and census.exemplar_roles.get(p) != "opener"][:2]
    hf_picks = sorted(set(odds + evens))[:4] or picks[:3]
    rows: list[np.ndarray] = []
    target_w = 1080
    for pn in hf_picks:
        g = exemplar_grays[pn]
        sh, sw = g.shape[:2]
        band_h = max(40, round(0.125 * sh))
        sc = target_w / max(sw, 1)
        nh = max(36, round(band_h * sc))
        top_b = cv2.cvtColor(cv2.resize(g[:band_h, :], (target_w, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        bot_b = cv2.cvtColor(cv2.resize(g[sh - band_h :, :], (target_w, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        parity = "PRINTED ODD" if census.is_printed_odd(pn) else "PRINTED EVEN"
        hdr1 = np.full((22, target_w, 3), 235, dtype=np.uint8)
        cv2.putText(hdr1, f"WHOLE-BOOK HEADER - PDF p.{pn} ({parity})", (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 180), 1, cv2.LINE_AA)
        hdr2 = np.full((22, target_w, 3), 235, dtype=np.uint8)
        cv2.putText(hdr2, f"WHOLE-BOOK FOOTER - PDF p.{pn} ({parity})", (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 20, 20), 1, cv2.LINE_AA)
        rows.extend([hdr1, top_b, hdr2, bot_b, np.full((6, target_w, 3), 180, dtype=np.uint8)])
    hf_sheet = np.vstack(rows) if rows else None

    return contact_sheet, hf_sheet


def build_whole_book_detail_crops(
    exemplar_grays: dict[int, np.ndarray],
    census: WholeBookCensus,
    target_w: int = 1080,
) -> np.ndarray | None:
    """Board 3: Crisp native-resolution zoomed crops of fine typographic archetypes (table, footnotes, quote, theorem/opener)."""
    prof_by_p = {pr.page_number: pr for pr in census.profiles}
    strips: list[np.ndarray] = []

    def _add_crop(pn: int, y0_frac: float, y1_frac: float, label: str) -> None:
        g = exemplar_grays.get(pn)
        if g is None:
            return
        sh, sw = g.shape[:2]
        y0 = max(0, int(y0_frac * sh))
        y1 = min(sh, max(y0 + 40, int(y1_frac * sh)))
        crop = g[y0:y1, :]
        sc = target_w / max(sw, 1)
        nh = max(60, min(360, round((y1 - y0) * sc)))
        bgr = cv2.cvtColor(cv2.resize(crop, (target_w, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        hdr = np.full((22, target_w, 3), 232, dtype=np.uint8)
        cv2.putText(hdr, label, (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 90, 25), 1, cv2.LINE_AA)
        strips.extend([hdr, bgr, np.full((6, target_w, 3), 190, dtype=np.uint8)])

    # Pick up to 4 informative fine-detail bands from the selected exemplars
    used_roles: set[str] = set()
    for pn in census.exemplar_pages:
        if len(strips) >= 12:  # 4 crops x 3 elements
            break
        role = census.exemplar_roles.get(pn, "body")
        pr = prof_by_p.get(pn)
        if role == "table" and "table" not in used_roles:
            _add_crop(pn, 0.14, 0.52, f"DETAIL: TABLE STYLE & RULES - PDF p.{pn}")
            used_roles.add("table")
        elif role == "indent_quote" and "indent_quote" not in used_roles:
            _add_crop(pn, 0.25, 0.62, f"DETAIL: INDENTED BLOCKQUOTE FONT & INDENT - PDF p.{pn}")
            used_roles.add("indent_quote")
        elif role == "opener" and "opener" not in used_roles:
            _add_crop(pn, 0.10, 0.46, f"DETAIL: CHAPTER/SECTION OPENER HEADING - PDF p.{pn}")
            used_roles.add("opener")
        elif role == "box" and "box" not in used_roles:
            _add_crop(pn, 0.16, 0.55, f"DETAIL: THEOREM / CALLOUT BOX STYLE - PDF p.{pn}")
            used_roles.add("box")
        elif role == "math" and "math" not in used_roles:
            _add_crop(pn, 0.20, 0.56, f"DETAIL: MATH / THEOREM / PROOF TYPOGRAPHY - PDF p.{pn}")
            used_roles.add("math")
        elif pr is not None and pr.footnote_score >= 0.75 and "footnotes" not in used_roles:
            _add_crop(pn, 0.62, 0.92, f"DETAIL: FOOTNOTE SEPARATOR & MARKER STYLE - PDF p.{pn}")
            used_roles.add("footnotes")

    # Ensure footnote detail is included if ANY exemplar has footnotes
    if "footnotes" not in used_roles and len(strips) < 12:
        for pn in census.exemplar_pages:
            pr = prof_by_p.get(pn)
            if pr is not None and pr.footnote_score >= 0.75:
                _add_crop(pn, 0.62, 0.92, f"DETAIL: FOOTNOTE SEPARATOR & MARKER STYLE - PDF p.{pn}")
                break

    return np.vstack(strips) if strips else None


def probe_exemplar_period_style(
    exemplar_grays: dict[int, np.ndarray],
    census: WholeBookCensus,
) -> tuple[str, str, dict[str, int]] | None:
    """Measure whole-book 2D period glyph topology (`．` solid dot vs `。` hollow circle) on body exemplars.

    Uses connected-component Euler/hole topology right after CJK sentence endings on up to 2 whole-book
    body exemplar pages (~0.3s), eliminating small-sample period-style errors on 1-page math/table runs!
    """
    picks = [
        pn
        for pn in census.exemplar_pages
        if pn in exemplar_grays and census.exemplar_roles.get(pn) in ("odd_body", "even_body", "math", "indent_quote")
    ][:2]
    if not picks:
        return None

    hollow_votes = 0
    solid_votes = 0
    eng = _get_rapidocr_engine()

    for pn in picks:
        g = exemplar_grays[pn]
        sh, sw = g.shape[:2]
        if sh < 400 or sw < 300:
            continue
        # Crop middle body region [14%..84%] to avoid running headers/folios
        body = g[int(0.14 * sh) : int(0.84 * sh), :]
        bgr = cv2.cvtColor(body, cv2.COLOR_GRAY2BGR)
        try:
            res = eng(bgr)
        except Exception:  # noqa: BLE001, S112
            continue
        boxes = getattr(res, "boxes", None)
        txts = getattr(res, "txts", None)
        if boxes is None or txts is None:
            continue

        paper = float(np.percentile(body, 92))
        thr = max(60.0, paper - 34.0)
        for box, txt in zip(boxes, txts):
            s = str(txt).strip()
            if len(s) < 6:
                continue
            # Check lines containing a CJK character immediately followed by a period (`。`, `．`, or `.`)
            period_positions = [
                m.start() + 1 for m in re.finditer(r"[\u4e00-\u9fff][。．.]", s)
            ]
            if not period_positions:
                continue
            pts = np.asarray(box, dtype=np.float32)
            x0, y0 = max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min()))
            x1, y1 = min(body.shape[1], int(pts[:, 0].max())), min(body.shape[0], int(pts[:, 1].max()))
            lh = y1 - y0
            lw = x1 - x0
            if lh < 10 or lw < 40:
                continue
            line_patch = body[max(0, y0 - 2) : min(body.shape[0], y1 + 2), x0:x1]
            bin_l = (line_patch.astype(np.float32) < thr).astype(np.uint8) * 255
            for p_idx in period_positions:
                # Approximate horizontal window of this period character along the line
                frac = (p_idx + 0.5) / max(len(s), 1)
                cx = int(frac * lw)
                win_half = max(10, int(lh * 1.15))
                wx0, wx1 = max(0, cx - win_half), min(lw, cx + win_half)
                sub = bin_l[:, wx0:wx1]
                if sub.size == 0:
                    continue
                # Find compact lower-half period-sized connected components
                n_cc, _lbl, stats, cents = cv2.connectedComponentsWithStats(sub)
                best_comp = None
                for ci in range(1, n_cc):
                    cc_x, cc_y, cc_w, cc_h, cc_a = stats[ci]
                    cy_rel = cents[ci][1] / max(sub.shape[0], 1)
                    if (
                        0.48 <= cy_rel <= 0.96
                        and 0.12 * lh <= cc_w <= 0.55 * lh
                        and 0.12 * lh <= cc_h <= 0.55 * lh
                        and 0.60 <= (cc_w / max(cc_h, 1)) <= 1.65
                        and cc_a >= 4
                    ):
                        best_comp = (cc_x, cc_y, cc_w, cc_h, cc_a)
                        break
                if best_comp is None:
                    continue
                cc_x, cc_y, cc_w, cc_h, cc_a = best_comp
                patch_cc = sub[max(0, cc_y - 1) : min(sub.shape[0], cc_y + cc_h + 1), max(0, cc_x - 1) : min(sub.shape[1], cc_x + cc_w + 1)]
                # Check if component has an enclosed interior hole (hollow `。`) vs solid filled dot (`．`)
                _cnts, hier = cv2.findContours(patch_cc, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                has_hole = hier is not None and any(int(h_row[3]) >= 0 for h_row in hier[0])
                fill_ratio = float(cc_a) / max(float(cc_w * cc_h), 1.0)
                if has_hole and fill_ratio < 0.72:
                    hollow_votes += 1
                elif not has_hole and (
                    (fill_ratio >= 0.45 and max(cc_w, cc_h) <= 0.34 * lh) or fill_ratio >= 0.62
                ):
                    solid_votes += 1

    total = hollow_votes + solid_votes
    if total < 3:
        return None
    votes = {"hollow_circle": hollow_votes, "solid_dot": solid_votes}
    if solid_votes > hollow_votes * 1.4:
        return "fullwidth_dot", "．", votes
    return "hollow_circle", "。", votes
