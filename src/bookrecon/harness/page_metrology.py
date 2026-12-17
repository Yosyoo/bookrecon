"""Shared page-level metrology, visual contact-sheet builders, and reference manifests for VLM layout."""

from __future__ import annotations

import json
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..glyphs.font_catalog import InferredFontPalette, MultiScriptFontCatalog
from ..program import BookProgram
from ..spec.template import BookTemplate
from ..typst_engine.compiler import _emit_table_typst
from ..typst_engine.palette import BookTypstPalette, RichFrame, TableGridData
from .text_regions import TextRegion, format_text_regions_manifest

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_NUM_TAG = re.compile(r"(?:\(\d+[-–]\d+\)|\b\d+\.\d+\b|\(\d+\))")
_RE_FENCE = re.compile(r"^```(?:typst|typ)?\s*|\s*```$", flags=re.DOTALL | re.IGNORECASE)


def _append_trace(trace_file: Path, record: dict[str, Any]) -> None:
    record.setdefault("ts", round(time.time(), 3))
    with trace_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _strip_code_fence(raw: str) -> str:
    s = raw.strip()
    m = re.search(r"```(?:typst|typ)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return _RE_FENCE.sub("", s).strip()


def _extract_balanced_slot(src: str, slot_name: str) -> tuple[str | None, str]:
    """Extract `#<slot_name>[...]` with balanced brackets and return `(slot_content, remaining_src)`."""
    pat = re.compile(rf"#{re.escape(slot_name)}\s*\[")
    m = pat.search(src)
    if not m:
        return None, src
    start = m.start()
    idx = m.end()
    depth = 1
    in_str = False
    esc = False
    while idx < len(src) and depth > 0:
        ch = src[idx]
        if esc:
            esc = False
        elif ch == "\\" and in_str:
            esc = True
        elif ch == '"':
            in_str = not in_str
        elif not in_str:
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
        idx += 1
    if depth != 0:
        return None, src
    content = src[m.end() : idx - 1].strip()
    remaining = (src[:start] + src[idx:]).strip()
    return content, remaining


def _split_page_slots(body_src: str) -> tuple[str | None, str | None, str]:
    """Extract optional `#header-slot[...]` and `#footer-slot[...]` from a composed page body."""
    hdr, rem = _extract_balanced_slot(body_src, "header-slot")
    ftr, rem = _extract_balanced_slot(rem, "footer-slot")
    return hdr, ftr, rem


_RE_PURE_FOLIO = re.compile(r"^\s*[·•‧∙.．\-—–\[\(【]*\s*(\d{1,4})\s*[·•‧∙.．\-—–\]\)】]*\s*$")


def _extract_printed_folio_num(prog_page: dict[str, Any], ph: float) -> int | None:
    """Extract the true printed page number from folio/header lines (never grabbing footnote years/codes!)."""
    lines = prog_page.get("lines", []) or []
    # 1. Bottom-most lines first (explicit folio role prioritized, must match pure folio syntax!)
    bottom_cands: list[tuple[int, float, str]] = []
    for ln in lines:
        sb = ln.get("source_bbox_bp")
        txt = str(ln.get("text", "")).strip()
        if not txt or not sb or len(sb) != 4:
            continue
        y0, _y1 = float(sb[1]), float(sb[3])
        role = str(ln.get("style_id", ""))
        if role == "folio" or y0 > 0.88 * ph:
            bottom_cands.append((0 if role == "folio" else 1, -y0, txt))
    bottom_cands.sort()
    for _prio, _neg_y, txt in bottom_cands:
        m = _RE_PURE_FOLIO.match(txt)
        if m:
            return int(m.group(1))

    # 2. Running header edge folio (leading `18  第1章...` or trailing `... 213`)
    for ln in lines:
        sb = ln.get("source_bbox_bp")
        txt = str(ln.get("text", "")).strip()
        if not txt or not sb or len(sb) != 4:
            continue
        y1 = float(sb[3])
        role = str(ln.get("style_id", ""))
        if role == "header" or y1 < 0.095 * ph:
            m_lead = re.match(r"^(\d{1,4})\s+\S", txt)
            m_trail = re.search(r"\S\s+(\d{1,4})$", txt)
            m = m_lead or m_trail
            if m:
                return int(m.group(1))
    return None


def _detect_printed_parity(prog_page: dict[str, Any], pdf_pnum: int, ph: float) -> bool:
    """Detect true printed odd/even parity from clean folio/header digits (accounts for frontmatter offset!)."""
    folio = _extract_printed_folio_num(prog_page, ph)
    if folio is not None:
        return (folio % 2) == 1
    return (pdf_pnum % 2) == 1


def _infer_book_printed_parities(
    program: BookProgram,
    default_ph: float,
) -> dict[int, bool]:
    """Infer book-wide true printed parity per page using consensus frontmatter offset `(pdf_pnum - folio)`."""
    offsets: Counter[int] = Counter()
    direct: dict[int, bool] = {}
    pages = program.content.get("pages", []) or []
    for pg in pages:
        pnum = int(pg["page_number"])
        ph = float(pg.get("height_bp", default_ph))
        folio = _extract_printed_folio_num(pg, ph)
        if folio is not None:
            direct[pnum] = (folio % 2) == 1
            offsets[(pnum - folio) % 2] += 1
    consensus_parity_flip = offsets.most_common(1)[0][0] if offsets else 0
    out: dict[int, bool] = {}
    for pg in pages:
        pnum = int(pg["page_number"])
        if pnum in direct:
            out[pnum] = direct[pnum]
        else:
            out[pnum] = ((pnum - consensus_parity_flip) % 2) == 1
    return out


def _measure_page_horizontal_margins(
    prog_page: dict[str, Any],
    program: BookProgram,
    template: BookTemplate,
    pw: float,
    pnum: int,
) -> tuple[float, float]:
    """Measure full-page `(margin_left_bp, margin_right_bp)` safely across 1-column and 2-column pages."""
    max_hm = max(56.0, 0.18 * pw)
    margins = program.spec.margins_odd_pt if (pnum % 2 == 1) else program.spec.margins_even_pt
    if margins is None:
        margins = program.spec.margins_odd_pt or program.spec.margins_even_pt
    m_l = float(margins[0]) if margins else float(template.margin_inner_bp)
    m_r = max(18.0, pw - float(margins[1])) if margins else float(template.margin_outer_bp)

    xs0: list[float] = []
    xs1: list[float] = []
    for ln in prog_page.get("lines", []) or []:
        sb = ln.get("source_bbox_bp")
        if sb and len(sb) == 4 and (float(sb[2]) - float(sb[0])) >= 20.0:
            xs0.append(float(sb[0]))
            xs1.append(float(sb[2]))
    for nt in prog_page.get("nontext_blocks", []) or []:
        bb = nt.get("bbox_bp")
        if bb and len(bb) == 4:
            xs0.append(float(bb[0]))
            xs1.append(float(bb[2]))

    if xs0 and xs1:
        obs_l = max(18.0, min(xs0) - 2.0)
        obs_r = max(18.0, pw - max(xs1) - 2.0)
        if m_l > max_hm and obs_l <= max_hm:
            m_l = obs_l
        if m_r > max_hm and obs_r <= max_hm:
            m_r = obs_r
        if obs_r < m_r - 12.0 and obs_r >= 18.0:
            m_r = obs_r
        if obs_l < m_l - 12.0 and obs_l >= 18.0:
            m_l = obs_l

    return round(min(max(18.0, m_l), max_hm), 2), round(min(max(18.0, m_r), max_hm), 2)


def _measure_page_vertical_bands(
    prog_page: dict[str, Any],
    template: BookTemplate,
    ph: float,
) -> tuple[float, float, float, float]:
    """Measure per-page `(margin_top_bp, margin_bottom_bp, header_ascent_bp, footer_descent_bp)`."""
    max_margin = max(64.0, 0.16 * ph)
    m_top = min(max(22.0, float(template.margin_top_bp)), max_margin)
    m_bot = min(max(22.0, float(template.margin_bottom_bp)), max_margin)
    hdr_ascent = 10.0
    ftr_descent = 10.0

    body_tops: list[float] = []
    body_bots: list[float] = []
    hdr_bots: list[float] = []
    ftr_tops: list[float] = []

    for ln in prog_page.get("lines", []) or []:
        sb = ln.get("source_bbox_bp")
        if not sb or len(sb) != 4:
            continue
        y0, y1 = float(sb[1]), float(sb[3])
        role = str(ln.get("style_id", "body"))
        if role == "header" or y1 < 0.085 * ph:
            hdr_bots.append(y1)
        elif role == "folio" or y0 > 0.90 * ph:
            ftr_tops.append(y0)
        else:
            body_tops.append(y0)
            body_bots.append(y1)

    for nt in prog_page.get("nontext_blocks", []) or []:
        bb = nt.get("bbox_bp")
        if bb and len(bb) == 4:
            body_tops.append(float(bb[1]))
            body_bots.append(float(bb[3]))

    if body_tops:
        obs_top = min(body_tops)
        if 22.0 <= obs_top <= max_margin:
            m_top = max(22.0, obs_top - 2.0)
    if body_bots:
        obs_bot = ph - max(body_bots)
        if 22.0 <= obs_bot <= max_margin:
            m_bot = max(22.0, min(m_bot, obs_bot - 2.0))
        elif obs_bot > max_margin:
            m_bot = min(m_bot, 52.0)

    if hdr_bots:
        m_top = max(m_top, max(hdr_bots) + 6.0)
        m_top = min(m_top, max_margin)
        gap = m_top - max(hdr_bots)
        hdr_ascent = max(4.0, min(gap, m_top - 12.0))
    if ftr_tops:
        ftr_space = ph - min(ftr_tops)
        m_bot = max(m_bot, min(max_margin, ftr_space + 12.0))
        gap = min(ftr_tops) - (ph - m_bot)
        ftr_descent = max(4.0, min(gap, m_bot - 12.0))

    return (
        round(min(max(22.0, m_top), max_margin), 2),
        round(min(max(22.0, m_bot), max_margin), 2),
        round(max(4.0, hdr_ascent), 2),
        round(max(4.0, ftr_descent), 2),
    )


def _build_contact_sheet(
    scan_grays: dict[int, np.ndarray],
    max_pages: int = 4,
    printed_parity: dict[int, bool] | None = None,
) -> np.ndarray | None:
    if not scan_grays:
        return None
    pnums = sorted(scan_grays.keys())
    picks = (
        pnums
        if len(pnums) <= max_pages
        else [pnums[i] for i in np.linspace(0, len(pnums) - 1, max_pages, dtype=int)]
    )
    tiles: list[np.ndarray] = []
    th = 840
    for pn in picks:
        g = scan_grays[pn]
        tw = max(160, round(g.shape[1] * th / max(g.shape[0], 1)))
        bgr = cv2.cvtColor(cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        is_odd = printed_parity.get(pn, (pn % 2) == 1) if printed_parity else ((pn % 2) == 1)
        tag = f"PDF p.{pn} (PRINTED {'ODD' if is_odd else 'EVEN'})"
        cv2.rectangle(bgr, (0, 0), (265, 26), (245, 245, 245), -1)
        cv2.putText(bgr, tag, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 20, 190), 2, cv2.LINE_AA)
        tiles.append(bgr)
    mw = max(t.shape[1] for t in tiles)
    padded = [
        t
        if t.shape[1] == mw
        else np.hstack([t, np.full((th, mw - t.shape[1], 3), 255, dtype=np.uint8)])
        for t in tiles
    ]
    if len(padded) <= 2:
        return np.hstack(padded)
    while len(padded) < 4:
        padded.append(np.full((th, mw, 3), 255, dtype=np.uint8))
    sep_v = np.full((th, 8, 3), 210, dtype=np.uint8)
    r1 = np.hstack([padded[0], sep_v, padded[1]])
    r2 = np.hstack([padded[2], sep_v, padded[3]])
    return np.vstack([r1, np.full((8, r1.shape[1], 3), 210, dtype=np.uint8), r2])


def _build_header_footer_zoom_sheet(
    scan_grays: dict[int, np.ndarray],
    max_pages: int = 4,
    printed_parity: dict[int, bool] | None = None,
) -> np.ndarray | None:
    """Build a crisp high-res zoomed strip sheet of the TOP 13% and BOTTOM 13% using TRUE printed parity."""
    if not scan_grays:
        return None
    pnums = sorted(scan_grays.keys())

    def _is_odd(pn: int) -> bool:
        return printed_parity.get(pn, (pn % 2) == 1) if printed_parity else ((pn % 2) == 1)

    odds = [p for p in pnums if _is_odd(p)][:2]
    evens = [p for p in pnums if not _is_odd(p)][:2]
    picks = sorted(set(odds + evens))[:max_pages] or pnums[:max_pages]
    rows: list[np.ndarray] = []
    target_w = 1040
    for pn in picks:
        g = scan_grays[pn]
        sh, sw = g.shape[:2]
        band_h = max(40, round(0.13 * sh))
        top_crop = g[:band_h, :]
        bot_crop = g[sh - band_h :, :]
        sc = target_w / max(sw, 1)
        nh = max(36, round(band_h * sc))
        top_b = cv2.cvtColor(
            cv2.resize(top_crop, (target_w, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR
        )
        bot_b = cv2.cvtColor(
            cv2.resize(bot_crop, (target_w, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR
        )
        parity = "PRINTED ODD" if _is_odd(pn) else "PRINTED EVEN"
        hdr1 = np.full((22, target_w, 3), 235, dtype=np.uint8)
        cv2.putText(
            hdr1,
            f"TOP 13% (HEADER) - PDF p.{pn} ({parity})",
            (10, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (20, 20, 180),
            1,
            cv2.LINE_AA,
        )
        hdr2 = np.full((22, target_w, 3), 235, dtype=np.uint8)
        cv2.putText(
            hdr2,
            f"BOTTOM 13% (FOOTER / FOLIO) - PDF p.{pn} ({parity})",
            (10, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 20, 20),
            1,
            cv2.LINE_AA,
        )
        rows.extend([hdr1, top_b, hdr2, bot_b, np.full((6, target_w, 3), 180, dtype=np.uint8)])
    return np.vstack(rows) if rows else None


def _analyze_book_rule_geometry(
    program: BookProgram,
    scan_grays: dict[int, np.ndarray],
    printed_parity: dict[int, bool],
) -> dict[str, Any]:
    """Objective pixel-morphology detector for header rule style, footer parity/alignment, and body divider rules.

    100% general across publishers (zero book-specific heuristics):
      - Distinguishes `flanking_short` (horizontal rules on the SAME y-band as header text, broken across text)
        vs `full_below` (single wide continuous rule strictly below header text) vs `double_below` vs `none`.
      - Measures odd/even header & footer alignment from true printed parity.
      - Detects open-ended full-width thin divider rules inside the body band (e.g. top/bottom example rules).
    """
    hdr_rule_votes: Counter[str] = Counter()
    hdr_odd_align: Counter[str] = Counter()
    hdr_even_align: Counter[str] = Counter()
    ftr_present_votes = 0
    ftr_total_pages = 0
    ftr_odd_align: Counter[str] = Counter()
    ftr_even_align: Counter[str] = Counter()
    ftr_dec_votes: Counter[str] = Counter()
    body_divider_pages = 0
    page_has_header: dict[int, bool] = {}
    page_has_header_rule: dict[int, bool] = {}

    prog_by_pnum = {
        int(pg["page_number"]): pg for pg in program.content.get("pages", []) or []
    }

    for pnum, g in sorted(scan_grays.items()):
        sh, sw = g.shape[:2]
        if sh < 200 or sw < 150:
            continue
        paper = float(np.percentile(g, 92))
        ink = (g.astype(np.float32) < max(60.0, paper - 26.0)).astype(np.uint8)
        # Faint hairline mask (for 0.4pt thin printed rules at 300 DPI)
        hair_ink = (g.astype(np.float32) < max(60.0, paper - 18.0)).astype(np.uint8)
        is_odd = printed_parity.get(pnum, (pnum % 2) == 1)
        ex = max(4, int(0.03 * sw))

        # --- 1. Header band: isolate ONLY the top-most whitespace-separated row cluster ---
        page_has_header[pnum] = False
        page_has_header_rule[pnum] = False
        hy0 = max(2, int(0.015 * sh))
        hy_lim = max(hy0 + 24, int(0.115 * sh))
        top_zone = hair_ink[hy0:hy_lim, :].copy()
        top_zone[:, :ex] = 0
        top_zone[:, sw - ex :] = 0
        row_sums_top = top_zone.sum(axis=1)
        active_top = np.where(row_sums_top >= max(3, int(0.004 * sw)))[0]
        if len(active_top) >= 3:
            # Find first vertical whitespace gap >= 1.6% of page height after header starts
            h_start = int(active_top[0])
            gap_thresh = max(10, int(0.016 * sh))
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
            # Include a small 14px margin below header text in case a full underline sits just beneath it
            h_band_end = min(top_zone.shape[0], h_end + max(8, int(0.008 * sh)))
            # Only treat as a genuine running header if compact (height < 5.5% of page)
            if (h_end - h_start) <= int(0.055 * sh):
                h_ink = top_zone[max(0, h_start - 2) : h_band_end, :].copy()
                # Bridge 1-3px scan-noise breaks in thin horizontal rules before opening
                h_bridged = cv2.morphologyEx(
                    h_ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))
                )
                min_rw = max(18, int(0.028 * sw))
                h_open = cv2.morphologyEx(
                    h_bridged,
                    cv2.MORPH_OPEN,
                    cv2.getStructuringElement(cv2.MORPH_RECT, (min_rw, 1)),
                )
                tall_blobs = cv2.morphologyEx(
                    h_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9))
                )
                h_rules = cv2.bitwise_and(h_open, cv2.bitwise_not(tall_blobs))

                n_lbl, _lbls, stats, _cents = cv2.connectedComponentsWithStats(h_rules)
                segs: list[tuple[int, int, int, int]] = []
                for idx in range(1, n_lbl):
                    rx, ry, rw_s, rh_s, _area = stats[idx]
                    if rw_s >= min_rw and rh_s <= 8:
                        segs.append((int(rx), int(rx + rw_s), int(ry), int(ry + rh_s)))

                rule_dil = cv2.dilate(h_rules, np.ones((3, 3), dtype=np.uint8))
                h_text = cv2.bitwise_and(
                    ink[hy0 + max(0, h_start - 2) : hy0 + h_band_end, :],
                    cv2.bitwise_not(rule_dil),
                )
                h_text[:, :ex] = 0
                h_text[:, sw - ex :] = 0
                tys, txs = np.where(h_text > 0)
                if len(txs) >= 20:
                    page_has_header[pnum] = True
                    tx0, tx1 = int(np.percentile(txs, 2)), int(np.percentile(txs, 98))
                    ty0, ty1 = int(np.percentile(tys, 5)), int(np.percentile(tys, 95))
                    t_cx = float(np.mean(txs)) / float(sw)
                    if (tx1 - tx0) > 0.58 * sw:
                        mid_x0 = int(tx0 + 0.35 * (tx1 - tx0))
                        mid_x1 = int(tx0 + 0.65 * (tx1 - tx0))
                        h_al = "split" if int(h_text[:, mid_x0:mid_x1].sum()) < 8 else "center"
                    elif t_cx < 0.42:
                        h_al = "left"
                    elif t_cx > 0.58:
                        h_al = "right"
                    else:
                        h_al = "center"
                    (hdr_odd_align if is_odd else hdr_even_align)[h_al] += 1

                    if not segs:
                        hdr_rule_votes["none"] += 1
                    else:
                        segs_sorted = sorted(segs, key=lambda s: 0.5 * (s[2] + s[3]))
                        y_groups: list[list[tuple[int, int, int, int]]] = []
                        for sg in segs_sorted:
                            yc = 0.5 * (sg[2] + sg[3])
                            if not y_groups or abs(
                                yc - 0.5 * (y_groups[-1][0][2] + y_groups[-1][0][3])
                            ) > 6.0:
                                y_groups.append([sg])
                            else:
                                y_groups[-1].append(sg)

                        below_wide_groups = 0
                        flanking_group = False
                        for grp in y_groups:
                            gy_mid = float(np.mean([0.5 * (s[2] + s[3]) for s in grp]))
                            total_w = sum(s[1] - s[0] for s in grp)
                            span_x0 = min(s[0] for s in grp)
                            span_x1 = max(s[1] for s in grp)
                            covers_text_mid = any(
                                s[0] <= (tx0 + 0.25 * (tx1 - tx0))
                                and s[1] >= (tx1 - 0.25 * (tx1 - tx0))
                                for s in grp
                            )
                            in_text_band = (ty0 - 4) <= gy_mid <= (ty1 + 6)
                            has_left_flank = any(s[1] <= tx0 + 18 for s in grp)
                            has_right_flank = any(s[0] >= tx1 - 18 for s in grp)
                            if in_text_band and not covers_text_mid and (has_left_flank or has_right_flank):
                                flanking_group = True
                            elif (
                                gy_mid >= ty1 - 3
                                and total_w >= 0.48 * sw
                                and (span_x1 - span_x0) >= 0.55 * sw
                            ):
                                below_wide_groups += 1

                        if flanking_group and below_wide_groups == 0:
                            hdr_rule_votes["flanking_short"] += 1
                            page_has_header_rule[pnum] = True
                        elif below_wide_groups >= 2:
                            hdr_rule_votes["double_below"] += 1
                            page_has_header_rule[pnum] = True
                        elif below_wide_groups == 1:
                            hdr_rule_votes["full_below"] += 1
                            page_has_header_rule[pnum] = True
                        else:
                            hdr_rule_votes["none"] += 1

        # --- 2. Footer band: isolate ONLY the bottom-most whitespace-separated folio cluster ---
        ftr_total_pages += 1
        fy0 = int(0.88 * sh)
        fy1 = min(sh - 2, int(0.985 * sh))
        bot_zone = ink[fy0:fy1, :].copy()
        bot_zone[:, :ex] = 0
        bot_zone[:, sw - ex :] = 0
        row_sums_bot = bot_zone.sum(axis=1)
        active_bot = np.where(row_sums_bot >= 2)[0]
        if len(active_bot) >= 3:
            b_end = int(active_bot[-1]) + 1
            gap_thresh_f = max(8, int(0.012 * sh))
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
            if (b_end - b_start) <= int(0.035 * sh):
                f_cluster = bot_zone[b_start:b_end, :]
                _fys, fxs = np.where(f_cluster > 0)
                if len(fxs) >= 10:
                    f_span = (int(np.percentile(fxs, 98)) - int(np.percentile(fxs, 2))) / float(sw)
                    if f_span <= 0.25:
                        ftr_present_votes += 1
                        f_cx = float(np.mean(fxs)) / float(sw)
                        f_al = "left" if f_cx < 0.35 else ("right" if f_cx > 0.65 else "center")
                        (ftr_odd_align if is_odd else ftr_even_align)[f_al] += 1
                        pg_d = prog_by_pnum.get(pnum)
                        ocr_matched_dec = False
                        if pg_d:
                            ph_bp = float(pg_d.get("height_bp", 650.0))
                            for ln in pg_d.get("lines", []) or []:
                                sb = ln.get("source_bbox_bp")
                                txt = str(ln.get("text", "")).strip()
                                if sb and float(sb[1]) > 0.88 * ph_bp and txt and _RE_PURE_FOLIO.match(txt):
                                    if re.search(r"[·•‧∙.．]\s*\d+\s*[·•‧∙.．]", txt):
                                        ftr_dec_votes["dots"] += 1
                                        ocr_matched_dec = True
                                    elif re.search(r"[-—–]\s*\d+\s*[-—–]", txt):
                                        ftr_dec_votes["dashes"] += 1
                                        ocr_matched_dec = True
                                    elif re.search(r"[\[\(【]\s*\d+\s*[\]\)】]", txt):
                                        ftr_dec_votes["brackets"] += 1
                                        ocr_matched_dec = True
                        if not ocr_matched_dec:
                            # Pixel-level flanking-dot check: tiny compact dots on BOTH left & right of digits!
                            fn_lbl, _fl, fstats, _fc = cv2.connectedComponentsWithStats(f_cluster)
                            big_xs: list[tuple[int, int, int, int]] = []
                            dots_c: list[tuple[int, int]] = []
                            for fi in range(1, fn_lbl):
                                fx, fy, fw, fh, fa = fstats[fi]
                                if fh >= max(8, int(0.004 * sh)) and fa >= 12:
                                    big_xs.append((int(fx), int(fx + fw), int(fy), int(fy + fh)))
                                elif 2 <= fw <= 14 and 2 <= fh <= 14 and 4 <= fa <= 120:
                                    dots_c.append((int(fx + fw // 2), int(fy + fh // 2)))
                            if big_xs and len(dots_c) >= 2:
                                bx0 = min(b[0] for b in big_xs)
                                bx1 = max(b[1] for b in big_xs)
                                by_mid = 0.5 * (min(b[2] for b in big_xs) + max(b[3] for b in big_xs))
                                bh_dig = max(6.0, max(b[3] for b in big_xs) - min(b[2] for b in big_xs))
                                l_dot = any(
                                    bx0 - 2.8 * bh_dig <= dx < bx0 - 2 and abs(dy - by_mid) <= 0.45 * bh_dig
                                    for dx, dy in dots_c
                                )
                                r_dot = any(
                                    bx1 + 2 < dx <= bx1 + 2.8 * bh_dig and abs(dy - by_mid) <= 0.45 * bh_dig
                                    for dx, dy in dots_c
                                )
                                if l_dot and r_dot:
                                    ftr_dec_votes["dots"] += 1
                                else:
                                    ftr_dec_votes["plain"] += 1
                            else:
                                ftr_dec_votes["plain"] += 1

        # --- 3. Body open-ended full-width horizontal divider rules (e.g. top/bottom example rules) ---
        by0, by1 = int(0.13 * sh), int(0.87 * sh)
        b_ink = cv2.morphologyEx(
            hair_ink[by0:by1, :],
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)),
        )
        wide_k = max(60, int(0.55 * sw))
        b_hopen = cv2.morphologyEx(
            b_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wide_k, 1))
        )
        b_vopen = cv2.morphologyEx(
            ink[by0:by1, :],
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(24, int(0.025 * sh)))),
        )
        n_bl, _bl, bstats, _bc = cv2.connectedComponentsWithStats(b_hopen)
        open_dividers = 0
        for idx in range(1, n_bl):
            bx, by, bw_s, bh_s, _ba = bstats[idx]
            if bw_s >= wide_k and bh_s <= 7:
                pad_y0 = max(0, by - 12)
                pad_y1 = min(b_vopen.shape[0], by + bh_s + 12)
                left_v = int(b_vopen[pad_y0:pad_y1, max(0, bx - 8) : min(sw, bx + 10)].sum()) > 10
                right_v = (
                    int(b_vopen[pad_y0:pad_y1, max(0, bx + bw_s - 10) : min(sw, bx + bw_s + 8)].sum())
                    > 10
                )
                if not (left_v and right_v):
                    open_dividers += 1
        if open_dividers >= 1:
            body_divider_pages += 1

    def _top(c: Counter[str], default: str | None = None) -> str | None:
        return c.most_common(1)[0][0] if c else default

    hdr_rule = _top(hdr_rule_votes, "none")
    hdr_rule_conf = (
        round(hdr_rule_votes[hdr_rule] / max(sum(hdr_rule_votes.values()), 1), 2)
        if hdr_rule and hdr_rule_votes
        else 0.0
    )
    return {
        "header_rule_style": hdr_rule,
        "header_rule_confidence": hdr_rule_conf,
        "header_rule_votes": dict(hdr_rule_votes),
        "header_odd_align": _top(hdr_odd_align),
        "header_even_align": _top(hdr_even_align),
        "footer_present": ftr_present_votes >= max(1, (ftr_total_pages + 1) // 2) if ftr_total_pages else False,
        "footer_odd_align": _top(ftr_odd_align),
        "footer_even_align": _top(ftr_even_align),
        "footer_decoration": _top(ftr_dec_votes, "plain"),
        "footer_decoration_votes": dict(ftr_dec_votes),
        "body_divider_rule_pages": body_divider_pages,
        "page_has_header": page_has_header,
        "page_has_header_rule": page_has_header_rule,
        "pages_analyzed": ftr_total_pages,
    }


def analyze_page_top_header_hint(
    prog_page: dict[str, Any],
    *,
    body_size_pt: float = 10.0,
    body_pitch_pt: float | None = None,
    layout_boxes: list[dict[str, Any]] | None = None,
    has_header_rule: bool = False,
    clean_header_title: str | None = None,
    parity_consensus_title: str | None = None,
    pixel_has_header: bool | None = None,
) -> dict[str, Any]:
    """Compute a soft hint distinguishing a running header from a top-of-page paragraph heading.

    Uses only objective physical & cross-page evidence: top-band text, vertical gap to the next
    line, top horizontal rule presence, relative glyph height, layout role, and cross-page
    consensus match. Never hard-overrides the VLM.
    """
    ph = float(prog_page.get("height_bp", 630.0) or 630.0)
    b_size = max(7.0, float(body_size_pt or prog_page.get("body_size_pt") or 10.0))
    b_pitch = float(body_pitch_pt or (1.55 * b_size))

    positioned: list[dict[str, Any]] = []
    for ln in prog_page.get("lines", []) or []:
        txt = str(ln.get("text", "")).strip()
        sb = ln.get("source_bbox_bp")
        if not txt or not sb or len(sb) != 4:
            continue
        x0, y0, x1, y1 = (float(v) for v in sb)
        if y1 <= y0 or x1 <= x0:
            continue
        positioned.append(
            {
                "txt": txt,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "h": y1 - y0,
                "style_id": str(ln.get("style_id") or "body"),
                "layout_label": str(ln.get("layout_label") or "") or None,
            }
        )
    positioned.sort(key=lambda item: (round(item["y0"], 1), item["x0"]))
    top_lines = [p for p in positioned if p["y0"] < 0.135 * ph]
    if not top_lines:
        return {
            "assessment": "absent",
            "top_text": "",
            "gap_to_next_pt": None,
            "has_top_rule": bool(has_header_rule),
            "matches_consensus": False,
            "layout_role": None,
            "size_ratio": None,
            "pixel_has_header": pixel_has_header,
        }

    top = top_lines[0]
    next_below = next((p for p in positioned if p["y0"] >= top["y1"] - 1.0 and p is not top), None)
    gap_pt = round(next_below["y0"] - top["y1"], 2) if next_below is not None else None

    lay_role = top["layout_label"]
    if layout_boxes:
        area = max(1.0, (top["x1"] - top["x0"]) * (top["y1"] - top["y0"]))
        best_ov = 0.40
        for lb in layout_boxes:
            bb = lb.get("bbox_bp")
            if not bb or len(bb) != 4:
                continue
            ix0, iy0 = max(top["x0"], float(bb[0])), max(top["y0"], float(bb[1]))
            ix1, iy1 = min(top["x1"], float(bb[2])), min(top["y1"], float(bb[3]))
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            ov = ((ix1 - ix0) * (iy1 - iy0)) / area
            if ov >= best_ov:
                best_ov = ov
                lay_role = str(lb.get("role") or lb.get("label") or "")

    size_ratio = round(top["h"] / b_size, 2)
    consensus_ref = (clean_header_title or parity_consensus_title or "").strip()
    matches_consensus = False
    if consensus_ref:
        norm_top = re.sub(r"\s+", "", top["txt"])
        norm_ref = re.sub(r"\s+", "", consensus_ref)
        if norm_ref and (norm_ref in norm_top or norm_top in norm_ref):
            matches_consensus = True
        else:
            from .master_ornament import _edit_distance

            lim = max(2, int(0.35 * max(len(norm_top), len(norm_ref))))
            matches_consensus = _edit_distance(norm_top, norm_ref) <= lim

    is_title_role = lay_role in ("title", "doc_title", "paragraph_title") or top["style_id"] in ("heading", "h1", "h2", "h3")
    is_header_role = lay_role == "header" or top["style_id"] == "header"
    large_heading_size = size_ratio >= 1.18
    wide_header_gap = gap_pt is not None and gap_pt >= max(10.0, 0.9 * b_pitch)

    if (matches_consensus or has_header_rule) and not is_title_role:
        assessment = "likely_header"
    elif (is_title_role or large_heading_size) and not matches_consensus and not has_header_rule:
        assessment = "likely_top_heading"
    elif pixel_has_header is False and not matches_consensus and not has_header_rule:
        assessment = "absent" if top["y0"] >= 0.11 * ph else "likely_top_heading"
    elif is_header_role and wide_header_gap and size_ratio <= 1.08:
        assessment = "likely_header"
    else:
        assessment = "ambiguous"

    return {
        "assessment": assessment,
        "top_text": top["txt"][:60],
        "gap_to_next_pt": gap_pt,
        "has_top_rule": bool(has_header_rule),
        "matches_consensus": matches_consensus,
        "layout_role": lay_role,
        "size_ratio": size_ratio,
        "pixel_has_header": pixel_has_header,
    }


def _build_page_reference_manifest(
    prog_page: dict[str, Any],
    palette: BookTypstPalette,
    asset_staging_dir: Path,
    body_h_bp: float,
    *,
    prebuilt_tables: dict[int, tuple[str, list[str]]] | None = None,
    expected_body_x0: float | None = None,
    line_fonts: dict[int, Any] | None = None,
    body_script: str = "songti",
    layout_boxes: list[dict[str, Any]] | None = None,
    formula_refs: list[Any] | None = None,
    clean_header_title: str | None = None,
    text_regions: dict[str, TextRegion] | None = None,
    top_header_hint: dict[str, Any] | None = None,
) -> tuple[str, str, list[str]]:
    """Build concise, high-recall content + prebuilt vector figure & `#table` asset manifest."""
    asset_staging_dir.mkdir(parents=True, exist_ok=True)
    parts: list[str] = [
        f"=== PAGE PHYSICAL BUDGET: usable body height ~ {body_h_bp:.0f}pt (MUST fit on 1 page!) ==="
    ]
    ref_texts: list[str] = []
    ref_lines: list[str] = []

    nt_blocks = prog_page.get("nontext_blocks", []) or []
    if nt_blocks:
        parts.append("=== PREBUILT VECTOR ASSETS (REUSE VERBATIM — ZERO RASTER!) ===")
        for idx, nt in enumerate(nt_blocks):
            bx0, by0, bx1, by1 = (float(v) for v in nt["bbox_bp"])
            bw, bh = round(max(8.0, bx1 - bx0), 1), round(max(8.0, by1 - by0), 1)
            if nt.get("kind") == "table" and prebuilt_tables and idx in prebuilt_tables:
                wrapped_tbl, tbl_texts = prebuilt_tables[idx]
                cap = str(nt.get("caption", "")).strip()
                note = str(nt.get("note", "")).strip()
                parts.append(
                    f"[TABLE #{idx + 1}] pos=({bx0:.0f}..{bx1:.0f}, y={by0:.0f}..{by1:.0f})pt, w={bw}pt, h={bh}pt"
                    + (f", caption={cap!r}" if cap else "")
                    + (f", note={note!r}" if note else "")
                    + "\nPrebuilt 300-DPI grid-verified Typst `#table-block` snippet (EMBED VERBATIM — DO NOT rewrite columns/colspans!):\n"
                    f"```typst\n{wrapped_tbl}\n```"
                )
                ref_texts.extend(tbl_texts)
                if cap:
                    ref_lines.append(cap)
                if note:
                    ref_lines.append(note)
            elif nt.get("kind") == "table" and nt.get("table_rows"):
                cap = str(nt.get("caption", "")).strip()
                note = str(nt.get("note", "")).strip()
                t_fr = RichFrame(
                    frame_id=f"tbl-{idx}",
                    kind="table",
                    x_bp=bx0,
                    y_bp=by0,
                    width_bp=bw,
                    height_bp=bh,
                    size_pt=8.5,
                    table_data=TableGridData(
                        table_style=nt.get("table_style") or "full_grid",
                        rows=nt["table_rows"],
                        col_widths_frac=nt.get("col_widths_frac"),
                        row_heights_frac=nt.get("row_heights_frac"),
                        col_alignments=nt.get("col_alignments"),
                        caption=cap,
                        note=note,
                    ),
                )
                tbl_typ = _emit_table_typst(t_fr, palette)
                m_inner = re.search(r"(#table\(.*?\)\n)", tbl_typ, flags=re.DOTALL)
                clean_tbl = m_inner.group(1).strip() if m_inner else tbl_typ
                cap_arg = f"caption: [{cap}], " if cap else ""
                note_arg = f"note: [{note}], " if note else ""
                wrapped_tbl = f"#table-block({cap_arg}{note_arg}[\n{clean_tbl}\n])"
                parts.append(
                    f"[TABLE #{idx + 1}] pos=({bx0:.0f}..{bx1:.0f}, y={by0:.0f}..{by1:.0f})pt, w={bw}pt, h={bh}pt"
                    + (f", caption={cap!r}" if cap else "")
                    + (f", note={note!r}" if note else "")
                    + f"\nPrebuilt exact Typst `#table-block` snippet (reuse directly!):\n```typst\n{wrapped_tbl}\n```"
                )
                if cap:
                    ref_texts.append(cap)
                    ref_lines.append(cap)
                if note:
                    ref_texts.append(note)
                    ref_lines.append(note)
                for row in nt["table_rows"]:
                    for cell in row:
                        ct = str(cell.get("text", "")).strip()
                        if ct:
                            ref_texts.append(ct)
            elif nt.get("kind") == "table":
                cap = str(nt.get("caption", "")).strip()
                note = str(nt.get("note", "")).strip()
                parts.append(
                    f"[TABLE #{idx + 1}] pos=({bx0:.0f}..{bx1:.0f}, y={by0:.0f}..{by1:.0f})pt, w={bw}pt, h={bh}pt"
                    + (f", caption={cap!r}" if cap else "")
                    + (f", note={note!r}" if note else "")
                    + "\nRead every row, column, header, and merged cell directly from the scan image and emit a clean "
                    "`#table-block(caption: [...], note: [...])[#table(columns: (...), ...)]`!"
                )
                if cap:
                    ref_texts.append(cap)
                    ref_lines.append(cap)
                if note:
                    ref_texts.append(note)
                    ref_lines.append(note)
            else:
                ap = str(nt.get("asset_path") or "").strip()
                if not ap or ap.lower() == "none" or not Path(ap).is_file():
                    continue
                dst = asset_staging_dir / Path(ap).name
                if dst.resolve() != Path(ap).resolve():
                    shutil.copy2(ap, dst)
                cap = str(nt.get("caption", "")).strip()
                parts.append(
                    f"[F{idx + 1}] vector pos=({bx0:.0f}..{bx1:.0f}, y={by0:.0f}..{by1:.0f})pt"
                    + (f", caption={cap!r}" if cap else "")
                )
                if cap:
                    ref_texts.append(cap)
                    ref_lines.append(cap)

    suppress_top_as_header = bool(
        clean_header_title
        and (top_header_hint is None or top_header_hint.get("assessment") != "likely_top_heading")
    )
    if suppress_top_as_header and clean_header_title:
        parts.append(
            f"\n=== CROSS-PAGE CONSENSUS RUNNING HEADER (Soft reference — omit if this page has no running header; master logo is auto-embedded by `book_theme.typ`!) ===\n"
            f"  [HEADER-CONSENSUS] {clean_header_title}"
        )
        ref_texts.append(clean_header_title)
        ref_lines.append(clean_header_title)

    if text_regions:
        reg_block = format_text_regions_manifest(text_regions)
        if reg_block:
            parts.append("\n" + reg_block)

    if formula_refs:
        parts.append(
            "\n=== LOCAL ONNX DISPLAY FORMULA REFERENCE "
            "(PP-FormulaNet+ LaTeX — cross-check with scan; you may pass LaTeX directly into `#mitex(...)` / `#mi(...)` or Typst `$ ... $`, keeping exact `\\\\` line breaks!) ==="
        )
        for fi, fref in enumerate(formula_refs, 1):
            fb = fref.bbox_bp if hasattr(fref, "bbox_bp") else fref["bbox_bp"]
            fl = fref.latex if hasattr(fref, "latex") else fref["latex"]
            parts.append(f"  [FORMULA #{fi}] (x={fb[0]:.0f}..{fb[2]:.0f}, y={fb[1]:.0f}..{fb[3]:.0f}) {fl}")

    if layout_boxes:
        role_counts: Counter[str] = Counter()
        for lb in layout_boxes:
            r_name = str(lb.get("role") or lb.get("label") or "")
            if r_name in ("toc", "reference", "formula_number", "aside", "table", "title", "footnote", "source_note"):
                role_counts[r_name] += 1
        if role_counts:
            summary_items = ", ".join(f"{k}={v}" for k, v in role_counts.most_common())
            parts.append(f"\n=== VISUAL LAYOUT REGIONS (PP-DocLayoutV3): {summary_items} ===")

    def _layout_role_for_box(lx0: float, ly0: float, lx1: float, ly1: float) -> str | None:
        if not layout_boxes:
            return None
        area = max(1.0, (lx1 - lx0) * (ly1 - ly0))
        best_r: str | None = None
        best_ov = 0.42
        for lb in layout_boxes:
            bb = lb.get("bbox_bp")
            if not bb or len(bb) != 4:
                continue
            ix0, iy0 = max(lx0, float(bb[0])), max(ly0, float(bb[1]))
            ix1, iy1 = min(lx1, float(bb[2])), min(ly1, float(bb[3]))
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            ov = ((ix1 - ix0) * (iy1 - iy0)) / area
            if ov >= best_ov:
                best_ov = ov
                best_r = str(lb.get("role") or lb.get("label") or "")
        return best_r

    indexed_raw_lines = sorted(
        (
            (i, ln)
            for i, ln in enumerate(prog_page.get("lines", []) or [])
            if not ln.get("is_watermark_artifact")
        ),
        key=lambda pair: (round(float(pair[1].get("baseline_y_bp", 0.0)), 1), float(pair[1].get("x_bp", 0.0))),
    )
    # Filter OCR noise that falls squarely inside decorative stamps/header logos/seals detected by PP-DocLayoutV3,
    # and suppress raw top-margin header OCR lines when `clean_header_title` already supplies the isolated consensus header.
    if layout_boxes or suppress_top_as_header:
        filtered_indexed = []
        for oidx, ln in indexed_raw_lines:
            sb = ln.get("source_bbox_bp")
            if sb and len(sb) == 4:
                lx0_f, ly0_f, lx1_f, ly1_f = (float(v) for v in sb)
                lay_r = _layout_role_for_box(lx0_f, ly0_f, lx1_f, ly1_f) if layout_boxes else None
                if lay_r == "stamp_or_seal":
                    continue
                is_title_like = lay_r in ("title", "doc_title", "paragraph_title") or str(ln.get("style_id", "")) in (
                    "heading",
                    "h1",
                    "h2",
                    "h3",
                )
                if (
                    suppress_top_as_header
                    and not is_title_like
                    and (
                        lay_r == "header"
                        or str(ln.get("style_id", "")) == "header"
                        or ly0_f < 0.085 * float(prog_page.get("height_bp", 630.0) or 630.0)
                    )
                ):
                    continue
            filtered_indexed.append((oidx, ln))
        indexed_raw_lines = filtered_indexed
    raw_lines = [ln for _, ln in indexed_raw_lines]
    # Compute objective page text-column bounds (`body_x0`, `body_x1`) from BODY lines only,
    # anchored by `expected_body_x0` (book-wide locked margin) so full-page indented quotes
    # (e.g. an entire page inside a 2em blockquote) never collapse `body_x0` onto the 2em edge!
    body_pt_est = max(8.0, float(prog_page.get("body_size_pt", 10.0) or 10.0))
    page_w_est = float(prog_page.get("width_bp", 450.0) or 450.0)
    page_h_est = float(prog_page.get("height_bp", 630.0) or 630.0)
    nt_boxes = [
        tuple(float(v) for v in nt["bbox_bp"])
        for nt in nt_blocks
        if nt.get("bbox_bp") and len(nt["bbox_bp"]) == 4
    ]
    line_spans: list[tuple[float, float]] = []
    for ln in raw_lines:
        role_i = str(ln.get("style_id", "body"))
        sb = ln.get("source_bbox_bp")
        lx0 = float(sb[0]) if sb else float(ln.get("x_bp", 0.0))
        ly0 = float(sb[1]) if sb else float(ln.get("baseline_y_bp", 0.0))
        lx1 = float(sb[2]) if sb else (lx0 + float(ln.get("width_bp", 0.0)))
        if role_i in ("header", "folio") or ly0 < 0.075 * page_h_est or ly0 > 0.925 * page_h_est:
            continue
        if (lx1 - lx0) >= 0.42 * page_w_est and not ln.get("is_formula"):
            line_spans.append((lx0, lx1))
    if line_spans:
        page_x0 = float(np.percentile([s[0] for s in line_spans], 12))
        body_x1 = float(np.percentile([s[1] for s in line_spans], 88))
        # If the entire page is shifted right by >=1.3em relative to the book's locked body margin
        # (e.g. a full page of 2em-indented blockquote), keep the book's true body_x0!
        if expected_body_x0 is not None and (page_x0 - expected_body_x0) >= 1.3 * body_pt_est:
            body_x0 = float(expected_body_x0)
        else:
            body_x0 = page_x0
    else:
        body_x0 = float(expected_body_x0) if expected_body_x0 is not None else 0.12 * page_w_est
        body_x1 = 0.88 * page_w_est
    body_w_est = max(120.0, body_x1 - body_x0)
    body_mid = 0.5 * (body_x0 + body_x1)

    # Pre-extract geometric records for paragraph-start vs wrapped-continuation classification.
    # CRITICAL: NEVER tag wrapped lines 2..N of an indented paragraph as `[FLUSH-LEFT]`!
    parsed_lines: list[dict[str, Any]] = []
    for orig_idx, ln in indexed_raw_lines:
        txt = str(ln.get("text", "")).strip()
        if not txt:
            continue
        sb = ln.get("source_bbox_bp")
        x0 = float(sb[0]) if sb else float(ln.get("x_bp", 0.0))
        y0 = float(sb[1]) if sb else float(ln.get("baseline_y_bp", 0.0))
        x1 = float(sb[2]) if sb else (x0 + float(ln.get("width_bp", 0.0)))
        y1 = float(sb[3]) if sb else (y0 + body_pt_est)
        role = str(ln.get("style_id", "body"))
        lay_r_p = _layout_role_for_box(x0, y0, x1, y1) if layout_boxes else None
        is_top_heading = (
            lay_r_p in ("title", "doc_title", "paragraph_title")
            or role in ("heading", "h1", "h2", "h3")
            or (
                top_header_hint is not None
                and top_header_hint.get("assessment") == "likely_top_heading"
                and y0 < 0.135 * page_h_est
            )
        )
        lf = line_fonts.get(orig_idx) if line_fonts else None
        parsed_lines.append(
            {
                "txt": txt,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "lw": max(0.0, x1 - x0),
                "role": role,
                "is_formula": bool(ln.get("is_formula")),
                "is_margin": (
                    role == "folio"
                    or y0 > 0.925 * page_h_est
                    or (not is_top_heading and (role == "header" or y0 < 0.075 * page_h_est))
                ),
                "onnx_script": lf.script_class if lf is not None else None,
                "onnx_weight": lf.weight_class if lf is not None else None,
                "onnx_conf": float(lf.confidence) if lf is not None else 0.0,
            }
        )

    dys = [
        parsed_lines[i]["y0"] - parsed_lines[i - 1]["y0"]
        for i in range(1, len(parsed_lines))
        if not parsed_lines[i]["is_margin"]
        and not parsed_lines[i - 1]["is_margin"]
        and 0.8 * body_pt_est <= (parsed_lines[i]["y0"] - parsed_lines[i - 1]["y0"]) <= 2.4 * body_pt_est
    ]
    pitch_est = float(np.median(dys)) if dys else 1.55 * body_pt_est

    # Identify sustained 2em-left-shifted blockquotes (e.g. Kaiti/Fangsong archival quotes):
    # A run of lines at `x0 >= body_x0 + 1.25em` is a blockquote ONLY when at least one line in the run
    # reaches the right edge MID-SENTENCE (not terminated by sentence-ending punctuation!) AND the very next
    # wrapped line STAYS shifted at `>= 1.25em` (excluding bold lead-in items that happen to be 1 line long!).
    is_quote_line = [False] * len(parsed_lines)
    _non_quote_lay = frozenset(
        {"toc", "reference", "table", "title", "caption", "footnote", "source_note", "formula_number"}
    )
    _line_lay_roles = [_layout_role_for_box(p["x0"], p["y0"], p["x1"], p["y1"]) for p in parsed_lines]
    _fn_starts = ("①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩")
    _sent_end = ("。", "．", ".", "！", "!", "？", "?", "：", ":")
    _re_leadin = re.compile(
        r"^(?:例\s*\d+|解\b|答\b|证明\b|证\b|定理\b|引理\b|推论\b|定义\b|命题\b|性质\b|注\b|评注\b|小结\b"
        r"|Theorem\b|Lemma\b|Proposition\b|Definition\b|Corollary\b|Proof\b|Remark\b|Example\b|Solution\b"
        r"|\d{1,2}\.\s)"
    )
    i = 0
    while i < len(parsed_lines):
        cur = parsed_lines[i]
        if (
            cur["is_margin"]
            or cur["is_formula"]
            or _line_lay_roles[i] in _non_quote_lay
            or cur["txt"].startswith(_fn_starts)
            or (cur["x0"] - body_x0) < 1.25 * body_pt_est
        ):
            i += 1
            continue
        j = i
        while j + 1 < len(parsed_lines):
            nxt = parsed_lines[j + 1]
            if (
                not nxt["is_margin"]
                and not nxt["is_formula"]
                and _line_lay_roles[j + 1] not in _non_quote_lay
                and not nxt["txt"].startswith(_fn_starts)
                and (nxt["x0"] - body_x0) >= 1.25 * body_pt_est
                and 0.0 < (nxt["y0"] - parsed_lines[j]["y0"]) <= 2.0 * pitch_est
            ):
                j += 1
            else:
                break
        # If the final line `j` reaches the right edge and the VERY NEXT line `j+1` wraps back to `body_x0`,
        # then line `j` is actually the 2em-indented first line of the NEXT normal paragraph — trim it off!
        if (
            j >= i
            and j + 1 < len(parsed_lines)
            and not parsed_lines[j + 1]["is_margin"]
            and not parsed_lines[j + 1]["is_formula"]
            and abs(parsed_lines[j + 1]["x0"] - body_x0) <= 1.05 * body_pt_est
            and parsed_lines[j]["x1"] >= (body_x1 - 3.2 * body_pt_est)
            and 0.0 < (parsed_lines[j + 1]["y0"] - parsed_lines[j]["y0"]) <= 1.75 * pitch_est
        ):
            j -= 1
        # Check if any line k in [i..j-1] wrapped MID-SENTENCE from right edge into line k+1 STILL at >=1.25em
        has_shifted_wrap = any(
            parsed_lines[k]["x1"] >= (body_x1 - 3.2 * body_pt_est)
            and not parsed_lines[k]["txt"].rstrip().endswith(_sent_end)
            and not _re_leadin.match(parsed_lines[k + 1]["txt"])
            and 0.0 < (parsed_lines[k + 1]["y0"] - parsed_lines[k]["y0"]) <= 1.75 * pitch_est
            for k in range(i, j)
        )
        if has_shifted_wrap:
            # Cross-check against ONNX script when available: if >=60% of lines in the run are high-confidence
            # body script (e.g. Songti), do NOT misclassify normal Songti text as a secondary-font blockquote!
            run_onnx = [
                parsed_lines[k]
                for k in range(i, j + 1)
                if parsed_lines[k]["onnx_script"] is not None and parsed_lines[k]["onnx_conf"] >= 0.72
            ]
            mostly_body_script = (
                len(run_onnx) >= 2
                and sum(1 for r in run_onnx if r["onnx_script"] == body_script) / len(run_onnx) >= 0.65
            )
            if not mostly_body_script:
                for k in range(i, j + 1):
                    is_quote_line[k] = True
        i = max(i + 1, j + 1)

    # Also detect unindented multi-line secondary-font (distinct from body_script) blockquotes via ONNX pixels!
    _re_source_cap = re.compile(
        r"^(?:资料来源|数据来源|来源|出处|摘自|注\s*[:：]|图\s*\d|表\s*\d|Source\s*:|Note\s*:|Fig\.?\s*\d|Figure\s*\d|Table\s*\d)",
        re.IGNORECASE,
    )
    if line_fonts:
        k_run = 0
        while k_run < len(parsed_lines):
            pl_k = parsed_lines[k_run]
            if (
                not is_quote_line[k_run]
                and not pl_k["is_margin"]
                and not pl_k["is_formula"]
                and _line_lay_roles[k_run] not in _non_quote_lay
                and not pl_k["txt"].startswith(_fn_starts)
                and not _re_source_cap.match(pl_k["txt"])
                and pl_k["onnx_script"] in ("kaiti", "fangsong")
                and pl_k["onnx_script"] != body_script
                and pl_k["onnx_conf"] >= 0.78
            ):
                k_end = k_run
                while k_end + 1 < len(parsed_lines):
                    nxt_k = parsed_lines[k_end + 1]
                    if (
                        not nxt_k["is_margin"]
                        and not nxt_k["is_formula"]
                        and _line_lay_roles[k_end + 1] not in _non_quote_lay
                        and not nxt_k["txt"].startswith(_fn_starts)
                        and not _re_source_cap.match(nxt_k["txt"])
                        and nxt_k["onnx_script"] in ("kaiti", "fangsong")
                        and nxt_k["onnx_script"] != body_script
                        and nxt_k["onnx_conf"] >= 0.72
                        and 0.0 < (nxt_k["y0"] - parsed_lines[k_end]["y0"]) <= 2.0 * pitch_est
                    ):
                        k_end += 1
                    else:
                        break
                if (k_end - k_run + 1) >= 2:
                    for m_k in range(k_run, k_end + 1):
                        is_quote_line[m_k] = True
                k_run = k_end + 1
            else:
                k_run += 1

    def _is_quote_2em(idx: int) -> bool:
        return is_quote_line[idx]

    parts.append(
        "\n=== HIGH-RECALL OCR / PADDLE-VL REFERENCE TRANSCRIPT "
        "(PARAGRAPH-START tags: `[PAR-INDENT-2em]`=2em-indented new paragraph/heading, "
        "`[PAR-FLUSH-0em]`=flush-left 0em paragraph/continuation start -> ONLY these get `#noindent[...]`, "
        "`[QUOTE-CONT]`/`[QUOTE-NEW-PAR]`=indented blockquote lines, `[CENTER]`/`[RIGHT]`=aligned lines; "
        "untagged lines are WRAPPED CONTINUATIONS of the line above — merge them seamlessly!) ==="
    )
    prev_body: dict[str, Any] | None = None
    in_quote_block = False
    for idx, pl in enumerate(parsed_lines):
        txt = pl["txt"]
        ref_texts.append(txt)
        ref_lines.append(txt)
        x0, y0, x1, lw = pl["x0"], pl["y0"], pl["x1"], pl["lw"]
        l_gap = x0 - body_x0
        r_gap = body_x1 - x1
        l_mid = 0.5 * (x0 + x1)
        role = pl["role"]
        tag = "[FORMULA]" if pl["is_formula"] else f"[{role}]"

        if pl["is_margin"]:
            if lw < 0.60 * body_w_est and l_gap >= 0.28 * body_w_est and r_gap <= 0.10 * body_w_est:
                al_tag = "[RIGHT]"
            elif lw < 0.72 * body_w_est and l_gap >= 1.6 * body_pt_est and r_gap >= 1.6 * body_pt_est and abs(l_mid - body_mid) <= 0.10 * body_w_est:
                al_tag = "[CENTER]"
            else:
                al_tag = "[LEFT]"
            parts.append(f"  (x={x0:.0f}..{x1:.0f}, y={y0:.0f}) {tag} {al_tag} {txt}")
            continue

        if pl["is_formula"]:
            in_quote_block = False
            parts.append(f"  (x={x0:.0f}..{x1:.0f}, y={y0:.0f}) {tag} {txt}")
            prev_body = pl
            continue

        # Check centered / right-aligned standalone lines first
        if (
            lw < 0.72 * body_w_est
            and l_gap >= 1.6 * body_pt_est
            and r_gap >= 1.6 * body_pt_est
            and abs(l_mid - body_mid) <= 0.09 * body_w_est
            and not _is_quote_2em(idx)
        ):
            al_tag = "[CENTER]"
            in_quote_block = False
        elif lw < 0.60 * body_w_est and l_gap >= 0.28 * body_w_est and r_gap <= 0.08 * body_w_est:
            al_tag = "[RIGHT]"
            in_quote_block = False
        elif _is_quote_2em(idx):
            # Inside a sustained 2em-left-shifted blockquote (e.g. Kaiti archival quote!)
            if l_gap >= 3.1 * body_pt_est:
                al_tag = "[QUOTE-NEW-PAR]"
            elif not in_quote_block:
                al_tag = "[QUOTE-CONT]"
            else:
                al_tag = ""  # Wrapped continuation inside quote block — silent!
            in_quote_block = True
        elif 1.1 * body_pt_est <= l_gap <= 3.6 * body_pt_est:
            al_tag = "[PAR-INDENT-2em]"
            in_quote_block = False
        elif abs(l_gap) <= 1.05 * body_pt_est:
            in_quote_block = False
            # Distinguish wrapped continuation line (2..N) from a TRUE flush-left paragraph start!
            is_wrapped = False
            if prev_body is not None and not prev_body["is_formula"]:
                dy = y0 - prev_body["y0"]
                if 0.0 < dy <= 1.70 * pitch_est:
                    # Did previous line reach near the right margin OR wrap beside a right-side figure/table?
                    reached_right = prev_body["x1"] >= (body_x1 - 3.2 * body_pt_est)
                    wrapped_by_fig = any(
                        (fy0 - 1.5 * body_pt_est) <= prev_body["y0"] <= (fy1 + 1.5 * body_pt_est)
                        and prev_body["x1"] >= (fx0 - 3.2 * body_pt_est)
                        and fx0 > body_x0 + 0.35 * body_w_est
                        for fx0, fy0, fx1, fy1 in nt_boxes
                    )
                    # Check there isn't a full-width table/figure sitting vertically BETWEEN prev_body and current line
                    blocked_between = any(
                        prev_body["y1"] - 2.0 <= fy0 and fy1 <= y0 + 2.0 and (fx1 - fx0) >= 0.45 * body_w_est
                        for fx0, fy0, fx1, fy1 in nt_boxes
                    )
                    starts_new_item = bool(re.match(r"^(?:\d{1,2}\.\s|例\s*\d+|解\b|证明\b|定理\b|（[一二三四五六七八九十]）|[一二三四五六七八九十]+、)", txt))
                    if (reached_right or wrapped_by_fig) and not blocked_between and not starts_new_item:
                        is_wrapped = True
            al_tag = "" if is_wrapped else "[PAR-FLUSH-0em]"
        else:
            in_quote_block = False
            al_tag = ""

        al_s = f" {al_tag}" if al_tag else ""
        lay_role = _layout_role_for_box(x0, y0, x1, pl["y1"])
        _lay_tag_map = {
            "title": "[LAYOUT:Title]",
            "footnote": "[LAYOUT:Footnote]",
            "source_note": "[LAYOUT:SourceNote]",
            "caption": "[LAYOUT:Caption]",
            "aside": "[LAYOUT:Aside]",
            "display_formula": "[LAYOUT:Formula]",
            "formula_number": "[LAYOUT:FormulaNumber]",
            "toc": "[LAYOUT:TOC]",
            "reference": "[LAYOUT:Reference]",
            "table": "[LAYOUT:Table]",
        }
        lay_tag = f" {_lay_tag_map[lay_role]}" if lay_role in _lay_tag_map else ""
        sc_tag = ""
        if (
            pl["onnx_script"] is not None
            and pl["onnx_conf"] >= 0.80
            and pl["onnx_script"] != body_script
            and not is_quote_line[idx]
        ):
            wt_suffix = f"/{pl['onnx_weight'].title()}" if pl["onnx_weight"] in ("bold", "light") else ""
            sc_tag = f" [SCRIPT:{pl['onnx_script'].title()}{wt_suffix}]"
        parts.append(f"  (x={x0:.0f}..{x1:.0f}, y={y0:.0f}) {tag}{al_s}{lay_tag}{sc_tag} {txt}")
        prev_body = pl

    ref_cjk = "".join(_RE_CJK.findall("".join(ref_texts)))
    return "\n".join(parts), ref_cjk, ref_lines


def parse_manifest_paragraph_truth(manifest_txt: str) -> tuple[list[tuple[str, str]], bool]:
    """Extract deterministic paragraph indentation truth `(cjk_prefix, 'indent_2em'|'flush_0em')` and `has_quote_blocks`.

    Strictly inspects positioned transcript entries (`(x=..., y=...)`) so legend/banner text can never
    trigger false positives, and exempts non-body functional regions (TOC, Reference, Table, Title,
    Caption, Footnote, SourceNote, Aside, Formula, FormulaNumber) from body-prose indent enforcement.
    """
    par_truth: list[tuple[str, str]] = []
    has_quote_blocks = False
    _non_body_tags = (
        "[LAYOUT:Footnote]",
        "[LAYOUT:SourceNote]",
        "[LAYOUT:Title]",
        "[LAYOUT:Caption]",
        "[LAYOUT:Formula]",
        "[LAYOUT:FormulaNumber]",
        "[LAYOUT:TOC]",
        "[LAYOUT:Reference]",
        "[LAYOUT:Table]",
        "[LAYOUT:Aside]",
    )
    for ln in manifest_txt.splitlines():
        if not ln.lstrip().startswith("(x="):
            continue
        if any(skip_t in ln for skip_t in _non_body_tags):
            continue
        if "[QUOTE-CONT]" in ln or "[QUOTE-NEW-PAR]" in ln:
            has_quote_blocks = True
            continue
        m = re.search(r"\[(PAR-INDENT-2em|PAR-FLUSH-0em)\]\s+(.+)$", ln)
        if not m:
            continue
        kind = "indent_2em" if m.group(1) == "PAR-INDENT-2em" else "flush_0em"
        txt = re.sub(r"^(?:\[(?:LAYOUT|SCRIPT):[^\]]+\]\s*)+", "", m.group(2).strip()).strip()
        # Exclude footnote lines (`①...`) so footnote text never collides with body prose matching
        if txt.startswith(("①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩")):
            continue
        cjk = "".join(_RE_CJK.findall(txt))
        if len(cjk) >= 3:
            par_truth.append((cjk[:12], kind))
    return par_truth, has_quote_blocks


def cluster_book_heading_tiers(
    layout_boxes_by_page: dict[int, list[dict[str, Any]]],
    scan_grays: dict[int, np.ndarray],
    *,
    default_pw_bp: float = 420.0,
    default_ph_bp: float = 595.0,
    body_size_pt: float = 10.0,
) -> list[dict[str, Any]]:
    """Unsupervised cross-page visual heading hierarchy clustering (relevel_titles-inspired).

    Collects `doc_title` and `paragraph_title` boxes across all available whole-book exemplars & target
    pages, measures ink-band line height (pt), horizontal alignment (`center` vs `left` vs `indent`),
    and optional ONNX CJK font script/weight, then clusters into descending visual heading tiers.
    """
    from ..glyphs.font_detector_onnx import get_onnx_font_detector

    samples: list[dict[str, Any]] = []
    for pnum, boxes in sorted(layout_boxes_by_page.items()):
        sg = scan_grays.get(pnum)
        if sg is None or sg.size == 0:
            continue
        sh, sw = sg.shape[:2]
        sx, sy = sw / max(default_pw_bp, 1.0), sh / max(default_ph_bp, 1.0)
        for b in boxes:
            lbl = str(b.get("label") or "")
            if lbl not in ("doc_title", "paragraph_title"):
                continue
            bb = b.get("bbox_bp")
            if not bb or len(bb) != 4:
                continue
            bx0, by0, bx1, by1 = (float(v) for v in bb)
            bw, bh = bx1 - bx0, by1 - by0
            if bw < 10.0 or bh < 6.0 or bh > 52.0:
                continue
            px0, py0 = max(0, int(bx0 * sx)), max(0, int(by0 * sy))
            px1, py1 = min(sw, int(bx1 * sx)), min(sh, int(by1 * sy))
            crop = sg[py0:py1, px0:px1]
            if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 12:
                continue
            # Estimate single-line ink height in pt (handles occasional 2-line wrapped titles)
            paper = float(np.percentile(crop, 92))
            ink_rows = (crop.astype(np.float32) < max(50.0, paper - 25.0)).sum(axis=1) >= 2
            ys = np.where(ink_rows)[0]
            if len(ys) < 4:
                continue
            # Split ink rows into contiguous horizontal bands to avoid summing multi-line title boxes
            bands: list[int] = []
            run_s = int(ys[0])
            prev_y = int(ys[0])
            for y in ys[1:]:
                yi = int(y)
                if yi - prev_y > max(3, int(0.18 * sy * body_size_pt)):
                    bands.append(prev_y - run_s + 1)
                    run_s = yi
                prev_y = yi
            bands.append(prev_y - run_s + 1)
            line_h_pt = float(np.median(bands)) / max(sy, 0.5)
            # CJK em-box is ~1.08x ink cap height
            est_pt = round(max(7.5, min(32.0, line_h_pt * 1.08)), 1)
            mid_x = 0.5 * (bx0 + bx1)
            if abs(mid_x - 0.5 * default_pw_bp) <= 0.08 * default_pw_bp and bw < 0.72 * default_pw_bp:
                align = "center"
            elif bx0 >= 0.14 * default_pw_bp:
                align = "indent"
            else:
                align = "left"
            samples.append(
                {
                    "page": pnum,
                    "label": lbl,
                    "est_pt": est_pt,
                    "align": align,
                    "script": None,
                    "weight": None,
                    "crop": crop,
                }
            )

    if not samples:
        return []

    det = get_onnx_font_detector()
    if det is not None:
        preds = det.predict_batch([s["crop"] for s in samples])
        for s, pred in zip(samples, preds, strict=False):
            if pred is not None and pred.confidence >= 0.65:
                s["script"] = pred.script_class
                s["weight"] = pred.weight_class

    # Descending greedy clustering by visual font size (within +/-13% or 1.4pt)
    samples.sort(key=lambda s: -s["est_pt"])
    clusters: list[list[dict[str, Any]]] = []
    for s in samples:
        placed = False
        for cl in clusters:
            ref_pt = float(np.median([x["est_pt"] for x in cl]))
            if abs(s["est_pt"] - ref_pt) <= max(1.4, 0.13 * ref_pt):
                cl.append(s)
                placed = True
                break
        if not placed:
            clusters.append([s])

    clusters.sort(key=lambda cl: -float(np.median([x["est_pt"] for x in cl])))
    tiers: list[dict[str, Any]] = []
    for idx, cl in enumerate(clusters[:5], 1):
        med_pt = round(float(np.median([x["est_pt"] for x in cl])), 1)
        al_votes = Counter(x["align"] for x in cl)
        sc_votes = Counter(x["script"] for x in cl if x["script"])
        wt_votes = Counter(x["weight"] for x in cl if x["weight"])
        tiers.append(
            {
                "tier": idx,
                "count": len(cl),
                "median_size_pt": med_pt,
                "align": al_votes.most_common(1)[0][0],
                "script": sc_votes.most_common(1)[0][0] if sc_votes else None,
                "weight": wt_votes.most_common(1)[0][0] if wt_votes else None,
                "has_doc_title": any(x["label"] == "doc_title" for x in cl),
            }
        )
    return tiers


def _cjk_bigrams(s: str) -> Counter[str]:
    chars = _RE_CJK.findall(s)
    if len(chars) < 2:
        return Counter(chars)
    return Counter(chars[i] + chars[i + 1] for i in range(len(chars) - 1))


def _merge_inferred_fonts_into_palette(
    base_palette: BookTypstPalette,
    inferred: InferredFontPalette,
    catalog: MultiScriptFontCatalog,
) -> BookTypstPalette:
    """Update BookTypstPalette with MLLM-arbitrated multi-script fonts and all required font directories."""
    used_fams = [
        inferred.body_cjk_family,
        inferred.heading_cjk_family,
        inferred.secondary_cjk_family,
        inferred.fangsong_family,
        inferred.latin_serif_family,
        inferred.latin_sans_family,
        inferred.latin_mono_family,
        inferred.math_family,
        base_palette.songti_family,
        base_palette.heiti_family,
        base_palette.kaiti_family,
        base_palette.fangsong_family,
    ]
    dirs = list(base_palette.font_dirs)
    seen = set(dirs)
    for d in catalog.dirs_for_families(used_fams) + catalog.font_dirs:
        if d not in seen:
            seen.add(d)
            dirs.append(d)

    songti = catalog.typst_name(
        inferred.body_cjk_family
        if catalog.has_family(inferred.body_cjk_family)
        else base_palette.songti_family
    )
    heiti = catalog.typst_name(
        inferred.heading_cjk_family
        if catalog.has_family(inferred.heading_cjk_family)
        else base_palette.heiti_family
    )
    kaiti = catalog.typst_name(
        inferred.secondary_cjk_family
        if catalog.has_family(inferred.secondary_cjk_family)
        else base_palette.kaiti_family
    )
    fangsong = catalog.typst_name(
        inferred.fangsong_family
        if catalog.has_family(inferred.fangsong_family)
        else base_palette.fangsong_family
    )

    return base_palette.model_copy(
        update={
            "songti_family": songti,
            "heiti_family": heiti,
            "kaiti_family": kaiti,
            "fangsong_family": fangsong,
            "latin_family": inferred.latin_serif_family,
            "latin_sans_family": inferred.latin_sans_family,
            "latin_mono_family": inferred.latin_mono_family,
            "math_family": inferred.math_family,
            "header_family": songti,
            "footnote_family": songti,
            "body_weight": inferred.body_cjk_weight,
            "heading_weight": inferred.heading_cjk_weight,
            "math_bold_vector_style": inferred.math_bold_vector_style,
            "font_dirs": dirs,
        }
    )
