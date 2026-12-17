"""Domain-agnostic physical watermark / stamp artifact detection for Stage 0 evidence."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np

_RE_NORM = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")


def _norm_text(text: str) -> str:
    return "".join(_RE_NORM.findall(text or "")).lower()


def _line_p10_gray(
    scan_gray: np.ndarray | None,
    bbox_bp: list[float] | tuple[float, ...],
    pw_bp: float,
    ph_bp: float,
) -> float | None:
    """Measure the 10th-percentile grayscale intensity inside a line box (dark print < 95, light watermark > 135)."""
    if scan_gray is None or scan_gray.size == 0 or len(bbox_bp) != 4:
        return None
    h, w = scan_gray.shape[:2]
    sx = w / max(pw_bp, 1.0)
    sy = h / max(ph_bp, 1.0)
    x0 = max(0, min(w - 1, int(float(bbox_bp[0]) * sx)))
    y0 = max(0, min(h - 1, int(float(bbox_bp[1]) * sy)))
    x1 = max(x0 + 1, min(w, int(float(bbox_bp[2]) * sx)))
    y1 = max(y0 + 1, min(h, int(float(bbox_bp[3]) * sy)))
    crop = scan_gray[y0:y1, x0:x1]
    if crop.size < 16:
        return None
    return float(np.percentile(crop, 10))


def mark_watermark_artifact_lines(
    pages: list[dict[str, Any]],
    scan_grays: dict[int, np.ndarray] | None = None,
) -> dict[int, int]:
    """Tag repeated low-contrast interior watermark OCR lines with `is_watermark_artifact = True`.

    Purely physical & statistical (zero publisher/book-name hardcoding):
      - Measures 10th-percentile ink darkness (`p10_gray`) in each interior line crop.
      - Identifies strings that repeat >= 2 times on a single page (outside header/footer bands)
        with light/gray ink (`p10_gray >= 125`) OR repeat identically across >= 2 pages with light ink.
      - Never marks dark body print (`p10_gray < 115`) as a watermark.

    Returns `{page_number: count_marked}`.
    """
    scans = scan_grays or {}
    # Collect interior normalized strings across pages to detect multi-page repeated watermarks
    page_occurrence: Counter[str] = Counter()
    line_records: list[tuple[dict[str, Any], dict[str, Any], str, float | None, bool]] = []

    for pg in pages:
        pnum = int(pg.get("page_number", 0))
        pw = float(pg.get("width_bp") or 500.0)
        ph = float(pg.get("height_bp") or 700.0)
        sg = scans.get(pnum)
        seen_on_page: set[str] = set()
        for ln in pg.get("lines") or []:
            box = ln.get("source_bbox_bp")
            norm = _norm_text(str(ln.get("text") or ""))
            in_interior = True
            if box and len(box) == 4 and ph > 0:
                yc_frac = 0.5 * (float(box[1]) + float(box[3])) / ph
                in_interior = 0.11 <= yc_frac <= 0.89
            p10 = _line_p10_gray(sg, box, pw, ph) if (sg is not None and box) else None
            line_records.append((pg, ln, norm, p10, in_interior))
            if in_interior and 3 <= len(norm) <= 28:
                seen_on_page.add(norm)
        for s in seen_on_page:
            page_occurrence[s] += 1

    # Estimate typical dark body print intensity across the book as a reference anchor
    dark_samples = [
        p10 for _, _, norm, p10, in_int in line_records
        if in_int and p10 is not None and len(norm) >= 8 and p10 < 120.0
    ]
    book_dark_p25 = float(np.percentile(dark_samples, 25)) if len(dark_samples) >= 5 else 65.0
    light_thresh = max(122.0, book_dark_p25 + 55.0)

    marked_counts: dict[int, int] = {}
    for pg in pages:
        pnum = int(pg.get("page_number", 0))
        pw = float(pg.get("width_bp") or 500.0)
        ph = float(pg.get("height_bp") or 700.0)
        sg = scans.get(pnum)
        lines = pg.get("lines") or []
        if not lines:
            continue

        # Count interior repetitions on THIS page
        in_page_counts: Counter[str] = Counter()
        for ln in lines:
            box = ln.get("source_bbox_bp")
            norm = _norm_text(str(ln.get("text") or ""))
            if box and len(box) == 4 and ph > 0:
                yc_frac = 0.5 * (float(box[1]) + float(box[3])) / ph
                if 0.11 <= yc_frac <= 0.89 and 3 <= len(norm) <= 28:
                    in_page_counts[norm] += 1

        n_marked = 0
        for ln in lines:
            box = ln.get("source_bbox_bp")
            norm = _norm_text(str(ln.get("text") or ""))
            if not (3 <= len(norm) <= 28) or not box or len(box) != 4:
                continue
            yc_frac = 0.5 * (float(box[1]) + float(box[3])) / max(ph, 1.0)
            if not (0.11 <= yc_frac <= 0.89):
                continue
            p10 = _line_p10_gray(sg, box, pw, ph)
            bx0, by0, bx1, by1 = (float(v) for v in box)
            bw_ln = max(1.0, bx1 - bx0)
            bh_ln = max(1.0, by1 - by0)
            is_light = (p10 is not None and p10 >= light_thresh)
            is_dark_print = (p10 is not None and p10 < min(115.0, light_thresh - 10.0))
            is_slanted_box = (len(norm) >= 4 and bh_ln > 36.0 and (bh_ln / bw_ln) > 0.36)
            repeated_here = in_page_counts[norm] >= 2
            repeated_across = page_occurrence[norm] >= 2

            # Never delete verified dark print (e.g., repeated exercise headings or legitimate short lines!)
            if is_dark_print:
                continue

            reasons: list[str] = []
            conf = 0.0
            if is_light:
                reasons.append(f"low_contrast_p10={p10:.1f}>={light_thresh:.1f}")
                conf += 0.45
            if repeated_here:
                reasons.append(f"repeated_in_page={in_page_counts[norm]}")
                conf += 0.30
            if repeated_across:
                reasons.append(f"repeated_across_pages={page_occurrence[norm]}")
                conf += 0.20
            if is_slanted_box:
                reasons.append("slanted_overlay_aspect")
                conf += 0.25

            # Sparse page consisting exclusively of identical repeated interior strings without dark-print proof
            all_same_sparse = (
                len(lines) <= 6
                and repeated_here
                and len(in_page_counts) == 1
                and (p10 is None or p10 >= 115.0)
            )
            if all_same_sparse and not is_light:
                reasons.append("sparse_repeated_uncorroborated_ink")
                conf = max(conf, 0.72)

            if conf >= 0.70 and ((is_light and (repeated_here or repeated_across or is_slanted_box)) or all_same_sparse):
                ln["is_watermark_artifact"] = True
                ln["watermark_confidence"] = round(min(0.99, conf), 3)
                ln["watermark_reasons"] = reasons
                n_marked += 1
        if n_marked > 0:
            marked_counts[pnum] = n_marked
    return marked_counts
