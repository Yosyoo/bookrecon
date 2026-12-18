"""Shared scanned punctuation measurements and CJK period normalization."""

from __future__ import annotations

import re
from typing import Literal

import cv2
import numpy as np

from .program import BookProgram

PeriodStyle = Literal["hollow_circle", "fullwidth_dot", "halfwidth_dot"]

_RE_CJK_BEFORE_PERIOD = re.compile(r"([\u4e00-\u9fff）)】」』》”’])([。．.])(?![0-9A-Za-z.])")
_RE_MATH_SPAN = re.compile(r"\$[^$]+\$")


def _component_has_interior_hole(bin_patch: np.ndarray) -> bool:
    """Return True iff the largest foreground ink component has an enclosed white hole (donut `。` vs solid dot `．`)."""
    if bin_patch.size == 0 or int(bin_patch.sum()) < 6:
        return False
    # Pad by 2px of background (0) so border flood-fill reaches all exterior white pixels
    padded = cv2.copyMakeBorder((bin_patch > 0).astype(np.uint8), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    h, w = padded.shape
    # Keep ONLY the largest connected component (the period glyph itself)
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(padded, connectivity=8)
    if n_cc <= 1:
        return False
    best_c = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    fg = (lbl == best_c).astype(np.uint8)
    bx, by, bw, bh, fg_area = (int(st[best_c, k]) for k in range(5))
    if bw < 3 or bh < 3 or fg_area < 6:
        return False

    # Flood-fill background (fg == 0) starting from (0, 0)
    bg = (1 - fg).astype(np.uint8)
    ff = bg.copy()
    mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 2)
    # Any pixel still equal to 1 in `ff` is an ENCLOSED WHITE HOLE inside the period!
    hole_area = int(np.sum(ff == 1))
    # Also check dark-center ratio for tiny low-DPI scans where a hollow circle's 1px hole may partially close:
    # a hollow circle has lower fill density inside its bounding box (~0.38..0.64) vs a solid dot (~0.68..0.90)
    if hole_area >= 1:
        return True
    bbox_fill = fg_area / max(float(bw * bh), 1.0)
    # Check center 3x3 luminance trough (for slightly blurry scans of `。`)
    cy, cx = by + bh // 2, bx + bw // 2
    return bool(bw >= 7 and bh >= 7 and bbox_fill < 0.60 and fg[cy, cx] == 0)


def infer_book_period_style(
    program: BookProgram,
    scan_grays: dict[int, np.ndarray],
) -> tuple[PeriodStyle, str, dict[str, int]]:
    """Infer whether this book uses hollow-circle `。` or solid fullwidth dot `．` from pure 2D period topology."""
    body_pt = (
        float(program.spec.styles["body"].size.size_pt)
        if "body" in program.spec.styles
        else 10.5
    )
    n_hollow = 0
    n_solid = 0

    for pg in program.content.get("pages", []):
        pnum = int(pg["page_number"])
        scan_g = scan_grays.get(pnum)
        if scan_g is None:
            continue
        sh, sw = scan_g.shape[:2]
        pw = float(pg.get("width_bp", 420.0))
        ph = float(pg.get("height_bp", 595.0))
        sx, sy = sw / max(pw, 1.0), sh / max(ph, 1.0)
        paper_l = float(np.percentile(scan_g, 92))
        thr = max(110.0, paper_l - 42.0)

        for ln in pg.get("lines", []):
            txt = str(ln.get("text", "") or "").strip()
            bb = ln.get("source_bbox_bp")
            if not txt or not bb or len(bb) != 4:
                continue
            # Inspect ONLY clean sentence-ending periods right at the END of CJK lines (exact x position known!)
            if len(txt) < 6 or txt[-1] not in ("。", "．", "."):
                continue
            if not re.search(r"[\u4e00-\u9fff）)】」』》”’]$", txt[:-1]):
                continue
            x0, y0, x1, y1 = (float(v) for v in bb)
            if y0 < 0.09 * ph or y1 > 0.90 * ph or (x1 - x0) < 40.0:
                continue
            # Crop the rightmost ~0.9*body_pt of the line (lower half holds the sentence-ending period!)
            px0 = max(0, round((x1 - 0.85 * body_pt) * sx))
            px1 = min(sw, round((x1 + 1.5) * sx))
            py0 = max(0, round((y0 + 0.30 * (y1 - y0)) * sy))
            py1 = min(sh, round((y1 + 1.5) * sy))
            if px1 - px0 < 5 or py1 - py0 < 5:
                continue
            roi = scan_g[py0:py1, px0:px1]
            ink = (roi < thr).astype(np.uint8)
            # Find rightmost small isolated ink component (size <= 0.55 * body_pt) -> the period!
            n_cc, _lbl, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
            best_comp = None
            best_rx = -1
            max_p = max(6.0, 0.52 * body_pt * max(sx, sy))
            min_p = max(2.0, 0.10 * body_pt * min(sx, sy))
            for cid in range(1, n_cc):
                cx, cy, cw, ch, area = (int(st[cid, k]) for k in range(5))
                if (
                    min_p <= cw <= max_p
                    and min_p <= ch <= max_p
                    and 0.45 <= (cw / max(ch, 1)) <= 1.85
                    and area >= 6
                    and cx + cw > best_rx
                ):
                    best_rx = cx + cw
                    best_comp = (cx, cy, cw, ch)
            if best_comp is None:
                continue
            cx, cy, cw, ch = best_comp
            sub = ink[cy : cy + ch, cx : cx + cw]
            if _component_has_interior_hole(sub):
                n_hollow += 1
            else:
                n_solid += 1

    votes = {"hollow_circle": n_hollow, "solid_dot": n_solid}
    if n_solid + n_hollow >= 3 and n_solid >= 1.35 * max(n_hollow, 1):
        return "fullwidth_dot", "．", votes
    return "hollow_circle", "。", votes


def normalize_text_period_style(markup: str, period_char: str) -> str:
    """Enforce the book's locked period glyph (`．` vs `。`) and pull trailing CJK punctuation out of `$...$` math."""
    if not markup or period_char not in ("。", "．", "."):
        return markup
    out: list[str] = []
    pos = 0
    for m in _RE_MATH_SPAN.finditer(markup):
        if m.start() > pos:
            out.append(_RE_CJK_BEFORE_PERIOD.sub(rf"\1{period_char}", markup[pos : m.start()]))
        span = m.group(0)
        # Pull trailing CJK punctuation (`。`, `．`, `，`, `；`, `：`) out of inline `$...$` so it renders in body CJK font!
        m_trail = re.match(r"^(\$)(.+?)([。．,，；：])\s*(\$)$", span, flags=re.DOTALL)
        if m_trail and not span.startswith("$ "):
            p_out = period_char if m_trail.group(3) in ("。", "．") else m_trail.group(3)
            out.append(f"${m_trail.group(2).rstrip()}${p_out}")
        else:
            # Also normalize stray `。` inside math when book uses solid dot `．`
            out.append(span.replace("。", period_char) if period_char == "．" else span)
        pos = m.end()
    if pos < len(markup):
        tail = markup[pos:]
        # If tail starts immediately with `。` right after a `$...$` math span, normalize it too!
        if pos > 0 and tail.startswith("。") and period_char == "．":
            tail = period_char + tail[1:]
        out.append(_RE_CJK_BEFORE_PERIOD.sub(rf"\1{period_char}", tail))
    return "".join(out)
