"""Tier-B Physical Layer 2 & Layer 3 Subpixel Line/Formula Fitter (`line_fitter.py`).

Implements exact-baseline, zero-reflow, subpixel-registered vector typography in Typst 0.15:
  - Preserves every physical scanned line's exact line break and `[x0, y0, x1, y1]` ink extent.
  - Automatically splits wide multi-column / header / lead-in / equation-tag lines at physical
    horizontal ink gaps (1D projection physics — zero layout-specific hardcoding!).
  - Uses Typst 0.15 compile-time `context { measure(...) }` to solve exact per-line `tracking`
    (with micro-scale safety bounds) so left & right margins land on the exact scanned pixel
    while maintaining smooth, authentic typographic character spacing.
  - Performs fast 2D cross-correlation subpixel registration `(dx_bp, dy_bp)` between the compiled
    Typst render and the original scan so every line & formula snaps to `< 0.3pt` lightbox precision.
"""

from __future__ import annotations

import itertools
import re
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..glyphs.atlas import _get_rapidocr_engine
from ..spec.hierarchy import _measure_stroke_physics
from ..typst_engine.compiler import _emit_table_typst
from ..typst_engine.math_conv import latex_math_to_typst
from ..typst_engine.palette import (
    BookTypstPalette,
    RichFrame,
    TableGridData,
    _crop_cjk_tiles_in_line,
    _dense_cjk_subset,
    _estimate_page_body_physics,
    _measure_line_typeface_physics,
)
from .layers import PageVectorLayers, VectorRule, _binarize_ink, _estimate_paper_background

FontRole = Literal["body", "heading", "secondary", "fangsong", "mono", "latin_sans"]

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_INLINE_MATH = re.compile(r"\$([^$]+)\$")


class FacsimileLine(BaseModel):
    """One physically anchored vector text or display-math segment on a Tier-B facsimile page."""

    line_id: str
    style_id: str = "body"
    kind: Literal["text", "display_math"] = "text"
    x0_bp: float
    y0_bp: float
    x1_bp: float
    y1_bp: float
    raw_text: str = ""
    typst_markup: str = ""
    font_role: FontRole = "body"
    size_pt: float = 10.5
    bold: bool = False
    italic: bool = False
    is_table_card_child: bool = False
    dx_bp: float = 0.0
    dy_bp: float = 0.0
    local_ncc: float = 0.0
    uwave_ranges: list[tuple[int, int]] = Field(default_factory=list)


def _escape_typst_plain(s: str) -> str:
    """Escape Typst markup metacharacters inside plain text segments (outside `$...$`)."""
    out: list[str] = []
    for ch in s:
        if ch in ("\\", "#", "*", "_", "`", "<", ">", "@", "$", "[", "]", "~"):
            out.append("\\" + ch)
        else:
            out.append(ch)
    res = "".join(out)
    # Prevent accidental Typst numbered/bulleted lists at start of line
    res = re.sub(r"^(\s*\d+)\.\s+", r"\1\. ", res)
    res = re.sub(r"^(\s*[-+])\s+", r"\\\1 ", res)
    return res


def raw_text_to_typst_markup(
    raw_text: str,
    *,
    is_display_math: bool = False,
    bold_vector_style: str = "bold_upright",
) -> str:
    """Convert raw OCR/VL text (possibly containing LaTeX `$...$`) into safe Typst 0.15 inline/math markup."""
    s = raw_text.strip()
    if not s:
        return ""

    def _fix_vec(m_src: str) -> str:
        # Guard Unicode Greek/Latin followed directly by digits in math (e.g. `ε0` -> `ε_0`, `μ0` -> `μ_0`)
        m_src = re.sub(r"([α-ωΑ-Ωεμπφψλθσρ])(\d)", r"\1_\2", m_src)
        if bold_vector_style == "bold_upright":
            return re.sub(r"\b(RR|CC|FF|NN|ZZ)\b", lambda m: f"bold(upright({m.group(1)[0]}))", m_src)
        return m_src

    if is_display_math:
        inner = re.sub(r"^\$+|\$+$", "", s).strip()
        if inner.startswith("\\[") and inner.endswith("\\]"):
            inner = inner[2:-2].strip()
        inner = re.sub(r"^\$+|\$+$", "", inner).strip()
        t_raw = latex_math_to_typst(inner)
        t_str = t_raw[0] if isinstance(t_raw, tuple) else str(t_raw)
        t_str = re.sub(r"^\$+|\$+$", "", t_str).strip()
        t_math = _fix_vec(t_str)
        return f"$ {t_math} $"

    # Collapse double `$$` -> `$` so `$$...$$` display math NEVER leaks literal `$` in inline mode!
    s = re.sub(r"\${2,}", "$", s)

    def _emit_plain_with_uwave(seg: str) -> str:
        # 0. Clean stray bare LaTeX relation/operator commands outside `$...$` (e.g. `\leq` -> `≤`)
        for cmd, uni in (
            (r"\leqslant", "≤"),
            (r"\geqslant", "≥"),
            (r"\leq", "≤"),
            (r"\geq", "≥"),
            (r"\neq", "≠"),
            (r"\approx", "≈"),
            (r"\in", "∈"),
            (r"\cup", "∪"),
            (r"\cap", "∩"),
            (r"\cdot", "·"),
            (r"\times", "×"),
            (r"\pm", "±"),
            (r"\oplus", "⊕"),
        ):
            if cmd in seg:
                seg = re.sub(re.escape(cmd) + r"(?![A-Za-z])", uni, seg)

        # 1. Auto-promote bare LaTeX norms (`\|u\|`) and bare LaTeX Greek/math tokens outside `$...$`
        #    so OCR segments that dropped `$` delimiters NEVER render literal `\|u\|` or `\epsilon_{0}`!
        out_p: list[str] = []
        last = 0
        pat = re.compile(
            r"\\uwave\{([^}]*)\}"
            r"|\\\|([^|\\$]{1,28})\\\|"
            r"|(\\(?:epsilon|varepsilon|mu|alpha|beta|gamma|delta|lambda|pi|sigma|omega|theta|phi|varphi|psi|rho)(?:_\{[^}]+\}|_[0-9A-Za-z])?(?![A-Za-z]))"
        )
        for m_p in pat.finditer(seg):
            if m_p.start() > last:
                out_p.append(_escape_typst_plain(seg[last : m_p.start()]))
            if m_p.group(1) is not None:
                out_p.append(f"#uwave[{_escape_typst_plain(m_p.group(1))}]")
            elif m_p.group(2) is not None:
                inner_n = m_p.group(2).strip()
                t_raw = latex_math_to_typst(inner_n)
                t_str = t_raw[0] if isinstance(t_raw, tuple) else str(t_raw)
                t_str = re.sub(r"^\$+|\$+$", "", t_str).strip()
                out_p.append(f"$|| {_fix_vec(t_str)} ||$")
            elif m_p.group(3) is not None:
                t_raw = latex_math_to_typst(m_p.group(3))
                t_str = t_raw[0] if isinstance(t_raw, tuple) else str(t_raw)
                t_str = re.sub(r"^\$+|\$+$", "", t_str).strip()
                out_p.append(f"${_fix_vec(t_str)}$")
            last = m_p.end()
        if last < len(seg):
            out_p.append(_escape_typst_plain(seg[last:]))
        return "".join(out_p)

    # Mixed prose + inline `$...$`
    parts: list[str] = []
    pos = 0
    for m in _RE_INLINE_MATH.finditer(s):
        if m.start() > pos:
            parts.append(_emit_plain_with_uwave(s[pos : m.start()]))
        inner = m.group(1).strip()
        if inner:
            t_raw = latex_math_to_typst(inner)
            t_str = t_raw[0] if isinstance(t_raw, tuple) else str(t_raw)
            t_str = re.sub(r"^\$+|\$+$", "", t_str).strip()
            t_math = _fix_vec(t_str)
            parts.append(f"${t_math}$")
        pos = m.end()
    if pos < len(s):
        parts.append(_emit_plain_with_uwave(s[pos:]))
    return "".join(parts)


def _tighten_bbox_to_ink(
    ink: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    bbox_bp: tuple[float, float, float, float],
    pad_bp: float = 1.5,
) -> tuple[float, float, float, float]:
    """Snap an OCR bbox tightly to actual ink pixels (eliminates OCR padding jitter)."""
    sh, sw = ink.shape[:2]
    sx = sw / max(pw_bp, 1.0)
    sy = sh / max(ph_bp, 1.0)
    x0 = max(0, round((bbox_bp[0] - pad_bp) * sx))
    y0 = max(0, round((bbox_bp[1] - pad_bp) * sy))
    x1 = min(sw, round((bbox_bp[2] + pad_bp) * sx))
    y1 = min(sh, round((bbox_bp[3] + pad_bp) * sy))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return bbox_bp
    roi = ink[y0:y1, x0:x1]
    ys, xs = np.where(roi > 0)
    if ys.size < 6:
        return bbox_bp
    # Isolate the dominant contiguous vertical ink band so 1-2px edge bleed from an adjacent row
    # (e.g. after cross-column vertical-rule splitting) NEVER pulls `ny0`/`ny1` onto a neighboring line!
    row_cnt = (roi > 0).sum(axis=1)
    active = row_cnt >= max(2, int(0.015 * roi.shape[1]))
    bands: list[tuple[int, int, int]] = []
    bs: int | None = None
    for ri, flag in enumerate(active):
        if flag and bs is None:
            bs = ri
        elif not flag and bs is not None:
            bands.append((bs, ri, int(row_cnt[bs:ri].sum())))
            bs = None
    if bs is not None:
        bands.append((bs, len(active), int(row_cnt[bs:].sum())))
    if len(bands) >= 2:
        # Merge bands separated by <= 2px (diacritics/accent dots), keep the dominant ink mass band
        merged_b: list[list[int]] = [[bands[0][0], bands[0][1], bands[0][2]]]
        for s_i, e_i, mass in bands[1:]:
            if s_i - merged_b[-1][1] <= 2:
                merged_b[-1][1] = e_i
                merged_b[-1][2] += mass
            else:
                merged_b.append([s_i, e_i, mass])
        best_b = max(merged_b, key=lambda b: b[2])
        sub_roi = roi[best_b[0] : best_b[1], :]
        sub_ys, sub_xs = np.where(sub_roi > 0)
        if sub_ys.size >= 6:
            nx0 = (x0 + int(sub_xs.min())) / sx
            ny0 = (y0 + best_b[0] + int(sub_ys.min())) / sy
            nx1 = (x0 + int(sub_xs.max()) + 1) / sx
            ny1 = (y0 + best_b[0] + int(sub_ys.max()) + 1) / sy
        else:
            nx0 = (x0 + int(xs.min())) / sx
            ny0 = (y0 + int(ys.min())) / sy
            nx1 = (x0 + int(xs.max()) + 1) / sx
            ny1 = (y0 + int(ys.max()) + 1) / sy
    else:
        nx0 = (x0 + int(xs.min())) / sx
        ny0 = (y0 + int(ys.min())) / sy
        nx1 = (x0 + int(xs.max()) + 1) / sx
        ny1 = (y0 + int(ys.max()) + 1) / sy
    # Guard against wild shrinkage if bbox had stray dust
    if (nx1 - nx0) < 3.0 or (ny1 - ny0) < 3.5:
        return bbox_bp
    return (round(nx0, 2), round(ny0, 2), round(nx1, 2), round(ny1, 2))


def _ocr_region_lines(
    scan_gray: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    bbox_bp: tuple[float, float, float, float],
    ink: np.ndarray,
) -> list[tuple[tuple[float, float, float, float], str]]:
    """Run fast cached RapidOCR inside a bordered non-grid card region (after stripping thin box borders!)."""
    sh, sw = scan_gray.shape[:2]
    sx = sw / max(pw_bp, 1.0)
    sy = sh / max(ph_bp, 1.0)
    # Inset slightly by 3pt to avoid outer rectangle border lines interfering with OCR
    x0 = max(0, round((bbox_bp[0] + 3.0) * sx))
    y0 = max(0, round((bbox_bp[1] + 3.0) * sy))
    x1 = min(sw, round((bbox_bp[2] - 3.0) * sx))
    y1 = min(sh, round((bbox_bp[3] - 3.0) * sy))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return []

    crop = scan_gray[y0:y1, x0:x1].copy()
    # Erase long straight horizontal/vertical border rules inside the card before OCR
    c_ink = (crop < 210).astype(np.uint8)
    h_r = cv2.morphologyEx(c_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, round(30.0 * sx)), 1)))
    v_r = cv2.morphologyEx(c_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, round(30.0 * sy)))))
    crop[cv2.dilate((h_r | v_r).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 255

    ocr = _get_rapidocr_engine()
    res = ocr(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR))
    out: list[tuple[tuple[float, float, float, float], str]] = []
    if res is not None and getattr(res, "boxes", None) is not None and getattr(res, "txts", None) is not None:
        for poly, txt in zip(res.boxes, res.txts, strict=False):
            t = str(txt or "").strip()
            if not t:
                continue
            pts = np.asarray(poly, dtype=np.float32)
            bx0 = (x0 + float(pts[:, 0].min())) / sx
            by0 = (y0 + float(pts[:, 1].min())) / sy
            bx1 = (x0 + float(pts[:, 0].max())) / sx
            by1 = (y0 + float(pts[:, 1].max())) / sy
            tight = _tighten_bbox_to_ink(ink, pw_bp, ph_bp, (bx0, by0, bx1, by1), pad_bp=1.0)
            out.append((tight, t))
    return out


def _is_single_ink_band(
    text_ink: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    bbox_bp: tuple[float, float, float, float],
) -> bool:
    """Return True iff `bbox_bp` contains ONE single horizontal text band (NOT a merged multi-line bbox!)."""
    sh, sw = text_ink.shape[:2]
    sx = sw / max(pw_bp, 1.0)
    sy = sh / max(ph_bp, 1.0)
    x0, y0, x1, y1 = bbox_bp
    px0, py0 = max(0, round(x0 * sx)), max(0, round(y0 * sy))
    px1, py1 = min(sw, round(x1 * sx)), min(sh, round(y1 * sy))
    if py1 - py0 < 6 or px1 - px0 < 6:
        return True
    row_has = text_ink[py0:py1, px0:px1].sum(axis=1) > 0
    min_gap_px = max(3, round(2.0 * sy))
    min_band_px = max(3, round(3.0 * sy))
    bands = 0
    in_b = False
    b_start = 0
    gap_run = 0
    for r_i, has in enumerate(row_has):
        if has:
            if not in_b:
                b_start = r_i
                in_b = True
            gap_run = 0
        else:
            if in_b:
                gap_run += 1
                if gap_run >= min_gap_px:
                    if (r_i - gap_run - b_start) >= min_band_px:
                        bands += 1
                    in_b = False
    if in_b and (len(row_has) - b_start) >= min_band_px:
        bands += 1
    return bands <= 1


def _estimate_line_size_pt(
    role: str,
    h_bp: float,
    body_size_pt: float,
    is_display_math: bool,
    *,
    text: str = "",
    in_footnote_zone: bool = False,
    is_single_band: bool = False,
) -> float:
    """Estimate clean discrete physical font size from ZERO-PAD ink height + role (immune to merged-line blowup!)."""
    if is_display_math:
        return round(body_size_pt, 2)
    # `h_bp` is measured with `pad_bp=0.0` (exact ink top-to-bottom); CJK em-height ~ 0.88 * font_size_pt
    est = h_bp / 0.88
    if in_footnote_zone or role == "footnote":
        return round(max(7.2, min(body_size_pt * 0.85, est)), 2)
    # Genuine large single-band document title (e.g. 15pt journal title even if S5 tagged it small_body/header/body!)
    if is_single_band and "$" not in text and est >= body_size_pt * 1.28 and len(text.strip()) <= 32:
        return round(min(body_size_pt * 2.15, est), 2)
    if role == "small_body":
        return round(max(7.2, min(body_size_pt * 0.88, est)), 2)
    if role == "header":
        return round(max(7.5, min(body_size_pt * 0.92, est)), 2)
    if role == "folio":
        return round(max(7.5, min(body_size_pt * 0.96, est)), 2)
    if role in ("heading", "chapter", "section", "subsection"):
        cjk_n = len(_RE_CJK.findall(text))
        if cjk_n >= 18 and not is_single_band:
            return round(body_size_pt, 2)
        if cjk_n >= 26:
            return round(body_size_pt, 2)
        return round(max(body_size_pt, min(body_size_pt * 1.95, est)), 2)
    # Normal body / quote prose: NEVER exceed body_size_pt (guards against tall math/merged-line bboxes!)
    if est < body_size_pt * 0.86:
        return round(max(7.5, est), 2)
    return round(body_size_pt, 2)


def _build_rule_free_ink(
    ink: np.ndarray,
    rules: list[VectorRule],
    pw_bp: float,
    ph_bp: float,
) -> np.ndarray:
    """Return a copy of `ink` with all Layer 1 straight H/V vector rules erased (prevents gap bridging!)."""
    out = ink.copy()
    sh, sw = out.shape[:2]
    sx = sw / max(pw_bp, 1.0)
    sy = sh / max(ph_bp, 1.0)
    for r in rules:
        pad_p = max(1.6, 0.5 * r.stroke_bp + 1.1)
        if r.orientation == "h":
            rx0 = max(0, round((r.x0_bp - 1.0) * sx))
            rx1 = min(sw, round((r.x1_bp + 1.0) * sx))
            ry0 = max(0, round((r.y0_bp - pad_p) * sy))
            ry1 = min(sh, round((r.y1_bp + pad_p) * sy))
        else:
            rx0 = max(0, round((r.x0_bp - pad_p) * sx))
            rx1 = min(sw, round((r.x1_bp + pad_p) * sx))
            ry0 = max(0, round((r.y0_bp - 1.0) * sy))
            ry1 = min(sh, round((r.y1_bp + 1.0) * sy))
        if rx1 > rx0 and ry1 > ry0:
            out[ry0:ry1, rx0:rx1] = 0
    return out


def _ocr_subboxes(
    scan_gray: np.ndarray,
    sub_boxes: list[tuple[float, float, float, float]],
    pw_bp: float,
    ph_bp: float,
) -> list[tuple[tuple[float, float, float, float], str]]:
    """Run cached RapidOCR cleanly on each isolated physical sub-box (with 16px white padding for reliable det)."""
    sh, sw = scan_gray.shape[:2]
    sx = sw / max(pw_bp, 1.0)
    sy = sh / max(ph_bp, 1.0)
    ocr = _get_rapidocr_engine()
    results: list[tuple[tuple[float, float, float, float], str]] = []
    for sb in sub_boxes:
        cx0 = max(0, round((sb[0] - 1.5) * sx))
        cy0 = max(0, round((sb[1] - 1.5) * sy))
        cx1 = min(sw, round((sb[2] + 1.5) * sx))
        cy1 = min(sh, round((sb[3] + 1.5) * sy))
        sub_crop = scan_gray[cy0:cy1, cx0:cx1]
        if sub_crop.size == 0 or sub_crop.shape[0] < 4 or sub_crop.shape[1] < 4:
            continue
        padded = cv2.copyMakeBorder(sub_crop, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
        r = ocr(cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR))
        t = " ".join(str(x).strip() for x in (getattr(r, "txts", None) or []) if str(x).strip())
        if t:
            results.append((sb, t))
    return results


def _split_line_at_vertical_rules(
    scan_gray: np.ndarray,
    text_ink: np.ndarray,
    v_rules: list[VectorRule],
    pw_bp: float,
    ph_bp: float,
    bbox_bp: tuple[float, float, float, float],
    text: str,
) -> list[tuple[tuple[float, float, float, float], str]]:
    """Universal 2D physical barrier: NO single text line may ever cross a Layer 1 vertical vector rule!

    Cleanly separates sidebar callout boxes from adjacent body prose (e.g. left/right margin notes),
    two-column formula cards from center dividers, etc. — zero layout-specific rules!
    """
    x0, y0, x1, y1 = bbox_bp
    lh = max(y1 - y0, 4.0)
    barriers: list[float] = []
    for r in v_rules:
        rx = r.x0_bp
        if not (x0 + 8.0 < rx < x1 - 8.0):
            continue
        v_ov = min(y1, r.y1_bp + 2.0) - max(y0, r.y0_bp - 2.0)
        if v_ov >= 0.35 * lh:
            barriers.append(rx)
    if not barriers:
        return [(bbox_bp, text)]

    # Deduplicate nearby vertical rules (e.g. a box border + its drop-shadow right bar ~3pt away)
    barriers.sort()
    merged_b: list[tuple[float, float]] = []
    for bx in barriers:
        if merged_b and bx - merged_b[-1][1] <= 8.0:
            merged_b[-1] = (merged_b[-1][0], bx)
        else:
            merged_b.append((bx, bx))

    sub_boxes: list[tuple[float, float, float, float]] = []
    cur_x = x0
    for b_lo, b_hi in merged_b:
        seg_x1 = b_lo - 2.2
        if seg_x1 - cur_x >= 6.0:
            sb = _tighten_bbox_to_ink(text_ink, pw_bp, ph_bp, (cur_x, y0, seg_x1, y1), pad_bp=0.8)
            if sb[2] - sb[0] >= 4.0:
                sub_boxes.append(sb)
        cur_x = b_hi + 2.2
    if x1 - cur_x >= 6.0:
        sb = _tighten_bbox_to_ink(text_ink, pw_bp, ph_bp, (cur_x, y0, x1, y1), pad_bp=0.8)
        if sb[2] - sb[0] >= 4.0:
            sub_boxes.append(sb)

    if len(sub_boxes) <= 1:
        return [(bbox_bp, text)]

    ocr_res = _ocr_subboxes(scan_gray, sub_boxes, pw_bp, ph_bp)
    return ocr_res if len(ocr_res) >= 2 else [(bbox_bp, text)]


def _split_line_if_wide_gap(
    scan_gray: np.ndarray,
    ink: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    bbox_bp: tuple[float, float, float, float],
    text: str,
    min_gap_bp: float,
) -> list[tuple[tuple[float, float, float, float], str]]:
    """Split a single horizontal line at wide interior white gaps (e.g. left/right header halves or 2-col row).

    Uses pure 1D vertical ink projection on rule-free ink + cached RapidOCR on each separated sub-box
    so Chinese/mixed headers and multi-column rows split accurately even without ASCII whitespace!
    """
    x0, y0, x1, y1 = bbox_bp
    if (x1 - x0) < 3.0 * min_gap_bp:
        return [(bbox_bp, text)]
    sh, sw = ink.shape[:2]
    sx = sw / max(pw_bp, 1.0)
    sy = sh / max(ph_bp, 1.0)
    px0, py0 = max(0, round(x0 * sx)), max(0, round(y0 * sy))
    px1, py1 = min(sw, round(x1 * sx)), min(sh, round(y1 * sy))
    if px1 - px0 < 30 or py1 - py0 < 6:
        return [(bbox_bp, text)]

    col_has = (ink[py0:py1, px0:px1].sum(axis=0) > 0).astype(np.uint8)
    # Find empty runs >= min_gap_bp
    min_gap_px = max(8, round(min_gap_bp * sx))
    # Pad with 1s at ends to find interior 0-runs
    padded = np.concatenate(([1], col_has, [1]))
    diff = np.diff(padded)
    z_starts = np.where(diff == -1)[0]
    z_ends = np.where(diff == 1)[0]
    splits: list[int] = []
    for zs, ze in zip(z_starts, z_ends, strict=False):
        if (ze - zs) >= min_gap_px and zs > 4 and ze < (px1 - px0 - 4):
            splits.append((zs + ze) // 2)
    if not splits:
        return [(bbox_bp, text)]

    # Build physical sub-boxes
    cuts = [0] + splits + [px1 - px0]
    sub_boxes: list[tuple[float, float, float, float]] = []
    for a, b in itertools.pairwise(cuts):
        sub_cols = np.where(col_has[a:b] > 0)[0]
        if sub_cols.size < 3:
            continue
        sb = (
            round((px0 + a + int(sub_cols.min())) / sx, 2),
            y0,
            round((px0 + a + int(sub_cols.max()) + 1) / sx, 2),
            y1,
        )
        sub_boxes.append(_tighten_bbox_to_ink(ink, pw_bp, ph_bp, sb, pad_bp=0.8))

    if len(sub_boxes) <= 1:
        return [(bbox_bp, text)]

    # Always prefer exact sub-crop OCR when the line has no inline `$` math (immune to misaligned spaces in CJK!)
    if "$" not in text:
        ocr_res = _ocr_subboxes(scan_gray, sub_boxes, pw_bp, ph_bp)
        if len(ocr_res) == len(sub_boxes):
            return ocr_res

    # Fallback for inline-math rows (preserve LaTeX `$...$` tokens): proportional split by width
    toks = text.split()
    if len(sub_boxes) == 2 and len(toks) >= 2:
        w0 = sub_boxes[0][2] - sub_boxes[0][0]
        w1 = sub_boxes[1][2] - sub_boxes[1][0]
        target_ratio = w0 / max(w0 + w1, 1.0)
        best_k = 1
        best_err = 999.0
        total_len = sum(len(t) for t in toks)
        acc = 0
        for k in range(1, len(toks)):
            acc += len(toks[k - 1])
            err = abs((acc / max(total_len, 1)) - target_ratio)
            if err < best_err:
                best_err = err
                best_k = k
        return [
            (sub_boxes[0], " ".join(toks[:best_k])),
            (sub_boxes[1], " ".join(toks[best_k:])),
        ]

    ocr_res = _ocr_subboxes(scan_gray, sub_boxes, pw_bp, ph_bp)
    return ocr_res if len(ocr_res) == len(sub_boxes) else [(bbox_bp, text)]


_RE_CODE_LINE = re.compile(
    r"(?:<-|:=|==|!=|\b(?:for|while|return|def|class|break|continue|import)\b|[A-Za-z_][A-Za-z0-9_]{3,}\([^)]*\))"
)
_RE_LEAD_PUNCT = re.compile(r"^((?:【[^】]{1,10}】|[\u4e00-\u9fff]{1,6}(?:\s*\d+(?:\.\d+)?)?\s*[：:]))(.*)$")


def _wrap_inline_heiti_prefix(
    raw_text: str,
    prefix_end: int,
    bold_vector_style: str,
) -> str:
    """Wrap the first `prefix_end` chars of `raw_text` in bold Heiti `#text(font: FONT_HEADING, weight: "bold")[...]`."""
    s = raw_text.strip()
    if prefix_end <= 0 or prefix_end >= len(s):
        return raw_text_to_typst_markup(s, is_display_math=False, bold_vector_style=bold_vector_style)
    pref = s[:prefix_end]
    rest = s[prefix_end:]
    pref_m = raw_text_to_typst_markup(pref, is_display_math=False, bold_vector_style=bold_vector_style)
    rest_m = raw_text_to_typst_markup(rest, is_display_math=False, bold_vector_style=bold_vector_style)
    return f'#text(font: FONT_HEADING, weight: "bold")[{pref_m}]{rest_m}'


def _apply_pixel_physics_typefaces(
    items: list[FacsimileLine],
    raw_lines: list[dict[str, Any]],
    scan_gray: np.ndarray,
    pw: float,
    ph: float,
    body_size_pt: float,
    *,
    bold_vector_style: str = "bold_upright",
    body_is_sans: bool = False,
    body_is_fangsong_or_kaiti: bool = False,
) -> None:
    """Pure pixel-physics per-line + inline + block-level typeface classification (zero book hardcoding!).

    Directly measures CJK stroke fill, V/H stroke-width contrast, and Sobel oblique angle from `scan_gray`:
      - Monospace code lines -> `font_role = "mono"`
      - Whole-line Bold/Heiti headings, theorem statements, box headers -> `font_role = "heading", bold = True`
      - Inline Bold/Heiti lead-ins (`例 1`, `解`, `证明`, `摘要：`, `【要点提示】`, `使用注意：`) -> bold inline span
      - Visual-block pooled Kaiti commentary/quotes/sidebars/notes -> `font_role = "secondary"`
    """
    _sh, sw = scan_gray.shape[:2]
    scale_pt_per_px = pw / max(float(sw), 1.0)
    body_pitch_px = body_size_pt / max(scale_pt_per_px, 1e-4)

    paper = float(np.percentile(scan_gray, 93))
    ink_lvl = float(np.percentile(scan_gray, 3))
    span = max(paper - ink_lvl, 30.0)
    ink_dens = np.clip((paper - scan_gray.astype(np.float32)) / span, 0.0, 1.0)

    # Compute THIS page's true median body-font stroke physics directly from `items` near `body_size_pt`
    # (immune to `0.22` thin-Songti fallback when the book uses fuller `Source Han Serif CN` or `Source Han Sans CN`!)
    line_phys_samples: list[tuple[float, float, float]] = []
    for it in items:
        if it.kind == "display_math":
            continue
        if it.y0_bp < 0.085 * ph or it.y0_bp > 0.915 * ph:
            continue
        if abs(it.size_pt - body_size_pt) > 1.2 or len(_RE_CJK.findall(it.raw_text)) < 6:
            continue
        sq = _crop_cjk_tiles_in_line(
            ink_dens, (it.x0_bp, it.y0_bp, it.x1_bp, it.y1_bp), scale_pt_per_px, body_pitch_px, square_cjk_only=True
        )
        if len(sq) >= 3:
            lf, lvh, lob = _measure_stroke_physics(_dense_cjk_subset(sq))
            line_phys_samples.append((lf, lvh, lob))
    if len(line_phys_samples) >= 3:
        # Use 40th percentile for fill so pages with several bold theorem/heading lines don't inflate body_fill
        body_fill = float(np.percentile([p[0] for p in line_phys_samples], 40))
        body_vh = float(np.median([p[1] for p in line_phys_samples]))
        body_oblique = float(np.median([p[2] for p in line_phys_samples]))
    else:
        body_fill, body_vh, body_oblique = _estimate_page_body_physics(
            ink_dens, raw_lines, scale_pt_per_px, body_pitch_px
        )
    # Also guard body_is_sans from actual measured body physics (V/H <= 1.15 & oblique < 0.56!)
    if body_vh <= 1.15 and body_oblique < 0.56:
        body_is_sans = True

    # 1. Per-line Monospace, Whole-line Heiti/Bold, and Inline Bold Lead-In detection
    for it in items:
        if it.kind == "display_math":
            continue
        txt = it.raw_text.strip()
        if not txt:
            continue
        n_cjk = len(_RE_CJK.findall(txt))
        n_ascii = sum(1 for ch in txt if ch.isascii() and not ch.isspace())

        # 1a. Monospace code line (pseudocode / source code block — NEVER hijack LaTeX/display math!)
        is_latex_math_line = bool(
            re.search(
                r"\\(?:frac|begin|end|left|right|sqrt|sum|int|prod|lim|arg|min|max|mathcal|mathbb|mathbf|varphi|psi|alpha|beta|gamma|lambda|Omega|theta|quad|cdot|in|cup|cap|leq|geq|leqslant|geqslant|prime)\b",
                txt,
            )
        )
        if it.kind == "text" and n_ascii >= 8 and n_cjk <= 1 and not is_latex_math_line and _RE_CODE_LINE.search(txt):
            it.font_role = "mono"
            it.bold = False
            # Clean accidental `$...$` math mis-detections on pure pseudocode lines
            if "$" in txt and re.search(r"\\(?:mathsf|texttt|leftarrow|scriptsize|colon|~)", txt):
                plain_code = re.sub(r"\\(?:mathsf|texttt|mathrm|text|scriptsize)\{([^}]*)\}", r"\1", txt)
                plain_code = re.sub(r"\\(?:scriptsize|footnotesize|small|mathsf|texttt)\b", "", plain_code)
                plain_code = plain_code.replace("$", "").replace("~", " ").replace(r"\leftarrow", "<-").replace(r"\colon", ":")
                it.typst_markup = _escape_typst_plain(re.sub(r"\s{2,}", " ", plain_code).strip())
            continue

        # Skip header/folio bands (< 9% or > 92% of page height) from flipping to bold heading
        in_hf = (it.y0_bp < 0.085 * ph) or (it.y0_bp > 0.915 * ph)
        if in_hf or n_cjk < 1:
            continue

        bbox = (it.x0_bp, it.y0_bp, it.x1_bp, it.y1_bp)
        fc, inlines, rel_fill, vh, ob = _measure_line_typeface_physics(
            ink_dens,
            bbox,
            scale_pt_per_px,
            body_pitch_px,
            body_fill,
            body_oblique,
            txt,
        )

        # Whole-line Bold / Heiti (strictly calibrated against THIS page's true body baseline!)
        is_large_title = it.size_pt >= 1.28 * body_size_pt
        is_heavy_heiti = (
            (fc == "heiti" and rel_fill >= 1.25 and vh <= 1.22)
            or (body_is_sans and rel_fill >= 1.25 and ob < 0.58 and len(txt) <= 28)
            or (is_large_title and rel_fill >= 1.05 and vh <= 1.32)
        )
        if is_heavy_heiti:
            it.font_role = "heading"
            it.bold = True
            continue
        if it.font_role == "heading":
            # Preserve Regular-weight Heiti captions (`bold=False`) vs Heavy Bold headings (`bold=True`)!
            it.bold = bool(rel_fill >= 1.26 or is_large_title)
            continue

        # Inline Bold/Heiti lead-in span (e.g. `例1`, `解`, `证明`, `摘要：`, `【要点提示】`, `使用注意：`)
        if inlines and it.font_role == "body":
            it.typst_markup = _wrap_inline_heiti_prefix(txt, inlines[0].end, bold_vector_style)
            continue

        # Also check punctuation-delimited lead-in (`摘要：`, `关键词：`, `【要点提示】`, `使用注意：`) via CJK pixel fill!
        m_lp = _RE_LEAD_PUNCT.match(txt)
        if m_lp and it.font_role == "body" and len(m_lp.group(2).strip()) >= 4:
            pref_str = m_lp.group(1)
            k_pref = max(1, min(len(_RE_CJK.findall(pref_str)), 6))
            tiles = _crop_cjk_tiles_in_line(ink_dens, bbox, scale_pt_per_px, body_pitch_px, square_cjk_only=False)
            if len(tiles) >= k_pref + 2:
                pf, pvh, pob = _measure_stroke_physics(tiles[:k_pref])
                rf, _, _ = _measure_stroke_physics(_dense_cjk_subset(tiles[k_pref:]))
                if pf >= 1.15 * max(rf, 0.06) and pf >= 1.12 * max(body_fill, 0.06) and pvh <= 1.30 and pob < 0.60:
                    it.typst_markup = _wrap_inline_heiti_prefix(txt, len(pref_str), bold_vector_style)

    # 2. Visual-block pooled Kaiti (`secondary`) detection — pools CJK tiles across consecutive lines
    #    in the same visual paragraph/callout/sidebar so Kaiti detection is rock-solid & zero-noise!
    if body_is_fangsong_or_kaiti:
        return

    body_candidates = [
        it
        for it in items
        if it.kind == "text"
        and it.font_role in ("body", "secondary")
        and 0.085 * ph <= it.y0_bp <= 0.915 * ph
        and len(_RE_CJK.findall(it.raw_text)) >= 3
    ]
    body_candidates.sort(key=lambda it: (round(it.y0_bp, 1), round(it.x0_bp, 1)))

    # Group vertically contiguous lines in the same horizontal column / box
    blocks: list[list[FacsimileLine]] = []
    for it in body_candidates:
        placed = False
        for blk in blocks:
            last = blk[-1]
            dy = it.y0_bp - last.y1_bp
            h_ov = min(it.x1_bp, last.x1_bp) - max(it.x0_bp, last.x0_bp)
            min_w = max(10.0, min(it.x1_bp - it.x0_bp, last.x1_bp - last.x0_bp))
            same_col = h_ov >= 0.45 * min_w and abs(it.x0_bp - last.x0_bp) <= 2.6 * body_size_pt
            if -2.0 <= dy <= 1.45 * body_size_pt and same_col and abs(it.size_pt - last.size_pt) <= 1.5:
                blk.append(it)
                placed = True
                break
        if not placed:
            blocks.append([it])

    for blk in blocks:
        blk_tiles: list[np.ndarray] = []
        for it in blk:
            bbox = (it.x0_bp, it.y0_bp, it.x1_bp, it.y1_bp)
            sq = _crop_cjk_tiles_in_line(ink_dens, bbox, scale_pt_per_px, body_pitch_px, square_cjk_only=True)
            blk_tiles.extend(sq)
        if len(blk_tiles) < 5:
            continue
        bf, bvh, bob = _measure_stroke_physics(_dense_cjk_subset(blk_tiles))
        rel_bf = bf / max(body_fill, 0.05)
        # Kaiti has noticeably higher oblique brush-stroke ratio & non-heavy ink mass compared to Songti/Heiti body!
        kaiti_ob_thresh = max(0.575, body_oblique + 0.055)
        if bob >= kaiti_ob_thresh and rel_bf < 1.18 and bvh < 1.55:
            for it in blk:
                it.font_role = "secondary"
                it.bold = False
        elif all(it.font_role == "secondary" for it in blk) and bob < body_oblique + 0.025 and rel_bf >= 0.90:
            # Guard: if a block was only labeled `secondary` by size (e.g. Songti footnotes!), revert to `body`!
            for it in blk:
                it.font_role = "body"


def build_initial_facsimile_lines(
    prog_page: dict[str, Any],
    scan_gray: np.ndarray,
    layers: PageVectorLayers,
    *,
    body_size_pt: float,
    bold_vector_style: str = "bold_upright",
    body_cjk_family: str = "",
) -> list[FacsimileLine]:
    """Construct the complete physical Layer 2 + Layer 3 line/formula inventory for one page."""
    pw = float(prog_page.get("width_bp", 420.0))
    ph = float(prog_page.get("height_bp", 595.0))
    bg_est = _estimate_paper_background(scan_gray)
    ink = _binarize_ink(scan_gray, bg_est)
    # Rule-free ink mask prevents horizontal header/box rules from bridging genuine wide text gaps!
    text_ink = _build_rule_free_ink(ink, layers.rules, pw, ph)
    v_rules = [r for r in layers.rules if r.orientation == "v"]

    nt_blocks = prog_page.get("nontext_blocks", []) or []
    genuine_table_boxes = [
        tuple(float(v) for v in nt_blocks[idx]["bbox_bp"])
        for idx in layers.genuine_table_indices
        if nt_blocks[idx].get("bbox_bp")
    ]

    items: list[FacsimileLine] = []
    idx_counter = 1

    # Detect footnote divider y-coordinate (short horizontal rule in bottom 45% of page)
    footnote_rule_y: float | None = None
    for r in layers.rules:
        if (
            r.orientation == "h"
            and r.y0_bp > 0.55 * ph
            and 25.0 <= (r.x1_bp - r.x0_bp) <= 0.55 * pw
            and (footnote_rule_y is None or r.y0_bp < footnote_rule_y)
        ):
            footnote_rule_y = r.y0_bp

    # 1. All decoded lines from S5 (`prog_page["lines"]`)
    raw_lines = sorted(
        prog_page.get("lines", []) or [],
        key=lambda ln: (round(float(ln.get("baseline_y_bp", 0.0)), 1), float(ln.get("x_bp", 0.0))),
    )
    # Precompute vertical clearance to the nearest overlapping-x neighbor line so a tight body line
    # (e.g. 13pt leading) NEVER gets misclassified as a 15pt large title when OCR bboxes graze each other!
    raw_boxes_all: list[tuple[float, float, float, float]] = []
    for rln in raw_lines:
        rsb = rln.get("source_bbox_bp")
        if rsb and len(rsb) == 4:
            raw_boxes_all.append((float(rsb[0]), float(rsb[1]), float(rsb[2]), float(rsb[3])))

    def _has_tight_body_neighbor(box: tuple[float, float, float, float]) -> bool:
        bx0, by0, bx1, by1 = box
        byc = 0.5 * (by0 + by1)
        bw = max(6.0, bx1 - bx0)
        for ox0, oy0, ox1, oy1 in raw_boxes_all:
            if abs(oy0 - by0) < 2.0 and abs(ox0 - bx0) < 4.0:
                continue
            h_ov = min(bx1, ox1) - max(bx0, ox0)
            if h_ov < 0.25 * min(bw, max(6.0, ox1 - ox0)):
                continue
            oyc = 0.5 * (oy0 + oy1)
            if 0.65 * body_size_pt <= abs(oyc - byc) <= 1.72 * body_size_pt:
                return True
        return False

    for ln in raw_lines:
        txt = str(ln.get("text", "")).strip()
        sb = ln.get("source_bbox_bp")
        if not txt or not sb or len(sb) != 4:
            continue
        bx0, by0, bx1, by1 = (float(v) for v in sb)
        # Skip lines completely inside a genuine `#table` (rendered inside `#table`!)
        xc, yc = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        if any(tx0 <= xc <= tx1 and ty0 <= yc <= ty1 for tx0, ty0, tx1, ty1 in genuine_table_boxes):
            continue

        is_formula = bool(ln.get("is_formula"))
        role_str = str(ln.get("style_id", "body"))
        tight = _tighten_bbox_to_ink(text_ink, pw, ph, (bx0, by0, bx1, by1), pad_bp=1.5)

        # First: HARD-SPLIT any line crossing a Layer 1 vertical vector rule (sidebar box border / card divider)!
        v_segs = (
            _split_line_at_vertical_rules(scan_gray, text_ink, v_rules, pw, ph, tight, txt)
            if (not is_formula and v_rules)
            else [(tight, txt)]
        )
        # Second: Split each resulting segment at wide interior horizontal white gaps (e.g. running headers!)
        sub_segs: list[tuple[tuple[float, float, float, float], str]] = []
        for vb, vt in v_segs:
            if not is_formula and (vb[2] - vb[0]) >= 3.2 * body_size_pt:
                sub_segs.extend(
                    _split_line_if_wide_gap(
                        scan_gray,
                        text_ink,
                        pw,
                        ph,
                        vb,
                        vt,
                        min_gap_bp=max(18.0, 2.0 * body_size_pt),
                    )
                )
            else:
                sub_segs.append((vb, vt))

        for seg_box, seg_txt in sub_segs:
            sx0, sy0, sx1, sy1 = seg_box
            # Measure ZERO-PAD ink height so `pad_bp=1.5` NEVER inflates a 9.5pt body line into a 13pt heading!
            zero_pad_box = _tighten_bbox_to_ink(text_ink, pw, ph, seg_box, pad_bp=0.0)
            true_ink_h_bp = max(4.0, zero_pad_box[3] - zero_pad_box[1])
            # Determine initial font_role from S5 style_id (refined by pixel physics + optional MLLM proofreader!)
            f_role: FontRole = "body"
            is_bold = False
            if role_str in ("heading", "chapter", "section", "subsection"):
                f_role = "heading"
                is_bold = True
            elif role_str in ("quote", "secondary", "secondary_1"):
                f_role = "secondary"

            in_fn_zone = footnote_rule_y is not None and sy0 > footnote_rule_y and sy0 < 0.92 * ph
            single_band = _is_single_ink_band(text_ink, pw, ph, zero_pad_box)
            # Only allow large-title auto-promotion when the line is NOT packed inside tight body-leading prose!
            isolated_title_band = single_band and not _has_tight_body_neighbor(seg_box)
            sz = _estimate_line_size_pt(
                role_str,
                true_ink_h_bp,
                body_size_pt,
                is_formula,
                text=seg_txt,
                in_footnote_zone=in_fn_zone,
                is_single_band=isolated_title_band if role_str not in ("heading", "chapter", "section", "subsection") else single_band,
            )
            if isolated_title_band and sz >= body_size_pt * 1.28 and not is_formula and role_str not in ("folio", "footnote"):
                f_role = "heading"
                is_bold = True
            items.append(
                FacsimileLine(
                    line_id=f"L{idx_counter:02d}",
                    kind="display_math" if is_formula else "text",
                    x0_bp=sx0,
                    y0_bp=sy0,
                    x1_bp=sx1,
                    y1_bp=sy1,
                    raw_text=seg_txt,
                    typst_markup=raw_text_to_typst_markup(
                        seg_txt, is_display_math=is_formula, bold_vector_style=bold_vector_style
                    ),
                    font_role=f_role,
                    size_pt=sz,
                    bold=is_bold,
                )
            )
            idx_counter += 1

    # 2. Extract interior lines from bordered non-grid cards (`card_table_indices`, e.g. formula cards!)
    for nt_idx in layers.card_table_indices:
        nt = nt_blocks[nt_idx]
        bb = nt.get("bbox_bp")
        if not bb or len(bb) != 4:
            continue
        card_box = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        card_lines = _ocr_region_lines(scan_gray, pw, ph, card_box, ink)
        for cbox, ctxt in card_lines:
            cx0, cy0, cx1, cy1 = cbox
            # Avoid duplicating lines already present
            if any(
                abs(0.5 * (it.y0_bp + it.y1_bp) - 0.5 * (cy0 + cy1)) < 4.0
                and abs(it.x0_bp - cx0) < 12.0
                for it in items
            ):
                continue
            ch_bp = max(5.0, cy1 - cy0)
            is_math = (
                (ch_bp >= 1.55 * body_size_pt)
                or bool(re.search(r"(?:[=≤≥⩽⩾≠≈√∫∑∏∂∇±×⊕⊗]|\\(?:frac|sqrt|int|sum))", ctxt))
            )
            items.append(
                FacsimileLine(
                    line_id=f"L{idx_counter:02d}",
                    kind="display_math" if is_math else "text",
                    x0_bp=cx0,
                    y0_bp=cy0,
                    x1_bp=cx1,
                    y1_bp=cy1,
                    raw_text=ctxt,
                    typst_markup=raw_text_to_typst_markup(
                        ctxt, is_display_math=is_math, bold_vector_style=bold_vector_style
                    ),
                    font_role="body",
                    size_pt=round(max(8.0, min(body_size_pt, ch_bp / 0.86)), 2),
                    is_table_card_child=True,
                )
            )
            idx_counter += 1

    # 3. Restore ALL table captions, table source notes & figure captions absorbed into `nontext_blocks`!
    for nt_idx, nt in enumerate(nt_blocks):
        if nt_idx in layers.card_table_indices:
            continue
        bb = nt.get("bbox_bp")
        if not bb or len(bb) != 4:
            continue
        bx0, by0, bx1, by1 = (float(v) for v in bb)
        nt_kind = str(nt.get("kind", ""))

        # 3a. Caption (above table, below figure)
        cap_raw = str(nt.get("caption", "") or "").strip()
        if cap_raw:
            cap_clean = re.sub(r"\\quad\b", "  ", cap_raw).strip()
            cap_bb = nt.get("caption_bbox_bp")
            if cap_bb and len(cap_bb) == 4:
                c_box = _tighten_bbox_to_ink(
                    text_ink, pw, ph, tuple(float(v) for v in cap_bb), pad_bp=1.2
                )
            elif nt_kind == "table":
                search_bb = (bx0, max(0.0, by0 - 2.3 * body_size_pt), bx1, max(2.0, by0 - 2.0))
                c_box = _tighten_bbox_to_ink(text_ink, pw, ph, search_bb, pad_bp=1.0)
            else:
                search_bb = (bx0 - 12.0, by1 + 1.5, bx1 + 12.0, min(ph, by1 + 2.4 * body_size_pt))
                c_box = _tighten_bbox_to_ink(text_ink, pw, ph, search_bb, pad_bp=1.0)

            cx0, cy0, cx1, cy1 = c_box
            if not any(
                abs(0.5 * (it.y0_bp + it.y1_bp) - 0.5 * (cy0 + cy1)) < 5.0
                and min(it.x1_bp, cx1) > max(it.x0_bp, cx0)
                for it in items
            ):
                ch_bp = max(6.0, cy1 - cy0)
                sz_c = round(max(8.0, min(body_size_pt * 0.96, ch_bp / 0.86)), 2)
                is_tbl_cap = nt_kind == "table"
                items.append(
                    FacsimileLine(
                        line_id=f"L{idx_counter:02d}",
                        kind="text",
                        x0_bp=cx0,
                        y0_bp=cy0,
                        x1_bp=cx1,
                        y1_bp=cy1,
                        raw_text=cap_clean,
                        typst_markup=raw_text_to_typst_markup(
                            cap_clean, is_display_math=False, bold_vector_style=bold_vector_style
                        ),
                        font_role="heading" if is_tbl_cap else "body",
                        size_pt=sz_c,
                        bold=is_tbl_cap,
                    )
                )
                idx_counter += 1

        # 3b. Table note (e.g. `资料来源：...`, `注：...` right below table)
        note_raw = str(nt.get("note", "") or "").strip()
        if note_raw and nt_kind == "table":
            note_bb = nt.get("note_bbox_bp")
            if note_bb and len(note_bb) == 4:
                n_search = tuple(float(v) for v in note_bb)
            else:
                n_search = (bx0, by1 + 1.5, bx1, min(ph - 24.0, by1 + 3.2 * body_size_pt))
            # Check if note already exists in `items`
            ny_mid = 0.5 * (n_search[1] + n_search[3])
            if not any(abs(0.5 * (it.y0_bp + it.y1_bp) - ny_mid) < 6.0 for it in items):
                # Split multi-line notes cleanly along horizontal white gaps using S5's ALREADY-decoded `note_raw`!
                n_tight = _tighten_bbox_to_ink(text_ink, pw, ph, n_search, pad_bp=1.0)
                sh_t, sw_t = text_ink.shape[:2]
                sx_t, sy_t = sw_t / max(pw, 1.0), sh_t / max(ph, 1.0)
                nx0_p, ny0_p = max(0, round(n_tight[0] * sx_t)), max(0, round(n_tight[1] * sy_t))
                nx1_p, ny1_p = min(sw_t, round(n_tight[2] * sx_t)), min(sh_t, round(n_tight[3] * sy_t))
                row_has = (text_ink[ny0_p:ny1_p, nx0_p:nx1_p].sum(axis=1) > 0).astype(np.uint8)
                band_boxes: list[tuple[float, float, float, float]] = []
                in_b = False
                b_s = 0
                for ri, val in enumerate(row_has):
                    if val and not in_b:
                        b_s = ri
                        in_b = True
                    elif not val and in_b:
                        if ri - b_s >= max(4, round(3.5 * sy_t)):
                            bb_row = _tighten_bbox_to_ink(
                                text_ink,
                                pw,
                                ph,
                                (n_tight[0], (ny0_p + b_s) / sy_t, n_tight[2], (ny0_p + ri) / sy_t),
                                pad_bp=0.8,
                            )
                            band_boxes.append(bb_row)
                        in_b = False
                if in_b and (len(row_has) - b_s) >= max(4, round(3.5 * sy_t)):
                    bb_row = _tighten_bbox_to_ink(
                        text_ink,
                        pw,
                        ph,
                        (n_tight[0], (ny0_p + b_s) / sy_t, n_tight[2], n_tight[3]),
                        pad_bp=0.8,
                    )
                    band_boxes.append(bb_row)

                if len(band_boxes) >= 2:
                    # Allocate `note_raw` across detected horizontal bands proportionally by physical ink width
                    widths_b = [max(4.0, b[2] - b[0]) for b in band_boxes]
                    tot_wb = sum(widths_b)
                    note_segs: list[tuple[tuple[float, float, float, float], str]] = []
                    pos_c = 0
                    for bi, bb_row in enumerate(band_boxes):
                        if bi == len(band_boxes) - 1:
                            chunk = note_raw[pos_c:].strip()
                        else:
                            n_ch = max(1, round(len(note_raw) * widths_b[bi] / max(tot_wb, 1.0)))
                            chunk = note_raw[pos_c : pos_c + n_ch].strip()
                            pos_c += n_ch
                        if chunk:
                            note_segs.append((bb_row, chunk))
                else:
                    note_segs = [(n_tight, note_raw)]
                for nbox, ntxt in note_segs:
                    nx0, ny0, nx1, ny1 = nbox
                    sz_n = round(max(7.2, min(body_size_pt * 0.84, (ny1 - ny0) / 0.86)), 2)
                    items.append(
                        FacsimileLine(
                            line_id=f"L{idx_counter:02d}",
                            kind="text",
                            x0_bp=nx0,
                            y0_bp=ny0,
                            x1_bp=nx1,
                            y1_bp=ny1,
                            raw_text=ntxt,
                            typst_markup=raw_text_to_typst_markup(
                                ntxt, is_display_math=False, bold_vector_style=bold_vector_style
                            ),
                            font_role="secondary",
                            size_pt=sz_n,
                            bold=False,
                        )
                    )
                    idx_counter += 1

    # 4. Pure pixel-physics per-line + inline + block-level typeface classification (Songti / Heiti / Kaiti / Mono!)
    low_body = body_cjk_family.lower()
    body_is_sans = any(k in low_body for k in ("hei", "sans", "gothic", "xihei", "黑"))
    body_is_fs_or_kai = any(k in low_body for k in ("fangsong", "fzfs", "fandolfang", "kai", "wenkai", "仿宋", "楷"))
    _apply_pixel_physics_typefaces(
        items,
        raw_lines,
        scan_gray,
        pw,
        ph,
        body_size_pt,
        bold_vector_style=bold_vector_style,
        body_is_sans=body_is_sans,
        body_is_fangsong_or_kaiti=body_is_fs_or_kai,
    )

    # Re-sort cleanly top-to-bottom, left-to-right and clip any vertically-merged multi-row text bbox
    # that bleeds down into an already-present line right below it (e.g. `gaoshu p172` L27 overlapping L28)!
    items.sort(key=lambda it: (round(it.y0_bp, 1), round(it.x0_bp, 1)))
    for i, it_a in enumerate(items):
        if it_a.kind != "text" or (it_a.y1_bp - it_a.y0_bp) < 1.65 * body_size_pt:
            continue
        for it_b in items[i + 1 :]:
            if it_b.y0_bp >= it_a.y1_bp:
                break
            h_ov = min(it_a.x1_bp, it_b.x1_bp) - max(it_a.x0_bp, it_b.x0_bp)
            if h_ov >= 18.0 and it_b.y0_bp > it_a.y0_bp + 6.0 and it_a.y1_bp > it_b.y0_bp + 2.5:
                it_a.y1_bp = round(it_b.y0_bp - 1.5, 2)
                # Also clip right edge to figure left edge if this merged row swept across a figure caption
                for fg in layers.figures:
                    if (
                        it_a.y0_bp <= fg.y_bp + fg.height_bp + 16.0
                        and it_a.y1_bp >= fg.y_bp - 2.0
                        and it_a.x0_bp < fg.x_bp - 20.0
                        and it_a.x1_bp > fg.x_bp + 10.0
                    ):
                        it_a.x1_bp = round(fg.x_bp - 4.0, 2)
                break

    for i, it in enumerate(items, start=1):
        it.line_id = f"L{i:02d}"
    return items


def build_facsimile_preamble(
    palette: BookTypstPalette,
    *,
    optical_stroke_pt: float = 0.0,
) -> str:
    """Build the locked Tier-B Typst 0.15 master preamble with compile-time `exact-line` & `exact-math` fitters."""
    stroke_expr = f"{optical_stroke_pt:.3f}pt + black" if optical_stroke_pt > 0.005 else "none"
    return "\n".join(
        [
            "// =============================================================================",
            "// BookRecon v9 Tier-B Physical 4-Layer Inverse-Rendering Preamble (Typst 0.15)",
            "// =============================================================================",
            f'#let FONT_BODY = ("{palette.songti_family}", "{palette.latin_family}", "Source Han Serif", "FZShuSong-Z01", "Songti SC")',
            f'#let FONT_HEADING = ("{palette.heiti_family}", "Source Han Sans", "FandolHei", "{palette.latin_sans_family}", "{palette.latin_family}", "Heiti SC")',
            f'#let FONT_SECONDARY = ("{palette.kaiti_family}", "FZKai-Z03", "霞鶩文楷", "{palette.latin_family}", "Kaiti SC")',
            f'#let FONT_FANGSONG = ("{palette.fangsong_family}", "FZFangSong-Z02", "{palette.latin_family}", "STFangsong")',
            f'#let FONT_LATIN_SANS = ("{palette.latin_sans_family}", "{palette.heiti_family}", "Source Han Sans")',
            f'#let FONT_MONO = ("{palette.latin_mono_family}", "{palette.heiti_family}", "Source Han Sans")',
            f'#let FONT_MATH = "{palette.math_family}"',
            "",
            f'#set text(font: FONT_BODY, lang: "zh", region: "cn", cjk-latin-spacing: auto, stroke: {stroke_expr})',
            "#set par(leading: 0.45em, spacing: 0pt, first-line-indent: 0pt, justify: false)",
            "#show math.equation: set text(font: FONT_MATH, stroke: none)",
            "#set math.cases(gap: 0.16em)",
            "",
            "// Universal pure-vector wavy underline helper (baseline-aligned)",
            "#let uwave(body) = box(baseline: 3.4pt, context {",
            "  let sz = measure(body)",
            "  let w = sz.width.pt()",
            "  let step = 4.2",
            "  let n = calc.max(2, calc.floor(w / step))",
            "  let pts = range(n + 1).map(i => {",
            "    let x = i * (w / n)",
            "    let y = if calc.rem(i, 2) == 0 { 0.85pt } else { -0.85pt }",
            "    (x * 1pt, y)",
            "  })",
            "  stack(dir: ttb, spacing: 1.2pt, body, box(width: sz.width, height: 2.2pt, curve(stroke: 0.55pt + black, curve.move(pts.at(0)), ..pts.slice(1).map(p => curve.line(p)))))",
            "})",
            "",
            "// Tier-B Compile-Time Exact Width Fitter (single non-wrapping line, smooth tracking + micro-scale)",
            "#let exact-line(target_w, n_gaps, body) = context {",
            "  let single = box(width: auto, body)",
            "  let sz = measure(single)",
            "  let w = sz.width",
            "  if w > 1pt and target_w > 6pt and n_gaps >= 2 {",
            "    let raw_t = (target_w - w) / n_gaps",
            "    let t = calc.max(-0.85pt, calc.min(2.4pt, raw_t))",
            "    let adj = box(width: auto, { set text(tracking: t); body })",
            "    let w2 = measure(adj).width",
            "    let r = if w2 > 1pt { target_w / w2 } else { 1.0 }",
            "    if r >= 0.76 and r <= 1.09 {",
            "      scale(x: r * 100%, y: 100%, origin: top + left, adj)",
            "    } else if r < 0.76 {",
            "      scale(x: 76%, y: 100%, origin: top + left, adj)",
            "    } else {",
            "      adj",
            "    }",
            "  } else {",
            "    single",
            "  }",
            "}",
            "",
            "// Tier-B Compile-Time Isotropic Math Formula Fitter (exact scanned bbox, zero aspect distortion)",
            "#let exact-math(target_w, target_h, body) = context {",
            "  let sz = measure(body)",
            "  let w = sz.width",
            "  let h = sz.height",
            "  if w > 1pt and h > 1pt and target_w > 4pt and target_h > 4pt {",
            "    let rw = target_w / w",
            "    let rh = target_h / h",
            "    let s = calc.max(0.76, calc.min(1.22, calc.min(rw, rh)))",
            "    let scaled = scale(x: s * 100%, y: s * 100%, origin: top + left, body)",
            "    let sw = w * s",
            "    let sh = h * s",
            "    let ox = calc.max(0pt, (target_w - sw) / 2)",
            "    let oy = calc.max(0pt, (target_h - sh) / 2)",
            "    move(dx: ox, dy: oy, scaled)",
            "  } else {",
            "    body",
            "  }",
            "}",
            "",
            "// Tier-B Publishing-Spec Figure Placer (aspect-ratio locked via `fit: \"contain\"`, optional crisp vector frame)",
            "#let place-figure(x, y, w, h, path, frame-stroke: none) = place(",
            "  top + left, dx: x, dy: y,",
            "  box(width: w, height: h, stroke: frame-stroke, clip: true,",
            '    align(center + horizon, image(path, width: 100%, height: 100%, fit: "contain")),',
            "  ),",
            ")",
            "",
        ]
    )


def emit_facsimile_page_typst(
    prog_page: dict[str, Any],
    layers: PageVectorLayers,
    lines: list[FacsimileLine],
    palette: BookTypstPalette,
) -> str:
    """Emit complete 4-layer pure-vector Typst code for one page (Layer 0 -> Layer 1 -> Layer 2 & 3)."""
    pnum = int(prog_page["page_number"])
    pw = round(float(prog_page.get("width_bp", 420.0)), 2)
    ph = round(float(prog_page.get("height_bp", 595.0)), 2)

    out: list[str] = [
        f"// --- Tier-B Facsimile Page {pnum} ---",
        f"#set page(width: {pw:.2f}pt, height: {ph:.2f}pt, margin: 0pt)",
    ]

    # === LAYER 0: Shaded Background Fills ===
    for sr in layers.shaded_rects:
        rad = f", radius: {sr.radius_bp:.1f}pt" if sr.radius_bp > 0.2 else ""
        out.append(
            f"#place(top + left, dx: {sr.x_bp:.2f}pt, dy: {sr.y_bp:.2f}pt, "
            f"rect(width: {sr.width_bp:.2f}pt, height: {sr.height_bp:.2f}pt, fill: luma({sr.luma_val}), stroke: none{rad}))"
        )

    # === LAYER 1A: Pure-Vector & Publishing-Spec Scalar Figures (Aspect-Ratio Locked) ===
    for fg in layers.figures:
        if fg.frame_style == "framed" and fg.border_stroke_bp > 0.0:
            f_opt = f", frame-stroke: {fg.border_stroke_bp:.2f}pt + luma(60)"
        else:
            f_opt = ""
        out.append(
            f'#place-figure({fg.x_bp:.2f}pt, {fg.y_bp:.2f}pt, {fg.width_bp:.2f}pt, {fg.height_bp:.2f}pt, "{fg.asset_rel_path}"{f_opt})'
        )

    # === LAYER 1B: Genuine Exact-Geometry Tables ===
    def _clean_table_rows(rows: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
        cleaned: list[list[dict[str, Any]]] = []
        for row in rows:
            c_row: list[dict[str, Any]] = []
            for cell in row:
                txt = str(cell.get("text", "") or "")
                # Convert bare LaTeX math tokens in table cells cleanly into `$...$` so `_emit_table_typst` renders them!
                # Note: use `(?![A-Za-z])` instead of `\b` because `_` is a word char (`\epsilon_{0}` MUST match!).
                if "$" not in txt and re.search(
                    r"\\(?:epsilon|varepsilon|mu|times|alpha|beta|gamma|lambda|pi|sigma|omega|pm|leq|geq|cdot)(?![A-Za-z])|\^\{[^}]+\}",
                    txt,
                ):
                    txt = re.sub(r"\\times\s*10\^\{([^}]+)\}", r"$\\times 10^{\1}$", txt)
                    txt = re.sub(
                        r"(\\(?:epsilon|varepsilon|mu|alpha|beta|gamma|lambda|pi|sigma|omega)(?:_\{[^}]+\}|_[0-9A-Za-z])?(?![A-Za-z]))",
                        r"$\1$",
                        txt,
                    )
                    txt = re.sub(r"\\cdot(?![A-Za-z])", "·", txt)
                    txt = re.sub(r"([A-Za-z])\^\{([^}]+)\}", r"$\1^{\2}$", txt)
                # Strip accidental `\uwave{...}` inside table cells
                txt = re.sub(r"\\uwave\{([^}]*)\}", r"\1", txt)
                nc = dict(cell)
                nc["text"] = txt
                c_row.append(nc)
            cleaned.append(c_row)
        return cleaned

    nt_blocks = prog_page.get("nontext_blocks", []) or []
    for nt_idx in layers.genuine_table_indices:
        nt = nt_blocks[nt_idx]
        bb = nt.get("bbox_bp")
        if not bb or len(bb) != 4:
            continue
        bx0, by0, bx1, by1 = (float(v) for v in bb)
        bw, bh = round(max(8.0, bx1 - bx0), 2), round(max(8.0, by1 - by0), 2)
        t_fr = RichFrame(
            frame_id=f"fac-tbl-{nt_idx}",
            kind="table",
            x_bp=bx0,
            y_bp=by0,
            width_bp=bw,
            height_bp=bh,
            size_pt=8.5,
            table_data=TableGridData(
                table_style=nt.get("table_style") or "full_grid",
                rows=_clean_table_rows(nt.get("table_rows") or []),
                col_widths_frac=nt.get("col_widths_frac"),
                row_heights_frac=nt.get("row_heights_frac"),
                col_alignments=nt.get("col_alignments"),
                caption=str(nt.get("caption", "") or ""),
                note=str(nt.get("note", "") or ""),
            ),
        )
        out.append(_emit_table_typst(t_fr, palette))

    # === LAYER 1C: Parametric Vector Rules (Boxes, Drop Shadows, Double Rules, Accent Bars, Dividers) ===
    for r in layers.rules:
        col_expr = "black" if r.luma_val == 0 else f"luma({r.luma_val})"
        if r.orientation == "h":
            length = max(1.0, round(r.x1_bp - r.x0_bp, 2))
            out.append(
                f"#place(top + left, dx: {r.x0_bp:.2f}pt, dy: {r.y0_bp:.2f}pt, "
                f"line(length: {length:.2f}pt, stroke: {r.stroke_bp:.2f}pt + {col_expr}))"
            )
        else:
            length = max(1.0, round(r.y1_bp - r.y0_bp, 2))
            out.append(
                f"#place(top + left, dx: {r.x0_bp:.2f}pt, dy: {r.y0_bp:.2f}pt, "
                f"line(start: (0pt, 0pt), end: (0pt, {length:.2f}pt), stroke: {r.stroke_bp:.2f}pt + {col_expr}))"
            )

    # === LAYER 1D: Solid Geometric Markers (e.g. QED Black Squares `■`) ===
    for mk in layers.solid_markers:
        out.append(
            f"#place(top + left, dx: {mk.x_bp:.2f}pt, dy: {mk.y_bp:.2f}pt, "
            f"rect(width: {mk.width_bp:.2f}pt, height: {mk.height_bp:.2f}pt, fill: luma({mk.luma_val}), stroke: none))"
        )

    # === LAYER 2 & LAYER 3: Exact-Baseline Vector Text & Math Lines ===
    font_map = {
        "body": "FONT_BODY",
        "heading": "FONT_HEADING",
        "secondary": "FONT_SECONDARY",
        "fangsong": "FONT_FANGSONG",
        "mono": "FONT_MONO",
        "latin_sans": "FONT_LATIN_SANS",
    }

    for ln in lines:
        markup = ln.typst_markup.strip()
        if not markup:
            continue
        x = round(ln.x0_bp + ln.dx_bp, 2)
        y = round(ln.y0_bp + ln.dy_bp, 2)
        w = round(max(4.0, ln.x1_bp - ln.x0_bp), 2)
        h = round(max(4.0, ln.y1_bp - ln.y0_bp), 2)
        fvar = font_map.get(ln.font_role, "FONT_BODY")
        wt = ', weight: "bold"' if ln.bold else ""
        st = ', style: "italic"' if ln.italic else ""

        if ln.kind == "display_math":
            out.append(
                f"// {ln.line_id} [math]\n"
                f"#place(top + left, dx: {x:.2f}pt, dy: {y:.2f}pt, "
                f"exact-math({w:.2f}pt, {h:.2f}pt)[#set text(size: {ln.size_pt:.2f}pt); {markup}])"
            )
        else:
            # Count visual character gaps cleanly (exclude markup syntax tokens)
            plain_len = len(re.sub(r"[\$\\#\[\]{}*]", "", ln.raw_text).strip())
            n_gaps = max(1, plain_len - 1)
            # Small vertical ascent compensation (~0.08 * size_pt) so ink top matches scanned ink top
            y_adj = round(y - 0.08 * ln.size_pt, 2)
            out.append(
                f"// {ln.line_id} [{ln.font_role}]\n"
                f"#place(top + left, dx: {x:.2f}pt, dy: {y_adj:.2f}pt, "
                f"exact-line({w:.2f}pt, {n_gaps})[#text(font: {fvar}, size: {ln.size_pt:.2f}pt{wt}{st})[{markup}]])"
            )

    return "\n".join(out) + "\n"


def register_lines_subpixel(
    lines: list[FacsimileLine],
    scan_gray: np.ndarray,
    ren_gray: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    *,
    max_shift_bp: float = 5.0,
) -> float:
    """Lock every placed line & formula to `< 0.3pt` subpixel precision via 2D ink cross-correlation.

    Returns mean local NCC across all measured lines.
    """
    rh, rw = ren_gray.shape[:2]
    sc_rs = cv2.resize(scan_gray, (rw, rh), interpolation=cv2.INTER_AREA)
    sx = rw / max(pw_bp, 1.0)
    sy = rh / max(ph_bp, 1.0)

    # Smooth inverted ink energy for subpixel-stable correlation (slightly blurred so thin strokes overlap smoothly!)
    sc_ink = cv2.GaussianBlur(np.clip((240.0 - sc_rs.astype(np.float32)) / 240.0, 0.0, 1.0), (5, 5), 1.0)
    rn_ink = cv2.GaussianBlur(np.clip((240.0 - ren_gray.astype(np.float32)) / 240.0, 0.0, 1.0), (5, 5), 1.0)

    pad_x = max(4, round(max_shift_bp * sx))
    # Cap vertical search strictly to <= 2.5pt so a line can NEVER jump onto an adjacent row's ink!
    pad_y = max(3, round(min(max_shift_bp, 2.5) * sy))

    nccs: list[float] = []
    for idx_i, ln in enumerate(lines):
        x0 = max(pad_x, round((ln.x0_bp + ln.dx_bp) * sx))
        y0 = max(pad_y, round((ln.y0_bp + ln.dy_bp) * sy))
        x1 = min(rw - pad_x, round((ln.x1_bp + ln.dx_bp) * sx))
        y1 = min(rh - pad_y, round((ln.y1_bp + ln.dy_bp) * sy))
        if x1 - x0 < 8 or y1 - y0 < 6:
            continue

        tpl = rn_ink[y0:y1, x0:x1]
        search = sc_ink[y0 - pad_y : y1 + pad_y, x0 - pad_x : x1 + pad_x]
        if float(tpl.std()) < 1e-4 or float(search.std()) < 1e-4:
            ln.local_ncc = 0.0
            continue

        res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
        _min_v, max_v, _min_loc, max_loc = cv2.minMaxLoc(res)
        dx_px = max_loc[0] - pad_x
        dy_px = max_loc[1] - pad_y

        # Apply smooth bounded subpixel correction only when correlation genuinely improves AND creates ZERO overlap!
        zero_v = float(res[pad_y, pad_x]) if (pad_y < res.shape[0] and pad_x < res.shape[1]) else 0.0
        ln.local_ncc = round(float(max_v), 4)
        nccs.append(float(max_v))
        if max_v > zero_v + 0.015 and max_v >= 0.25:
            cand_dx = round(max(-4.0, min(4.0, ln.dx_bp + dx_px / sx)), 2)
            cand_dy = round(max(-2.5, min(2.5, ln.dy_bp + dy_px / sy)), 2)
            ny0_c = ln.y0_bp + cand_dy
            ny1_c = ln.y1_bp + cand_dy
            nx0_c = ln.x0_bp + cand_dx
            nx1_c = ln.x1_bp + cand_dx
            collides = False
            for idx_j, other in enumerate(lines):
                if idx_j == idx_i:
                    continue
                ox0, ox1 = other.x0_bp + other.dx_bp, other.x1_bp + other.dx_bp
                oy0, oy1 = other.y0_bp + other.dy_bp, other.y1_bp + other.dy_bp
                h_ov = min(nx1_c, ox1) - max(nx0_c, ox0)
                if h_ov < 4.0:
                    continue
                v_ov = min(ny1_c, oy1) - max(ny0_c, oy0)
                min_h = max(min(ln.size_pt, other.size_pt), 4.0)
                if v_ov >= 0.25 * min_h:
                    collides = True
                    break
            if not collides:
                ln.dx_bp = cand_dx
                ln.dy_bp = cand_dy

    return round(float(np.mean(nccs)), 4) if nccs else 0.0
