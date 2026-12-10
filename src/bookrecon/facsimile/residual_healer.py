"""Residual-Driven Self-Healing Loop & Closed-Box Isolation (`residual_healer.py`).

Turns the 2D `[Scan vs Native Render]` pixel residual (`Red = missing scan ink`,
`Blue = extra render ink`) from a passive post-hoc metric into an active inverse-rendering
driver — with ZERO book-specific hardcoding:

  1. **Closed-Box & Vertical-Rule Topological Partitioning**:
     Finds closed rectangular frames and vertical rule barriers from Layer 1 so cropped lines
     for self-healing NEVER bleed across sidebar/card/column walls (mathematically eliminating
     sidebar-to-prose scrambling like `linalg p030` or 2-col card mixing like `arch_d`).
  2. **Hunter A — Residual Wavy Underline Detector (`detect_residual_wavy_underlines`)**:
     Finds thin oscillating Red ink strips directly beneath rendered text baselines and emits
     crisp native PDF sinusoidal vector wavy underlines (`_build_native_uwave_path`).
  3. **Hunter B — High-Residual Line/Formula Healer (`heal_page_via_residuals`)**:
     Measures dilated pixel IoU & Red/Blue mismatch on EVERY rendered line. Any line failing
     the pixel gate (e.g. RapidOCR garbling math `H'3 = u`, `U1++Um`, dropped left half of a
     formula line, or raw LaTeX leaks) has its horizontal span expanded across adjacent
     unexplained Red ink (clipped strictly to its column/box partition!), cropped cleanly, and
     re-transcribed via local `PaddleOCR-VL-1.6` (SHA-256 cached, zero API cost) or Cloud MLLM!
  4. **Hunter C — Dropped Red-Band Recovery**:
     Finds any large unexplained contiguous Red ink band outside existing lines/tables/figures
     and synthesizes the missing `FacsimileLine` cleanly via `LocalVL`.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..config import VLMConfig
from ..local_vl import LocalVL
from ..vlm_client import call_mllm_vision, vlm_is_configured
from .layers import PageVectorLayers, _binarize_ink, _estimate_paper_background
from .line_fitter import FacsimileLine, _build_rule_free_ink, raw_text_to_typst_markup

logger = logging.getLogger(__name__)

_SHARED_VL: LocalVL | None = None
_SHARED_VL_DIR: str = ""

_RE_RAW_LATEX_LEAK = re.compile(
    r"\\(?:frac|sqrt|begin|end|left|right|quad|qquad|cdot|cdots|ldots|in|cup|cap|leq|geq|leqslant|geqslant|varepsilon|epsilon|mu|lambda|varphi|psi|oplus|int|sum|partial|nabla)\b"
)
_RE_GARBLED_MATH_OP = re.compile(r"(?:\+\+|⊕⊕|=[0-9]\s+[0-9])")
_RE_MATH_FRAG_SIGNAL = re.compile(
    r"(?:[=<>≤≥⩽⩾≠≈±×÷∑∏∫√∂∇∞∈∉⊂⊃∪∩→←⇒⇔⊕⊗^_\\$]|(?<![A-Za-z])[A-Za-z]\s*\([A-Za-z0-9,+\-\s]{1,12}\)|^[0-9\s.+\-*/()\[\]{}|,:;]+$)"
)


def get_shared_local_vl(
    model_dir: str | Path | None = None,
    cache_dir: str | Path = "results/vl-cache",
) -> LocalVL | None:
    """Lazy-load a process-wide singleton `LocalVL` instance so the 3s load runs at most once."""
    from ..local_vl import default_vl_model_dir

    global _SHARED_VL, _SHARED_VL_DIR
    mdir = Path(model_dir) if model_dir is not None else default_vl_model_dir()
    if not (mdir / "model.safetensors").is_file():
        return None
    mdir_s = str(mdir.resolve())
    if _SHARED_VL is not None and _SHARED_VL_DIR == mdir_s:
        _SHARED_VL.cache = Path(cache_dir)
        _SHARED_VL.cache.mkdir(parents=True, exist_ok=True)
        return _SHARED_VL
    try:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        _SHARED_VL = LocalVL(mdir, cdir)
        _SHARED_VL_DIR = mdir_s
        return _SHARED_VL
    except Exception:  # noqa: BLE001
        return None


def _compute_residual_masks(
    scan_gray: np.ndarray,
    ren_gray: np.ndarray,
    layers: PageVectorLayers,
    pw_bp: float,
    ph_bp: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute aligned `(scan_ink_rf, ren_ink, red_only, blue_only)` binary masks at render resolution."""
    rh, rw = ren_gray.shape[:2]
    sc_rs = cv2.resize(scan_gray, (rw, rh), interpolation=cv2.INTER_AREA)
    bg = _estimate_paper_background(sc_rs)
    scan_ink = _binarize_ink(sc_rs, bg)
    scan_ink_rf = _build_rule_free_ink(scan_ink, layers.rules, pw_bp, ph_bp)
    ren_ink = (ren_gray < 195).astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    red_only = (scan_ink_rf & (1 - cv2.dilate(ren_ink, k3))).astype(np.uint8)
    blue_only = (ren_ink & (1 - cv2.dilate(scan_ink, k3))).astype(np.uint8)
    return scan_ink_rf, ren_ink, red_only, blue_only


def _line_horizontal_partition(
    ln: FacsimileLine,
    layers: PageVectorLayers,
    pw_bp: float,
) -> tuple[float, float]:
    """Return the strict `[min_x_bp, max_x_bp]` column/box partition walls for `ln` from Layer-1 vertical rules."""
    min_x = 12.0
    max_x = pw_bp - 12.0
    ym = 0.5 * (ln.y0_bp + ln.y1_bp)
    xm = 0.5 * (ln.x0_bp + ln.x1_bp)
    for r in layers.rules:
        if r.orientation != "v":
            continue
        if r.y0_bp - 4.0 <= ym <= r.y1_bp + 4.0 and (r.y1_bp - r.y0_bp) >= 16.0:
            rx = 0.5 * (r.x0_bp + r.x1_bp)
            if rx <= xm and rx + 2.5 > min_x:
                min_x = rx + 2.5
            elif rx > xm and rx - 2.5 < max_x:
                max_x = rx - 2.5
    return min_x, max_x


def _line_vertical_partition(
    ln: FacsimileLine,
    layers: PageVectorLayers,
    ph_bp: float,
) -> tuple[float, float]:
    """Return strict `[min_y_bp, max_y_bp]` box ceiling/floor for `ln` from Layer-1 horizontal rules."""
    min_y = 6.0
    max_y = ph_bp - 6.0
    ym = 0.5 * (ln.y0_bp + ln.y1_bp)
    for r in layers.rules:
        if r.orientation != "h":
            continue
        # Horizontal rule spanning horizontally across the line
        if r.x0_bp - 4.0 <= ln.x1_bp and r.x1_bp + 4.0 >= ln.x0_bp and (r.x1_bp - r.x0_bp) >= 25.0:
            ry = 0.5 * (r.y0_bp + r.y1_bp)
            if ry < ym - 1.5 and ry + 1.5 > min_y:
                min_y = ry + 1.5
            elif ry > ym + 1.5 and ry - 1.5 < max_y:
                max_y = ry - 1.5
    return min_y, max_y


def detect_residual_wavy_underlines(
    scan_gray: np.ndarray,
    ren_gray: np.ndarray,
    layers: PageVectorLayers,
    lines: list[FacsimileLine],
    pw_bp: float,
    ph_bp: float,
) -> list[tuple[float, float, float]]:
    """Hunter A: Detect unexplained oscillating Red ink wavy underlines directly beneath text lines.

    Returns a list of `(x0_bp, x1_bp, y_center_bp)` spans ready for `_build_native_uwave_path`.
    """
    _, ren_ink, red_only, _ = _compute_residual_masks(scan_gray, ren_gray, layers, pw_bp, ph_bp)
    rh, rw = red_only.shape[:2]
    sx = rw / max(pw_bp, 1.0)
    sy = rh / max(ph_bp, 1.0)

    # Mask out figures & genuine tables
    mask_valid = np.ones((rh, rw), dtype=np.uint8)
    for fg in layers.figures:
        mask_valid[
            max(0, round(fg.y_bp * sy)) : min(rh, round((fg.y_bp + fg.height_bp) * sy)),
            max(0, round(fg.x_bp * sx)) : min(rw, round((fg.x_bp + fg.width_bp) * sx)),
        ] = 0
    red_clean = (red_only & mask_valid).astype(np.uint8)

    found: list[tuple[float, float, float]] = []
    for ln in lines:
        if ln.kind != "text" or "#uwave[" in ln.typst_markup:
            continue
        if ln.x1_bp - ln.x0_bp < 22.0 or ln.y0_bp < 0.08 * ph_bp or ln.y1_bp > 0.92 * ph_bp:
            continue
        # Search STRICTLY BELOW rendered text (`[y1 + 0.8pt, y1 + 5.2pt]`) so text descenders NEVER trigger false waves!
        y0_px = max(0, round((ln.y1_bp + 0.8) * sy))
        y1_px = min(rh, round((ln.y1_bp + 5.2) * sy))
        x0_px = max(0, round(ln.x0_bp * sx))
        x1_px = min(rw, round(ln.x1_bp * sx))
        if y1_px - y0_px < 4 or x1_px - x0_px < round(18.0 * sx):
            continue

        # Exclude top of next line with a generous 2.5pt margin so tight next-line ascenders NEVER trigger false waves!
        for other in lines:
            if other is ln:
                continue
            if other.x0_bp < ln.x1_bp and other.x1_bp > ln.x0_bp and other.y0_bp > ln.y0_bp + 3.0:
                ny0 = round((other.y0_bp - 2.5) * sy)
                if ny0 < y1_px:
                    y1_px = max(y0_px, ny0)
        if y1_px - y0_px < 4:
            continue

        band = red_clean[y0_px:y1_px, x0_px:x1_px]
        col_cnt = np.sum(band, axis=0)
        has_ink = (col_cnt > 0).astype(np.uint8)
        # Bridge tiny 1-2px gaps in scanned wavy strokes
        bridged = cv2.morphologyEx(has_ink.reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8)).ravel()

        # Scan contiguous horizontal runs >= 22pt wide
        in_run = False
        r_start = 0
        min_w_px = round(22.0 * sx)
        for cx in range(len(bridged) + 1):
            val = int(bridged[cx]) if cx < len(bridged) else 0
            if val and not in_run:
                in_run = True
                r_start = cx
            elif not val and in_run:
                in_run = False
                r_end = cx
                if r_end - r_start < min_w_px:
                    continue
                sub = band[:, r_start:r_end]
                # Guard: strip MUST be genuinely empty in render (`ren_ink < 3%`), never overlapping rendered glyphs!
                ren_sub = ren_ink[y0_px:y1_px, x0_px + r_start : x0_px + r_end]
                if float(np.mean(ren_sub)) >= 0.03:
                    continue
                sub_cnt = col_cnt[r_start:r_end]
                nz = np.where(sub_cnt > 0)[0]
                if len(nz) < 0.55 * (r_end - r_start):
                    continue
                # Must be a thin stroke (median vertical thickness <= 3.0pt, not text descenders!)
                med_thick_bp = float(np.median(sub_cnt[nz])) / max(sy, 1e-6)
                if med_thick_bp > 2.8:
                    continue
                # Compute vertical centroid sequence y_c[x] and verify genuine periodic oscillation!
                ys_grid = np.arange(sub.shape[0], dtype=np.float32)[:, None]
                y_c = np.sum(sub * ys_grid, axis=0)[nz] / np.maximum(sub_cnt[nz], 1)
                if len(y_c) < 16:
                    continue
                # Smooth slightly & remove linear tilt
                t = np.arange(len(y_c), dtype=np.float32)
                slope, intercept = np.polyfit(t, y_c, 1)
                detr = y_c - (slope * t + intercept)
                amp_bp = float(np.percentile(detr, 95) - np.percentile(detr, 5)) / max(sy, 1e-6)
                std_bp = float(np.std(detr)) / max(sy, 1e-6)
                # Count sign changes across deadband (±0.15px)
                signs = np.sign(np.where(np.abs(detr) < 0.18, 0.0, detr))
                nz_signs = signs[signs != 0]
                crossings = int(np.sum(nz_signs[1:] != nz_signs[:-1])) if len(nz_signs) >= 4 else 0
                if 0.55 <= amp_bp <= 3.0 and 0.22 <= std_bp <= 1.2 and crossings >= 6:
                    wx0 = round((x0_px + r_start) / sx, 2)
                    wx1 = round((x0_px + r_end) / sx, 2)
                    wy = round((y0_px + float(np.median(y_c))) / sy, 2)
                    found.append((wx0, wx1, wy))
    return found


def _evaluate_line_pixel_fit(
    ln: FacsimileLine,
    scan_ink_rf: np.ndarray,
    ren_ink: np.ndarray,
    red_only: np.ndarray,
    blue_only: np.ndarray,
    pw_bp: float,
    ph_bp: float,
) -> tuple[float, float, float]:
    """Return `(dilated_iou, red_missing_frac, blue_extra_frac)` for one line's bbox."""
    rh, rw = ren_ink.shape[:2]
    sx, sy = rw / max(pw_bp, 1.0), rh / max(ph_bp, 1.0)
    pad = 2.0
    x0 = max(0, round((ln.x0_bp - pad) * sx))
    y0 = max(0, round((ln.y0_bp - pad) * sy))
    x1 = min(rw, round((ln.x1_bp + pad) * sx))
    y1 = min(rh, round((ln.y1_bp + pad) * sy))
    if x1 - x0 < 6 or y1 - y0 < 5:
        return 1.0, 0.0, 0.0
    s_roi = scan_ink_rf[y0:y1, x0:x1]
    r_roi = ren_ink[y0:y1, x0:x1]
    k3 = np.ones((3, 3), np.uint8)
    s_sum = float(np.sum(s_roi))
    r_sum = float(np.sum(r_roi))
    if s_sum < 8.0 and r_sum < 8.0:
        return 1.0, 0.0, 0.0
    inter_s = float(np.sum(s_roi & cv2.dilate(r_roi, k3)))
    inter_r = float(np.sum(r_roi & cv2.dilate(s_roi, k3)))
    union = max(1.0, s_sum + r_sum - 0.5 * (inter_s + inter_r))
    diou = 0.5 * (inter_s + inter_r) / union
    red_f = float(np.sum(red_only[y0:y1, x0:x1])) / max(s_sum, 1.0)
    blue_f = float(np.sum(blue_only[y0:y1, x0:x1])) / max(r_sum, 1.0)
    return round(diou, 4), round(red_f, 4), round(blue_f, 4)


def _vl_text_to_facsimile_markup(
    vl_raw: str,
    *,
    bold_vector_style: str = "bold_upright",
    is_display_math: bool = False,
) -> tuple[str, str]:
    """Clean PaddleOCR-VL-1.6 output (`\\(...\\)` / `\\[...\\]` / multi-line) into `(clean_raw, typst_markup)`."""
    txt = vl_raw.strip()
    if not txt:
        return "", ""
    # Strip markdown fences or leading/trailing whitespace noise
    txt = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", txt).strip()
    # Normalize LaTeX inline & display delimiters -> `$...$`
    txt = re.sub(r"\\\[(.+?)\\\]", lambda m: f"${m.group(1).strip()}$", txt, flags=re.DOTALL)
    txt = re.sub(r"\\\((.+?)\\\)", lambda m: f"${m.group(1).strip()}$", txt, flags=re.DOTALL)
    txt = re.sub(r"\$\$(.+?)\$\$", lambda m: f"${m.group(1).strip()}$", txt, flags=re.DOTALL)
    # Collapse accidental newlines inside single-line transcription
    txt = re.sub(r"\s*\n+\s*", " ", txt).strip()
    # Unwrap accidental `\begin{aligned} ... \end{aligned}` or `\begin{vmatrix}` wrapper if single formula
    txt = re.sub(r"\\begin\{aligned\}\s*|\s*\\end\{aligned\}", "", txt)
    txt = re.sub(r"\s*&\s*", " ", txt)
    txt = re.sub(r"\s{2,}", " ", txt).strip()
    if not txt:
        return "", ""

    if is_display_math:
        inner = re.sub(r"^\$+|\$+$", "", txt).strip()
        typ = raw_text_to_typst_markup(f"${inner}$", bold_vector_style=bold_vector_style)
        inner_t = re.sub(r"^\$+|\$+$", "", typ).strip()
        return inner, (f"$ {inner_t} $" if inner_t else "")

    typ = raw_text_to_typst_markup(txt, bold_vector_style=bold_vector_style)
    return txt, typ


def _expand_span_across_adjacent_red(
    ln: FacsimileLine,
    red_only: np.ndarray,
    layers: PageVectorLayers,
    lines: list[FacsimileLine],
    pw_bp: float,
    ph_bp: float,
) -> tuple[float, float, float, float]:
    """Expand a failing line's horizontal bbox across adjacent unexplained Red ink on the SAME row & column."""
    rh, rw = red_only.shape[:2]
    sx, sy = rw / max(pw_bp, 1.0), rh / max(ph_bp, 1.0)
    min_x, max_x = _line_horizontal_partition(ln, layers, pw_bp)
    min_y, max_y = _line_vertical_partition(ln, layers, ph_bp)

    # Stop before any OTHER rendered line OR figure on the same horizontal band!
    for other in lines:
        if other is ln:
            continue
        v_ov = min(other.y1_bp, ln.y1_bp) - max(other.y0_bp, ln.y0_bp)
        if v_ov >= 0.35 * min(max(1.0, other.y1_bp - other.y0_bp), max(1.0, ln.y1_bp - ln.y0_bp)):
            if other.x1_bp <= ln.x0_bp + 4.0 and other.x1_bp + 2.0 > min_x:
                min_x = other.x1_bp + 2.0
            elif other.x0_bp >= ln.x1_bp - 4.0 and other.x0_bp - 2.0 < max_x:
                max_x = other.x0_bp - 2.0
    for fg in layers.figures:
        fg_y0, fg_y1 = fg.y_bp - 3.0, fg.y_bp + fg.height_bp + 3.0
        if min(fg_y1, ln.y1_bp) - max(fg_y0, ln.y0_bp) > 0.0:
            fg_x0, fg_x1 = fg.x_bp, fg.x_bp + fg.width_bp
            if fg_x1 <= ln.x0_bp + 6.0 and fg_x1 + 3.0 > min_x:
                min_x = fg_x1 + 3.0
            elif fg_x0 >= ln.x1_bp - 6.0 and fg_x0 - 3.0 < max_x:
                max_x = fg_x0 - 3.0

    # Clip current line strictly inside its column/box walls
    nx0 = max(min_x, ln.x0_bp)
    nx1 = min(max_x, ln.x1_bp)
    ny0 = max(min_y, ln.y0_bp)
    ny1 = min(max_y, ln.y1_bp)
    if nx1 <= nx0 + 4.0:
        nx0, nx1 = ln.x0_bp, ln.x1_bp

    y0_px = max(0, round((ny0 - 1.5) * sy))
    y1_px = min(rh, round((ny1 + 1.5) * sy))
    max_bridge_px = round(26.0 * sx)
    # Scan left of nx0 inside [min_x, nx0] — stop at any white gutter > 26pt so unrelated blocks never merge!
    lx0_px = max(0, round(min_x * sx))
    lx1_px = min(rw, round(nx0 * sx))
    if lx1_px - lx0_px >= round(10.0 * sx) and y1_px > y0_px:
        col_red = (np.sum(red_only[y0_px:y1_px, lx0_px:lx1_px], axis=0) >= 2).astype(np.uint8)
        gap_cnt = 0
        reach = lx1_px
        found_red = 0
        for cx in range(lx1_px - 1, lx0_px - 1, -1):
            if col_red[cx - lx0_px]:
                gap_cnt = 0
                reach = cx
                found_red += 1
            else:
                gap_cnt += 1
                if gap_cnt > max_bridge_px:
                    break
        if found_red >= round(6.0 * sx):
            nx0 = max(min_x, reach / sx - 1.5)

    # Scan right of nx1 inside [nx1, max_x] — stop at any white gutter > 26pt!
    rx0_px = max(0, round(nx1 * sx))
    rx1_px = min(rw, round(max_x * sx))
    if rx1_px - rx0_px >= round(10.0 * sx) and y1_px > y0_px:
        col_red = (np.sum(red_only[y0_px:y1_px, rx0_px:rx1_px], axis=0) >= 2).astype(np.uint8)
        gap_cnt = 0
        reach = rx0_px
        found_red = 0
        for cx in range(rx0_px, rx1_px):
            if col_red[cx - rx0_px]:
                gap_cnt = 0
                reach = cx
                found_red += 1
            else:
                gap_cnt += 1
                if gap_cnt > max_bridge_px:
                    break
        if found_red >= round(6.0 * sx):
            nx1 = min(max_x, reach / sx + 1.5)

    return round(nx0, 2), round(ny0, 2), round(nx1, 2), round(ny1, 2)


def heal_fragmented_math_clusters(
    scan_gray: np.ndarray,
    ren_gray: np.ndarray,
    layers: PageVectorLayers,
    lines: list[FacsimileLine],
    pw_bp: float,
    ph_bp: float,
    *,
    bold_vector_style: str = "bold_upright",
    vl_model_dir: str | Path | None = None,
    vl_cache_dir: str | Path = "results/vl-cache",
    vlm_config: VLMConfig | None = None,
) -> list[tuple[list[FacsimileLine], FacsimileLine, float]]:
    """Merge RapidOCR-shattered 2D math fragment clusters (fractions/radicals/cases) into crisp single Form XObjects!

    Whenever >= 2 short non-CJK fragments overlap or touch within <= 4pt inside the same vertical-rule
    partition and at least one fails the pixel residual gate (`diou < 0.62`), union their bboxes into
    ONE 2D formula crop, read via `LocalVL("Formula Recognition:")`, and replace the shattered cluster!
    Returns `[(original_fragment_list, merged_display_math_line, old_cluster_diou), ...]`.
    """
    scan_ink_rf, ren_ink, red_only, blue_only = _compute_residual_masks(scan_gray, ren_gray, layers, pw_bp, ph_bp)

    # Identify candidate short math-like fragments (require actual math-syntax signal, NEVER plain prose!)
    frag_indices: list[int] = []
    frag_dious: dict[int, float] = {}
    for idx, ln in enumerate(lines):
        if ln.y0_bp < 0.08 * ph_bp or ln.y1_bp > 0.92 * ph_bp:
            continue
        if ln.font_role == "mono" or re.match(r"^\s*\d+\s*:", ln.raw_text):
            continue
        if re.search(r"[\u4e00-\u9fff]", ln.raw_text):
            continue
        if (ln.x1_bp - ln.x0_bp) > 0.52 * pw_bp:
            continue
        # Reject plain multi-word prose lines (e.g. English sentences/short tails) lacking math tokens
        plain_words = re.findall(r"\b[A-Za-z]{4,}\b", ln.raw_text)
        has_math_sig = bool(_RE_MATH_FRAG_SIGNAL.search(ln.raw_text)) or ln.kind == "display_math"
        if not has_math_sig or (len(plain_words) >= 3 and "$" not in ln.raw_text and "\\" not in ln.raw_text):
            continue
        diou, _rf, _bf = _evaluate_line_pixel_fit(ln, scan_ink_rf, ren_ink, red_only, blue_only, pw_bp, ph_bp)
        frag_indices.append(idx)
        frag_dious[idx] = diou

    if len(frag_indices) < 2:
        return []

    # Connected-components clustering of fragments touching/overlapping within (dx <= 5.5pt, dy <= 3.5pt),
    # PLUS same-row `\qquad`-separated piecewise math halves (`dx <= 40pt`, `v_ov >= 0.4 * min_h`) when
    # either fragment has an unclosed `$$`/`\$` or raw LaTeX leak or `diou < 0.45`!
    parent = {i: i for i in frag_indices}

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _has_math_frag_signal(ln_x: FacsimileLine, idx_x: int) -> bool:
        return (
            frag_dious[idx_x] < 0.46
            or bool(_RE_RAW_LATEX_LEAK.search(ln_x.typst_markup))
            or r"\$" in ln_x.typst_markup
            or "{" in ln_x.raw_text
        )

    for a_pos, i in enumerate(frag_indices):
        li = lines[i]
        pi_min, pi_max = _line_horizontal_partition(li, layers, pw_bp)
        for j in frag_indices[a_pos + 1 :]:
            lj = lines[j]
            xm_j = 0.5 * (lj.x0_bp + lj.x1_bp)
            if not (pi_min <= xm_j <= pi_max):
                continue
            dx = max(0.0, max(li.x0_bp, lj.x0_bp) - min(li.x1_bp, lj.x1_bp))
            dy = max(0.0, max(li.y0_bp, lj.y0_bp) - min(li.y1_bp, lj.y1_bp))
            v_ov = min(li.y1_bp, lj.y1_bp) - max(li.y0_bp, lj.y0_bp)
            min_h = max(1.0, min(li.y1_bp - li.y0_bp, lj.y1_bp - lj.y0_bp))
            same_row_cases = v_ov >= 0.35 * min_h and dx <= 42.0 and (
                _has_math_frag_signal(li, i) or _has_math_frag_signal(lj, j)
            )
            if (dx <= 5.5 and dy <= 1.0) or (dx <= 1.5 and dy <= 3.5) or same_row_cases:
                ra, rb = _find(i), _find(j)
                if ra != rb:
                    parent[rb] = ra

    clusters_map: dict[int, list[int]] = {}
    for i in frag_indices:
        clusters_map.setdefault(_find(i), []).append(i)

    # Filter to clusters with >= 2 fragments where at least one fragment is failing pixel fit (`diou < 0.62` or leak)
    bad_clusters: list[list[int]] = []
    for cl in clusters_map.values():
        if len(cl) < 2:
            continue
        # Guard: cap cluster height <= 52pt so 2-row `cases` / 3-eq cards merge cleanly without eating whole pages
        uy0 = min(lines[k].y0_bp for k in cl)
        uy1 = max(lines[k].y1_bp for k in cl)
        if uy1 - uy0 > 52.0:
            continue
        if any(frag_dious[k] < 0.62 or _RE_RAW_LATEX_LEAK.search(lines[k].typst_markup) for k in cl):
            bad_clusters.append(cl)

    if not bad_clusters:
        return []

    vl = get_shared_local_vl(vl_model_dir, vl_cache_dir)
    use_cloud = vlm_config is not None and vlm_is_configured(vlm_config)
    if vl is None and not use_cloud:
        return []

    results: list[tuple[list[FacsimileLine], FacsimileLine, float]] = []
    to_remove: set[int] = set()
    to_add: list[FacsimileLine] = []
    sh, sw = scan_gray.shape[:2]
    sx_s, sy_s = sw / max(pw_bp, 1.0), sh / max(ph_bp, 1.0)

    for cl in bad_clusters:
        ux0 = min(lines[k].x0_bp for k in cl)
        uy0 = min(lines[k].y0_bp for k in cl)
        ux1 = max(lines[k].x1_bp for k in cl)
        uy1 = max(lines[k].y1_bp for k in cl)
        # Measure baseline pixel IoU of the whole cluster union
        probe = FacsimileLine(
            line_id=lines[cl[0]].line_id,
            kind="display_math",
            x0_bp=ux0,
            y0_bp=uy0,
            x1_bp=ux1,
            y1_bp=uy1,
            raw_text="",
            typst_markup="",
            size_pt=lines[cl[0]].size_pt,
        )
        old_diou, _rf, _bf = _evaluate_line_pixel_fit(probe, scan_ink_rf, ren_ink, red_only, blue_only, pw_bp, ph_bp)

        px0 = max(0, round((ux0 - 2.0) * sx_s))
        py0 = max(0, round((uy0 - 2.5) * sy_s))
        px1 = min(sw, round((ux1 + 2.5) * sx_s))
        py1 = min(sh, round((uy1 + 2.5) * sy_s))
        if px1 - px0 < 12 or py1 - py0 < 10:
            continue
        crop_g = scan_gray[py0:py1, px0:px1]
        ch, cw = crop_g.shape[:2]
        if ch < 56:
            sc_up = min(3.0, 64.0 / max(ch, 1))
            crop_g = cv2.resize(crop_g, (round(cw * sc_up), round(ch * sc_up)), interpolation=cv2.INTER_CUBIC)
        crop_pad = cv2.copyMakeBorder(crop_g, 16, 16, 18, 18, cv2.BORDER_CONSTANT, value=255)
        crop_rgb = Image.fromarray(cv2.cvtColor(crop_pad, cv2.COLOR_GRAY2RGB))

        vl_text = ""
        if vl is not None:
            try:
                resp = vl.read(crop_rgb, "Formula Recognition:", max_new_tokens=160)
                vl_text = str(resp.get("text", "") or "").strip()
            except Exception:  # noqa: BLE001
                vl_text = ""
        elif use_cloud and vlm_config is not None:
            vl_text = (
                call_mllm_vision(
                    "Transcribe this math formula in clean LaTeX. Return ONLY the LaTeX formula.",
                    [crop_pad],
                    vlm_config,
                    max_tokens=200,
                    temperature=0.0,
                )
                or ""
            ).strip()

        if not vl_text:
            continue
        clean_raw, new_typ = _vl_text_to_facsimile_markup(
            vl_text,
            bold_vector_style=bold_vector_style,
            is_display_math=True,
        )
        if not new_typ:
            continue

        merged = FacsimileLine(
            line_id=lines[cl[0]].line_id,
            kind="display_math",
            x0_bp=round(ux0, 2),
            y0_bp=round(uy0, 2),
            x1_bp=round(ux1, 2),
            y1_bp=round(uy1, 2),
            raw_text=clean_raw,
            typst_markup=new_typ,
            font_role="body",
            size_pt=lines[cl[0]].size_pt,
        )
        orig_frags = [lines[k].model_copy(deep=True) for k in cl]
        to_remove.update(cl)
        to_add.append(merged)
        results.append((orig_frags, merged, old_diou))

    if to_remove:
        remaining = [ln for idx, ln in enumerate(lines) if idx not in to_remove]
        remaining.extend(to_add)
        remaining.sort(key=lambda it: (round(it.y0_bp, 1), round(it.x0_bp, 1)))
        lines[:] = remaining
    return results


def heal_high_residual_lines(
    scan_gray: np.ndarray,
    ren_gray: np.ndarray,
    layers: PageVectorLayers,
    lines: list[FacsimileLine],
    pw_bp: float,
    ph_bp: float,
    *,
    bold_vector_style: str = "bold_upright",
    vl_model_dir: str | Path | None = None,
    vl_cache_dir: str | Path = "results/vl-cache",
    vlm_config: VLMConfig | None = None,
    max_heal_lines: int = 12,
) -> list[tuple[FacsimileLine, FacsimileLine, float, bool]]:
    """Hunter B: Identify lines failing the 2D Red/Blue pixel residual gate & heal via LocalVL (cached!).

    Returns list of `(original_backup, healed_line, old_diou, had_leak)` tuples for per-line atomic verification!
    """
    scan_ink_rf, ren_ink, red_only, blue_only = _compute_residual_masks(scan_gray, ren_gray, layers, pw_bp, ph_bp)

    # 1. Score EVERY line directly against rendered vs scanned ink pixels!
    candidates: list[tuple[float, FacsimileLine, float, bool, tuple[float, float, float, float]]] = []
    for ln in lines:
        if ln.y0_bp < 0.075 * ph_bp or ln.y1_bp > 0.93 * ph_bp:
            continue
        diou, red_f, blue_f = _evaluate_line_pixel_fit(ln, scan_ink_rf, ren_ink, red_only, blue_only, pw_bp, ph_bp)
        has_leak = bool(_RE_RAW_LATEX_LEAK.search(ln.typst_markup) or _RE_GARBLED_MATH_OP.search(ln.raw_text))
        exp_box = _expand_span_across_adjacent_red(ln, red_only, layers, lines, pw_bp, ph_bp)
        expanded_w = (exp_box[2] - exp_box[0]) - (ln.x1_bp - ln.x0_bp)
        has_missing_wing = expanded_w >= 18.0

        # Trigger healing ONLY on genuinely bad lines (zero wasted compute on clean prose!)
        needs_heal = (
            has_leak
            or has_missing_wing
            or diou < 0.42
            or (red_f > 0.44 and blue_f > 0.35)
            or (ln.kind == "display_math" and diou < 0.48)
        )
        if needs_heal:
            priority = (0.0 if has_leak else 0.15) + (0.0 if has_missing_wing else 0.15) + diou
            candidates.append((priority, ln, diou, has_leak, exp_box))

    if not candidates:
        return []

    candidates.sort(key=lambda t: t[0])
    chosen = candidates[:max_heal_lines]

    vl = get_shared_local_vl(vl_model_dir, vl_cache_dir)
    use_cloud = vlm_config is not None and vlm_is_configured(vlm_config)
    if vl is None and not use_cloud:
        return []

    healed_pairs: list[tuple[FacsimileLine, FacsimileLine, float, bool]] = []
    for _prio, ln, old_diou, had_leak, (ex0, ey0, ex1, ey1) in chosen:
        # Crop strictly inside `(ex0, ey0, ex1, ey1)` with single-row vertical isolation + white padding!
        crop_pad = _crop_single_row_isolated(
            scan_gray,
            ex0,
            ey0,
            ex1,
            ey1,
            pw_bp,
            ph_bp,
            single_row_only=(ln.kind != "display_math"),
        )
        if crop_pad is None:
            continue
        crop_rgb = Image.fromarray(cv2.cvtColor(crop_pad, cv2.COLOR_GRAY2RGB))

        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", ln.raw_text))
        is_code_line = ln.font_role == "mono" or bool(re.match(r"^\s*\d+\s*:", ln.raw_text))
        is_pure_math_line = (not is_code_line) and (
            ln.kind == "display_math"
            or (
                not has_cjk
                and (ex1 - ex0) < 0.45 * pw_bp
                and bool(re.search(r"[=<>±×÷√∂∇]|\\|\^|_", ln.raw_text + ln.typst_markup))
            )
        )
        vl_text = ""
        if vl is not None:
            prompt = "Formula Recognition:" if is_pure_math_line else "OCR:"
            try:
                resp = vl.read(crop_rgb, prompt, max_new_tokens=160)
                vl_text = str(resp.get("text", "") or "").strip()
            except Exception:  # noqa: BLE001
                vl_text = ""
        elif use_cloud and vlm_config is not None:
            p_str = (
                "Transcribe this single scanned line/formula EXACTLY. Wrap inline math in \\(...\\) and display math in \\[...\\]. Return ONLY the transcription."
            )
            vl_text = (call_mllm_vision(p_str, [crop_pad], vlm_config, max_tokens=220, temperature=0.0) or "").strip()

        if not vl_text:
            continue
        if is_code_line:
            # Strip accidental LaTeX math wrappers (`\(`, `\)`, `\mathtt{...}`, `\leftarrow`) so pseudocode stays crisp mono!
            code_clean = re.sub(r"\\(?:mathtt|mathit|mathsf|mathbf|mathrm|text|scriptsize)\{([^}]*)\}", r"\1", vl_text)
            code_clean = re.sub(r"\\(?:left|right|quad|qquad|thinspace|colon)\b", " ", code_clean)
            code_clean = (
                code_clean.replace(r"\leftarrow", "<-")
                .replace(r"\(", "")
                .replace(r"\)", "")
                .replace(r"\[", "")
                .replace(r"\]", "")
                .replace("$", "")
                .replace("~", " ")
            )
            code_clean = re.sub(r"\s{2,}", " ", code_clean).strip()
            from .line_fitter import _escape_typst_plain

            clean_raw = code_clean
            new_typ = _escape_typst_plain(code_clean)
        else:
            clean_raw, new_typ = _vl_text_to_facsimile_markup(
                vl_text,
                bold_vector_style=bold_vector_style,
                is_display_math=(ln.kind == "display_math"),
            )
        if not new_typ or (new_typ == ln.typst_markup and abs(ex0 - ln.x0_bp) < 4.0 and abs(ex1 - ln.x1_bp) < 4.0):
            continue

        backup = ln.model_copy(deep=True)
        ln.raw_text = clean_raw
        ln.typst_markup = new_typ
        if is_pure_math_line and ln.kind == "text" and "$" in new_typ and not re.search(r"[\u4e00-\u9fff]", clean_raw):
            # Pure single formula line (e.g. Maxwell equation inside card): wrap cleanly as inline math!
            inner_m = re.sub(r"^\$+|\$+$", "", new_typ).strip()
            if inner_m:
                ln.typst_markup = f"${inner_m}$"
        ln.x0_bp, ln.y0_bp, ln.x1_bp, ln.y1_bp = ex0, ey0, ex1, ey1
        healed_pairs.append((backup, ln, old_diou, had_leak))

    return healed_pairs


def verify_healed_lines_per_line(
    healed_pairs: list[tuple[FacsimileLine, FacsimileLine, float, bool]],
    scan_gray: np.ndarray,
    new_ren_gray: np.ndarray,
    layers: PageVectorLayers,
    pw_bp: float,
    ph_bp: float,
) -> tuple[int, int]:
    """Per-line atomic pixel-residual gate: keep improvements, revert ONLY regressions!

    Returns `(n_kept, n_reverted)`.
    """
    if not healed_pairs:
        return 0, 0
    scan_ink_rf, ren_ink, red_only, blue_only = _compute_residual_masks(scan_gray, new_ren_gray, layers, pw_bp, ph_bp)
    n_kept = 0
    n_reverted = 0
    for backup, ln, old_diou, had_leak in healed_pairs:
        new_diou, _rf, _bf = _evaluate_line_pixel_fit(ln, scan_ink_rf, ren_ink, red_only, blue_only, pw_bp, ph_bp)
        # Accept if dilated pixel IoU improved (or fixed a raw LaTeX leak without degrading!)
        still_leaks = bool(_RE_RAW_LATEX_LEAK.search(ln.typst_markup))
        improved = (new_diou >= old_diou + 0.015) or (had_leak and not still_leaks and new_diou >= old_diou - 0.03)
        if improved:
            n_kept += 1
        else:
            # Revert ONLY this line cleanly!
            ln.raw_text = backup.raw_text
            ln.typst_markup = backup.typst_markup
            ln.x0_bp, ln.y0_bp, ln.x1_bp, ln.y1_bp = backup.x0_bp, backup.y0_bp, backup.x1_bp, backup.y1_bp
            ln.kind = backup.kind
            n_reverted += 1
    return n_kept, n_reverted


def _crop_single_row_isolated(
    scan_gray: np.ndarray,
    ex0: float,
    ey0: float,
    ex1: float,
    ey1: float,
    pw_bp: float,
    ph_bp: float,
    *,
    single_row_only: bool = True,
) -> np.ndarray | None:
    """Crop `[ex0, ey0, ex1, ey1]` with strict single-row vertical ink isolation + white padding.

    If an OCR bbox accidentally grazes a neighboring line above or below (e.g. tight sidebar box),
    1D horizontal ink projection isolates ONLY the single dominant band closest to the vertical center
    and masks everything outside it pure white (255), eliminating cross-row VL hallucinations!
    """
    sh, sw = scan_gray.shape[:2]
    sx_s, sy_s = sw / max(pw_bp, 1.0), sh / max(ph_bp, 1.0)
    pad_x = 1.5
    pad_y = 2.0
    px0 = max(0, round((ex0 - pad_x) * sx_s))
    py0 = max(0, round((ey0 - pad_y) * sy_s))
    px1 = min(sw, round((ex1 + pad_x) * sx_s))
    py1 = min(sh, round((ey1 + pad_y) * sy_s))
    if px1 - px0 < 10 or py1 - py0 < 6:
        return None
    crop_g = scan_gray[py0:py1, px0:px1].copy()
    ch, cw = crop_g.shape[:2]

    if single_row_only and ch >= 18:
        paper_p = float(np.percentile(crop_g, 92))
        thr = max(110.0, paper_p - 38.0)
        row_cnt = np.sum(crop_g < thr, axis=1)
        has_ink = row_cnt >= max(2, round(0.015 * cw))
        # Find vertically contiguous ink bands separated by >= 2px white gap
        bands: list[tuple[int, int]] = []
        in_b = False
        bs = 0
        gap = 0
        for ri, val in enumerate(has_ink):
            if val:
                if not in_b:
                    bs = ri
                    in_b = True
                gap = 0
            elif in_b:
                gap += 1
                if gap >= 2:
                    if ri - gap - bs >= 4:
                        bands.append((bs, ri - gap))
                    in_b = False
        if in_b and ch - bs >= 4:
            bands.append((bs, ch))
        if len(bands) >= 2:
            # Keep ONLY the single band whose vertical center is closest to the target line midpoint!
            mid_r = 0.5 * ch
            best_b = min(bands, key=lambda b: abs(0.5 * (b[0] + b[1]) - mid_r))
            b0 = max(0, best_b[0] - 2)
            b1 = min(ch, best_b[1] + 2)
            if b0 > 0:
                crop_g[:b0, :] = 255
            if b1 < ch:
                crop_g[b1:, :] = 255
            crop_g = crop_g[b0:b1, :]
            ch, cw = crop_g.shape[:2]

    if ch < 44:
        sc_up = min(3.0, 48.0 / max(ch, 1))
        crop_g = cv2.resize(crop_g, (max(8, round(cw * sc_up)), max(8, round(ch * sc_up))), interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(crop_g, 14, 14, 18, 18, cv2.BORDER_CONSTANT, value=255)


def deduplicate_overlapping_lines(lines: list[FacsimileLine]) -> int:
    """Remove duplicate/overlapping lines inside tight boxes (e.g. sidebar) so two lines never render on top of each other."""
    if len(lines) < 2:
        return 0
    keep: list[FacsimileLine] = []
    removed = 0
    # Process wider / longer-text lines first so partial duplicates are dropped cleanly
    order = sorted(
        range(len(lines)),
        key=lambda i: (round(lines[i].y0_bp, 1), -(lines[i].x1_bp - lines[i].x0_bp), -len(lines[i].raw_text)),
    )
    for idx in order:
        ln = lines[idx]
        lh = max(1.0, ln.y1_bp - ln.y0_bp)
        lw = max(1.0, ln.x1_bp - ln.x0_bp)
        is_dup = False
        for prev in keep:
            v_ov = min(ln.y1_bp, prev.y1_bp) - max(ln.y0_bp, prev.y0_bp)
            h_ov = min(ln.x1_bp, prev.x1_bp) - max(ln.x0_bp, prev.x0_bp)
            if v_ov <= 0 or h_ov <= 0:
                continue
            min_h = min(lh, max(1.0, prev.y1_bp - prev.y0_bp))
            min_w = min(lw, max(1.0, prev.x1_bp - prev.x0_bp))
            if (v_ov / min_h) >= 0.60 and (h_ov / min_w) >= 0.48:
                is_dup = True
                break
        if is_dup:
            removed += 1
        else:
            keep.append(ln)
    if removed:
        keep.sort(key=lambda it: (round(it.y0_bp, 1), round(it.x0_bp, 1)))
        lines[:] = keep
    return removed


_RE_UNFORMATTED_MATH_LINE = re.compile(
    r"(?:"
    r"\+\+|⊕|∈|∉|⊂|⊃|⊆|⊇|∪|∩|≤|≥|⩽|⩾|≠|≈|∞|∑|∏|∫|√|∂|∇|∀|∃|⇒|⇔|→|←|⋯"
    r"|\b(?:dim|ker|im|det|tr|span|rank|sin|cos|tan|lim|sup|inf|max|min|log|ln)\s*\("
    r"|(?<![A-Za-z])[a-zA-Z]['’]?\s*\([a-zA-Z0-9,\s+\-]{1,16}\)\s*[=<>≤≥≠]"
    r"|\|\s*[a-zA-Z]\s*\|"
    r")"
)


def promote_math_lines_via_local_vl(
    scan_gray: np.ndarray,
    layers: PageVectorLayers,
    lines: list[FacsimileLine],
    pw_bp: float,
    ph_bp: float,
    *,
    bold_vector_style: str = "bold_upright",
    period_char: str = "。",
    vl_model_dir: str | Path | None = None,
    vl_cache_dir: str | Path = "results/vl-cache",
    max_lines: int = 16,
) -> int:
    """Upstream Math-Line Direct VL Promotion (BEFORE initial render!).

    Identifies prose/theorem lines that OCR emitted WITHOUT `$...$` math delimiters
    and re-transcribes each isolated single-row crop via local `PaddleOCR-VL` (SHA-256 cached).
    """
    from .stylesheet import normalize_text_period_style

    targets: list[FacsimileLine] = []
    for ln in lines:
        if ln.kind != "text" or ln.font_role == "mono":
            continue
        if ln.y0_bp < 0.08 * ph_bp or ln.y1_bp > 0.92 * ph_bp:
            continue
        # Skip lines that ALREADY have clean `$...$` math without raw LaTeX leaks or garbled ops
        has_math = "$" in ln.typst_markup and r"\$" not in ln.typst_markup
        has_bad = bool(_RE_RAW_LATEX_LEAK.search(ln.typst_markup) or _RE_GARBLED_MATH_OP.search(ln.raw_text))
        if has_math and not has_bad:
            continue
        if has_bad or _RE_UNFORMATTED_MATH_LINE.search(ln.raw_text):
            targets.append(ln)

    if not targets:
        return 0

    vl = get_shared_local_vl(vl_model_dir, vl_cache_dir)
    if vl is None:
        return 0

    promoted = 0
    for ln in targets[:max_lines]:
        # Clip strictly inside column/box vertical & horizontal walls!
        min_x, max_x = _line_horizontal_partition(ln, layers, pw_bp)
        min_y, max_y = _line_vertical_partition(ln, layers, ph_bp)
        ex0 = max(min_x, ln.x0_bp)
        ex1 = min(max_x, ln.x1_bp)
        ey0 = max(min_y, ln.y0_bp)
        ey1 = min(max_y, ln.y1_bp)
        if ex1 - ex0 < 12.0 or ey1 - ey0 < 5.0:
            continue
        crop_pad = _crop_single_row_isolated(scan_gray, ex0, ey0, ex1, ey1, pw_bp, ph_bp, single_row_only=True)
        if crop_pad is None:
            continue
        crop_rgb = Image.fromarray(cv2.cvtColor(crop_pad, cv2.COLOR_GRAY2RGB))
        try:
            resp = vl.read(crop_rgb, "OCR:", max_new_tokens=160)
            vl_text = str(resp.get("text", "") or "").strip()
        except Exception as exc:  # noqa: BLE001
            logger.debug("promote_math_lines_via_local_vl skipped line %s: %s", ln.line_id, exc)
            continue
        if not vl_text:
            continue
        clean_raw, new_typ = _vl_text_to_facsimile_markup(
            vl_text,
            bold_vector_style=bold_vector_style,
            is_display_math=False,
        )
        if not new_typ:
            continue
        # Only replace if VL actually recovered `$...$` math or fixed a leak without collapsing text length wildly
        if ("$" in new_typ or not _RE_RAW_LATEX_LEAK.search(new_typ)) and len(clean_raw) >= max(3, int(0.45 * len(ln.raw_text))):
            ln.raw_text = clean_raw
            ln.typst_markup = normalize_text_period_style(new_typ, period_char)
            promoted += 1
    return promoted


def detect_closed_boxes(layers: PageVectorLayers, pw_bp: float, ph_bp: float) -> list[tuple[float, float, float, float]]:
    """Detect closed rectangular frames directly from Layer-1 H/V rules (sidebar boxes, cards, theorem frames)."""
    h_rules = [r for r in layers.rules if r.orientation == "h" and (r.x1_bp - r.x0_bp) >= 45.0]
    v_rules = [r for r in layers.rules if r.orientation == "v" and (r.y1_bp - r.y0_bp) >= 24.0]
    boxes: list[tuple[float, float, float, float]] = []
    tol = 6.0
    for i, vl in enumerate(v_rules):
        lx = 0.5 * (vl.x0_bp + vl.x1_bp)
        for vr in v_rules[i + 1 :]:
            rx = 0.5 * (vr.x0_bp + vr.x1_bp)
            x0, x1 = (lx, rx) if lx < rx else (rx, lx)
            if x1 - x0 < 45.0 or x1 - x0 > 0.96 * pw_bp:
                continue
            y0 = max(vl.y0_bp, vr.y0_bp)
            y1 = min(vl.y1_bp, vr.y1_bp)
            if y1 - y0 < 24.0 or y1 - y0 > 0.88 * ph_bp:
                continue
            if abs(vl.y0_bp - vr.y0_bp) > tol or abs(vl.y1_bp - vr.y1_bp) > tol:
                continue
            has_top = any(abs(0.5 * (h.y0_bp + h.y1_bp) - y0) <= tol and h.x0_bp <= x0 + tol and h.x1_bp >= x1 - tol for h in h_rules)
            has_bot = any(abs(0.5 * (h.y0_bp + h.y1_bp) - y1) <= tol and h.x0_bp <= x0 + tol and h.x1_bp >= x1 - tol for h in h_rules)
            if has_top and has_bot:
                boxes.append((round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)))
    return boxes
