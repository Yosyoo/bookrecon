"""Tier-B Physical Layer 0 & Layer 1 Vector Extractor (`layers.py`).

Pure 2D computer-vision & publishing-physics extraction — ZERO book-specific or layout-specific heuristics:
  - Layer 0 (`ShadedRect`): Detects uniform light-gray/tinted rectangular & rounded-rectangular
    background fills (abstract boxes, shaded definition/tip cards, gray table headers) after
    smooth scanner-illumination normalization and text-ink masking.
  - Layer 1 (`VectorRule`, `SolidMarker`, `FigureLayer`):
      * Subpixel horizontal & vertical vector strokes of exact physical thickness (`0.35pt..5.0pt`):
        automatically reproduces 4-sided boxes, thick drop-shadow edges, left accent bars,
        double rules, flanking header rules, footnote dividers, vertical card dividers, etc.
      * Isolated solid geometric markers (e.g. QED black squares `■`) outside text bboxes.
      * Pre-vectorized pure-vector figure PDFs placed at exact scanned `(x0, y0, w, h)`.
      * Physics-based `is_genuine_grid_table()` discriminator separating real multi-row grid tables
        from bordered formula/callout cards misclassified by layout detectors.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field


class ShadedRect(BaseModel):
    """Layer 0 vector background fill (e.g. shaded card, abstract box, table header tint)."""

    x_bp: float
    y_bp: float
    width_bp: float
    height_bp: float
    luma_val: int = 242  # 0..255 grayscale fill
    radius_bp: float = 0.0


class VectorRule(BaseModel):
    """Layer 1 parametric straight vector stroke (box border, shadow edge, accent bar, divider, rule)."""

    orientation: Literal["h", "v"]
    x0_bp: float
    y0_bp: float
    x1_bp: float
    y1_bp: float
    stroke_bp: float = 0.5
    luma_val: int = 0  # 0=black, >0 for gray border lines


class SolidMarker(BaseModel):
    """Layer 1 small isolated solid geometric square/rect outside text (e.g. QED `■`)."""

    x_bp: float
    y_bp: float
    width_bp: float
    height_bp: float
    luma_val: int = 0


class FigureLayer(BaseModel):
    """Layer 1 figure asset (pure-vector PDF or spec-compliant 300-DPI scalar raster PNG)."""

    x_bp: float
    y_bp: float
    width_bp: float
    height_bp: float
    asset_rel_path: str
    is_raster: bool = False
    color_mode: Literal["vector", "gray", "rgb"] = "vector"
    frame_style: Literal["none", "framed", "full_bleed", "borderless_cutout"] = "none"
    border_stroke_bp: float = 0.0
    effective_dpi: float = 0.0


class PageVectorLayers(BaseModel):
    """All Layer 0 + Layer 1 pure-vector graphical primitives for one scanned page."""

    shaded_rects: list[ShadedRect] = Field(default_factory=list)
    rules: list[VectorRule] = Field(default_factory=list)
    solid_markers: list[SolidMarker] = Field(default_factory=list)
    figures: list[FigureLayer] = Field(default_factory=list)
    genuine_table_indices: list[int] = Field(default_factory=list)
    card_table_indices: list[int] = Field(default_factory=list)


def _estimate_paper_background(scan_gray: np.ndarray) -> np.ndarray:
    """Estimate smooth local paper luminance (eliminates scanner vignette & illumination gradients)."""
    h, w = scan_gray.shape[:2]
    # Downsample -> large morphological closing (removes all text/rules/small boxes) -> smooth blur -> upsample
    ds = 4
    small = cv2.resize(scan_gray, (max(16, w // ds), max(16, h // ds)), interpolation=cv2.INTER_AREA)
    # 95th-percentile-like dilation using a large ellipse covers even wide shaded boxes
    k = max(15, (min(small.shape[:2]) // 6) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_small = cv2.dilate(small, ker)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=max(3.0, k / 6.0))
    return cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)


def _binarize_ink(scan_gray: np.ndarray, bg_est: np.ndarray) -> np.ndarray:
    """Adaptive ink mask relative to local paper background (1 = dark ink, 0 = paper/shading)."""
    diff = np.clip(bg_est.astype(np.int16) - scan_gray.astype(np.int16), 0, 255).astype(np.uint8)
    # Ink is significantly darker than both paper AND light-gray card fills (cards are typically 6-30 gray levels darker)
    return (diff >= 52).astype(np.uint8)


def extract_shaded_rects(
    scan_gray: np.ndarray,
    bg_est: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    figure_bboxes_bp: list[tuple[float, float, float, float]],
) -> list[ShadedRect]:
    """Extract Layer 0 uniform light-gray / tinted rectangular & rounded-rectangular fills."""
    sh, sw = scan_gray.shape[:2]
    sx = sw / max(pw_bp, 1.0)
    sy = sh / max(ph_bp, 1.0)

    diff = bg_est.astype(np.int16) - scan_gray.astype(np.int16)
    # Light-gray shading sits 6..46 gray levels below white paper (above scan noise, below dark text ink!)
    shade_mask = ((diff >= 7) & (diff <= 48)).astype(np.uint8)
    # Also bridge over thin text strokes sitting INSIDE a shaded box so the box becomes one solid connected fill!
    ink_mask = (diff >= 52).astype(np.uint8)
    # Dilate text slightly ONLY where surrounded by shading (closing on shade|ink, then intersect with large solid components)
    k_bridge = max(3, round(10.0 * min(sx, sy))) | 1
    ker_bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (k_bridge, k_bridge))
    # First remove isolated thin dark-ink halos (1-2px gray anti-aliasing fringe around dark letters on white paper!)
    ink_halo = cv2.dilate(ink_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    pure_shade = (shade_mask & (1 - ink_halo)).astype(np.uint8)
    # Open slightly to kill random paper-grain speckles
    pure_shade = cv2.morphologyEx(pure_shade, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    # Close across text lines to unify a shaded card containing text!
    unified = cv2.morphologyEx(pure_shade, cv2.MORPH_CLOSE, ker_bridge)

    # Mask out figure regions so photos/shaded plots don't emit spurious rects
    for fx0, fy0, fx1, fy1 in figure_bboxes_bp:
        unified[max(0, round(fy0 * sy)) : min(sh, round(fy1 * sy)), max(0, round(fx0 * sx)) : min(sw, round(fx1 * sx))] = 0

    n_lbl, _labels, stats, _ = cv2.connectedComponentsWithStats(unified, connectivity=8)
    out: list[ShadedRect] = []
    for i in range(1, n_lbl):
        x, y, w, h, area = (int(stats[i, k]) for k in range(5))
        w_bp = w / sx
        h_bp = h / sy
        # Must be a meaningful card/header fill (not tiny noise or full-page shadow!)
        if w_bp < 35.0 or h_bp < 10.0 or w_bp > 0.94 * pw_bp or h_bp > 0.75 * ph_bp:
            continue
        fill_ratio = area / max(float(w * h), 1.0)
        if fill_ratio < 0.78:
            continue
        # Verify real non-ink shading pixels inside the candidate box have consistent gray shade
        roi_diff = diff[y : y + h, x : x + w]
        roi_pure = pure_shade[y : y + h, x : x + w] > 0
        pure_frac = float(roi_pure.mean())
        if pure_frac < 0.30:
            continue
        shade_vals = scan_gray[y : y + h, x : x + w][roi_pure]
        med_luma = round(float(np.median(shade_vals)))
        std_luma = float(np.std(shade_vals))
        med_drop = float(np.median(roi_diff[roi_pure]))
        if med_drop < 7.0 or std_luma > 14.0 or med_luma > 249:
            continue

        # Estimate rounded corner radius by checking 4 tiny corner patches
        c_sz = max(3, min(14, round(4.5 * min(sx, sy))))
        corners = [
            unified[y : y + c_sz, x : x + c_sz],
            unified[y : y + c_sz, x + w - c_sz : x + w],
            unified[y + h - c_sz : y + h, x : x + c_sz],
            unified[y + h - c_sz : y + h, x + w - c_sz : x + w],
        ]
        corner_empty = float(np.mean([1.0 - c.mean() for c in corners]))
        radius_bp = round(4.5, 1) if corner_empty >= 0.22 else 0.0

        out.append(
            ShadedRect(
                x_bp=round(x / sx, 2),
                y_bp=round(y / sy, 2),
                width_bp=round(w_bp, 2),
                height_bp=round(h_bp, 2),
                luma_val=max(200, min(248, med_luma)),
                radius_bp=radius_bp,
            )
        )
    return out


def is_genuine_grid_table(
    nt_block: dict[str, Any],
    ink_mask: np.ndarray,
    pw_bp: float,
    ph_bp: float,
) -> bool:
    """Universal physics discriminator: real data table vs bordered formula/callout card mislabeled as `table`."""
    rows = nt_block.get("table_rows") or []
    if len(rows) < 2:
        return False
    bb = nt_block.get("bbox_bp")
    if not bb or len(bb) != 4:
        return False
    sh, sw = ink_mask.shape[:2]
    sx = sw / max(pw_bp, 1.0)
    sy = sh / max(ph_bp, 1.0)
    x0 = max(0, round(float(bb[0]) * sx))
    y0 = max(0, round(float(bb[1]) * sy))
    x1 = min(sw, round(float(bb[2]) * sx))
    y1 = min(sh, round(float(bb[3]) * sy))
    if x1 - x0 < 20 or y1 - y0 < 15:
        return False

    roi = ink_mask[y0:y1, x0:x1]
    # Count distinct horizontal rules spanning >= 60% of the box width
    row_dens = roi.mean(axis=1)
    h_rule_rows = np.where(row_dens >= 0.58)[0]
    n_h_rules = 0
    if h_rule_rows.size > 0:
        gaps = np.where(np.diff(h_rule_rows) > max(3, round(3.0 * sy)))[0]
        n_h_rules = len(gaps) + 1

    # Check general mathematical-expression density across non-empty cells
    cells = [str(c.get("text", "")).strip() for r in rows for c in r if str(c.get("text", "")).strip()]
    n_cols = max((len(r) for r in rows), default=0)
    math_cells = sum(
        1
        for txt in cells
        if any(tok in txt for tok in ("\\frac", "\\sqrt", "\\int", "\\sum", "\\partial", "\\nabla", "=", "≤", "≥", "≠", "≈"))
    )
    math_heavy = len(cells) >= 4 and (math_cells / max(len(cells), 1)) >= 0.45

    # Reject boxed 1-2 column equation/reference cards that have outer border rules (<=3) and no per-row gridlines
    if math_heavy and n_cols <= 2 and n_h_rules <= 3 and len(rows) >= 3:
        return False
    # Genuine grid / three-line tables need at least 2 columns or >= 3 spanning horizontal rules
    return n_h_rules >= 3 or n_cols >= 2


def _box_intersects_any(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    bboxes: list[tuple[float, float, float, float]],
    pad: float = 0.0,
) -> bool:
    for bx0, by0, bx1, by1 in bboxes:
        if x1 > bx0 - pad and x0 < bx1 + pad and y1 > by0 - pad and y0 < by1 + pad:
            return True
    return False


def extract_parametric_rules_and_markers(
    scan_gray: np.ndarray,
    bg_est: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    *,
    exclude_bboxes_bp: list[tuple[float, float, float, float]],
    math_bboxes_bp: list[tuple[float, float, float, float]],
    text_bboxes_bp: list[tuple[float, float, float, float]],
) -> tuple[list[VectorRule], list[SolidMarker]]:
    """Extract ALL exact straight H/V vector rules (boxes, shadows, double rules, accent bars) + solid markers (`■`)."""
    sh, sw = scan_gray.shape[:2]
    sx = sw / max(pw_bp, 1.0)
    sy = sh / max(ph_bp, 1.0)

    # Slightly lower threshold than text so thin 0.4pt gray/black rules are captured completely!
    diff = np.clip(bg_est.astype(np.int16) - scan_gray.astype(np.int16), 0, 255).astype(np.uint8)
    ink = (diff >= 36).astype(np.uint8)

    # Mask out genuine tables & vector figures (they render their own rules/graphics cleanly!)
    clean_ink = ink.copy()
    for bx0, by0, bx1, by1 in exclude_bboxes_bp:
        clean_ink[
            max(0, round((by0 - 1.5) * sy)) : min(sh, round((by1 + 1.5) * sy)),
            max(0, round((bx0 - 1.5) * sx)) : min(sw, round((bx1 + 1.5) * sx)),
        ] = 0

    # Also mask out the vertical INTERIOR of text lines (inset by 1.8pt top/bottom) so horizontal strokes
    # inside bold Chinese characters NEVER falsely trigger strikethrough rules, while box borders right
    # above/below text remain 100% intact!
    rule_ink = clean_ink.copy()
    for tx0, ty0, tx1, ty1 in text_bboxes_bp:
        th = ty1 - ty0
        if th >= 5.0:
            iy0 = max(0, round((ty0 + 1.6) * sy))
            iy1 = min(sh, round((ty1 - 1.6) * sy))
            ix0 = max(0, round((tx0 + 1.0) * sx))
            ix1 = min(sw, round((tx1 - 1.0) * sx))
            if iy1 > iy0 and ix1 > ix0:
                rule_ink[iy0:iy1, ix0:ix1] = 0

    rules: list[VectorRule] = []

    # 1. Horizontal rules (length >= 16pt in header/footer bands, >= 22pt in body)
    h_len = max(14, round(16.0 * sx))
    h_ker = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    h_mask = cv2.morphologyEx(rule_ink, cv2.MORPH_OPEN, h_ker)
    # Close tiny 1-2px scanner breaks along a horizontal rule
    h_mask = cv2.morphologyEx(h_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    n_h, _lbl_h, st_h, _ = cv2.connectedComponentsWithStats(h_mask, connectivity=8)
    for i in range(1, n_h):
        x, y, w, h, _area = (int(st_h[i, k]) for k in range(5))
        w_bp = w / sx
        h_bp = h / sy
        yc_bp = (y + 0.5 * h) / sy
        in_hf_band = (yc_bp < 0.12 * ph_bp) or (yc_bp > 0.88 * ph_bp)
        min_w = 15.0 if in_hf_band else 22.0
        if w_bp < min_w or h_bp > 5.5:
            continue
        x0_bp, x1_bp = x / sx, (x + w) / sx
        # Skip short fraction bars inside display/inline math bboxes!
        if w_bp < 70.0 and _box_intersects_any(x0_bp, yc_bp - 1.0, x1_bp, yc_bp + 1.0, math_bboxes_bp, pad=1.0):
            continue
        # Measure median perpendicular ink thickness cleanly
        col_heights = (h_mask[y : y + h, x : x + w] > 0).sum(axis=0)
        nz = col_heights[col_heights > 0]
        stroke_bp = float(np.median(nz)) / sy if nz.size else h_bp
        stroke_bp = round(max(0.35, min(4.5, stroke_bp)), 2)
        # Measure stroke luma (supports gray borders as well as black!)
        pix = scan_gray[y : y + h, x : x + w][h_mask[y : y + h, x : x + w] > 0]
        luma = round(float(np.percentile(pix, 25))) if pix.size else 0
        luma = 0 if luma < 75 else min(180, luma)
        rules.append(
            VectorRule(
                orientation="h",
                x0_bp=round(x0_bp, 2),
                y0_bp=round(yc_bp, 2),
                x1_bp=round(x1_bp, 2),
                y1_bp=round(yc_bp, 2),
                stroke_bp=stroke_bp,
                luma_val=luma,
            )
        )

    # 2. Vertical rules (length >= 16pt — use `clean_ink`, NOT `rule_ink`, so scrambled OCR text boxes
    #    crossing a sidebar/box wall NEVER erase the vertical wall before barrier splitting!)
    v_len = max(14, round(16.0 * sy))
    v_ker = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    v_mask = cv2.morphologyEx(clean_ink, cv2.MORPH_OPEN, v_ker)
    v_mask = cv2.morphologyEx(v_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    n_v, _lbl_v, st_v, _ = cv2.connectedComponentsWithStats(v_mask, connectivity=8)
    for i in range(1, n_v):
        x, y, w, h, _area = (int(st_v[i, k]) for k in range(5))
        w_bp = w / sx
        h_bp = h / sy
        if h_bp < 16.0 or w_bp > 6.5:
            continue
        xc_bp = (x + 0.5 * w) / sx
        y0_bp, y1_bp = y / sy, (y + h) / sy
        # Skip tall matrix parentheses / piecewise braces inside math bboxes!
        if h_bp < 85.0 and _box_intersects_any(xc_bp - 1.5, y0_bp, xc_bp + 1.5, y1_bp, math_bboxes_bp, pad=1.0):
            continue
        # Verify vertical rule is NOT just a column of aligned text strokes (vertical strokes inside text have fill < 0.72)
        row_widths = (v_mask[y : y + h, x : x + w] > 0).sum(axis=1)
        nz = row_widths[row_widths > 0]
        if nz.size < 0.85 * h:
            continue
        stroke_bp = float(np.median(nz)) / sx if nz.size else w_bp
        stroke_bp = round(max(0.35, min(5.0, stroke_bp)), 2)
        pix = scan_gray[y : y + h, x : x + w][v_mask[y : y + h, x : x + w] > 0]
        luma = round(float(np.percentile(pix, 25))) if pix.size else 0
        luma = 0 if luma < 75 else min(180, luma)
        rules.append(
            VectorRule(
                orientation="v",
                x0_bp=round(xc_bp, 2),
                y0_bp=round(y0_bp, 2),
                x1_bp=round(xc_bp, 2),
                y1_bp=round(y1_bp, 2),
                stroke_bp=stroke_bp,
                luma_val=luma,
            )
        )

    # 3. Isolated small solid geometric squares/markers outside ALL text & math bboxes (e.g. QED black squares `■`!)
    rem_ink = (diff >= 65).astype(np.uint8)
    rem_ink[h_mask > 0] = 0
    rem_ink[v_mask > 0] = 0
    for bx0, by0, bx1, by1 in exclude_bboxes_bp + text_bboxes_bp + math_bboxes_bp:
        rem_ink[
            max(0, round((by0 - 1.5) * sy)) : min(sh, round((by1 + 1.5) * sy)),
            max(0, round((bx0 - 1.5) * sx)) : min(sw, round((bx1 + 1.5) * sx)),
        ] = 0

    markers: list[SolidMarker] = []
    n_m, _lbl_m, st_m, _ = cv2.connectedComponentsWithStats(rem_ink, connectivity=8)
    for i in range(1, n_m):
        x, y, w, h, area = (int(st_m[i, k]) for k in range(5))
        w_bp, h_bp = w / sx, h / sy
        # Solid square/marker: 2.8..7.5pt wide/tall, aspect ratio near 1, high fill > 0.78
        if not (2.8 <= w_bp <= 7.5 and 2.8 <= h_bp <= 7.5):
            continue
        aspect = max(w_bp, h_bp) / max(min(w_bp, h_bp), 0.1)
        fill = area / max(float(w * h), 1.0)
        if aspect <= 1.30 and fill >= 0.84:
            markers.append(
                SolidMarker(
                    x_bp=round(x / sx, 2),
                    y_bp=round(y / sy, 2),
                    width_bp=round(w_bp, 2),
                    height_bp=round(h_bp, 2),
                    luma_val=0,
                )
            )

    return rules, markers


def extract_page_vector_layers(
    prog_page: dict[str, Any],
    scan_gray: np.ndarray,
    asset_staging_dir: Path,
) -> PageVectorLayers:
    """Extract complete Layer 0 (shaded fills) + Layer 1 (parametric rules, solid markers, vector figures)."""
    pw = float(prog_page.get("width_bp", 420.0))
    ph = float(prog_page.get("height_bp", 595.0))
    bg_est = _estimate_paper_background(scan_gray)
    ink = _binarize_ink(scan_gray, bg_est)

    asset_staging_dir.mkdir(parents=True, exist_ok=True)
    nt_blocks = prog_page.get("nontext_blocks", []) or []

    figures: list[FigureLayer] = []
    figure_bboxes: list[tuple[float, float, float, float]] = []
    genuine_table_indices: list[int] = []
    card_table_indices: list[int] = []
    genuine_table_bboxes: list[tuple[float, float, float, float]] = []

    for idx, nt in enumerate(nt_blocks):
        bb = nt.get("bbox_bp")
        if not bb or len(bb) != 4:
            continue
        bx0, by0, bx1, by1 = (float(v) for v in bb)
        bw, bh = max(8.0, bx1 - bx0), max(8.0, by1 - by0)
        if nt.get("kind") == "table":
            if is_genuine_grid_table(nt, ink, pw, ph):
                genuine_table_indices.append(idx)
                genuine_table_bboxes.append((bx0, by0, bx1, by1))
            else:
                # Bordered non-grid card (e.g. formula reference card): Layer 1 draws its exact borders!
                card_table_indices.append(idx)
        else:
            ap = str(nt.get("asset_path", "")).strip()
            if ap and Path(ap).is_file():
                dst = asset_staging_dir / Path(ap).name
                if dst.resolve() != Path(ap).resolve():
                    shutil.copy2(ap, dst)
                is_raster = (nt.get("kind") == "photo") or (Path(ap).suffix.lower() in {".png", ".jpg", ".jpeg"})
                figures.append(
                    FigureLayer(
                        x_bp=round(bx0, 2),
                        y_bp=round(by0, 2),
                        width_bp=round(bw, 2),
                        height_bp=round(bh, 2),
                        asset_rel_path=f"assets/{Path(ap).name}",
                        is_raster=is_raster,
                        color_mode=nt.get("color_mode") or ("gray" if is_raster else "vector"),
                        frame_style=nt.get("frame_style") or "none",
                        border_stroke_bp=float(nt.get("border_stroke_bp") or 0.0),
                        effective_dpi=float(nt.get("effective_dpi") or 0.0),
                    )
                )
                figure_bboxes.append((bx0, by0, bx1, by1))

    # Collect text & math bboxes for rule/marker disambiguation
    text_bboxes: list[tuple[float, float, float, float]] = []
    math_bboxes: list[tuple[float, float, float, float]] = []
    for ln in prog_page.get("lines", []) or []:
        sb = ln.get("source_bbox_bp")
        if not sb or len(sb) != 4:
            continue
        box = (float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3]))
        if ln.get("is_formula") or ("$" in str(ln.get("text", ""))):
            math_bboxes.append(box)
        text_bboxes.append(box)

    card_bboxes = [
        tuple(float(v) for v in nt_blocks[idx]["bbox_bp"])
        for idx in card_table_indices
        if nt_blocks[idx].get("bbox_bp")
    ]
    shaded = extract_shaded_rects(scan_gray, bg_est, pw, ph, figure_bboxes)
    rules, markers = extract_parametric_rules_and_markers(
        scan_gray,
        bg_est,
        pw,
        ph,
        exclude_bboxes_bp=figure_bboxes + genuine_table_bboxes,
        math_bboxes_bp=math_bboxes,
        text_bboxes_bp=text_bboxes,
    )
    # Remove any false solid markers inside bordered card regions (their text hasn't been OCR'd yet!)
    if card_bboxes:
        markers = [
            mk
            for mk in markers
            if not _box_intersects_any(mk.x_bp, mk.y_bp, mk.x_bp + mk.width_bp, mk.y_bp + mk.height_bp, card_bboxes)
        ]

    return PageVectorLayers(
        shaded_rects=shaded,
        rules=rules,
        solid_markers=markers,
        figures=figures,
        genuine_table_indices=genuine_table_indices,
        card_table_indices=card_table_indices,
    )
