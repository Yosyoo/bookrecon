"""Universal page-level non-text region detection and classification (tables, vector diagrams, photos).

Runs BEFORE prose line assembly so table cells, coordinate axes, and diagram labels never pollute
body paragraphs. Zero book-specific hardcoding: relies purely on morphological rule geometry,
connected-component scale separation, and continuous-tone vs bimodal ink physics.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel

from .layout import DocLayoutBox, doclayout_available, run_doclayout


class NonTextRegion(BaseModel):
    """Detected non-text (or standalone multi-line formula) region on a deskewed page."""

    region_index: int
    kind: Literal["table", "vector_diagram", "photo", "display_formula"]
    bbox_px: tuple[float, float, float, float]
    table_style: Literal["full_grid", "open_sides", "booktabs"] | None = None
    n_horiz_rules: int = 0
    n_vert_rules: int = 0
    ink_fill: float = 0.0
    midtone_ratio: float = 0.0
    has_color: bool = False
    is_halftone: bool = False
    halftone_dot_density: float = 0.0
    confidence: float = 1.0
    source: Literal["pp_doclayout_v3", "morphology"] = "morphology"


def _merge_boxes_within(
    boxes: list[tuple[float, float, float, float]],
    gap_x: float,
    gap_y: float,
) -> list[tuple[float, float, float, float]]:
    """Iteratively merge bounding boxes separated by at most (gap_x, gap_y)."""
    cur = list(boxes)
    changed = True
    while changed:
        changed = False
        nxt: list[tuple[float, float, float, float]] = []
        used = [False] * len(cur)
        for i in range(len(cur)):
            if used[i]:
                continue
            x0, y0, x1, y1 = cur[i]
            used[i] = True
            for j in range(i + 1, len(cur)):
                if used[j]:
                    continue
                bx0, by0, bx1, by1 = cur[j]
                if (
                    x0 - gap_x <= bx1
                    and bx0 <= x1 + gap_x
                    and y0 - gap_y <= by1
                    and by0 <= y1 + gap_y
                ):
                    x0 = min(x0, bx0)
                    y0 = min(y0, by0)
                    x1 = max(x1, bx1)
                    y1 = max(y1, by1)
                    used[j] = True
                    changed = True
            nxt.append((x0, y0, x1, y1))
        cur = nxt
    return cur


def _classify_table_style(
    bw: np.ndarray,
    bbox: tuple[float, float, float, float],
    body_pitch_px: float,
) -> tuple[Literal["full_grid", "open_sides", "booktabs"], int]:
    """Introspect whether a detected table is full-grid, open-sides, or pure booktabs (three-line)."""
    h, w = bw.shape
    x0 = max(0, int(bbox[0]) - 2)
    y0 = max(0, int(bbox[1]) - 2)
    x1 = min(w, int(bbox[2]) + 2)
    y1 = min(h, int(bbox[3]) + 2)
    roi = bw[y0:y1, x0:x1]
    rh, rw = roi.shape
    if rh < 20 or rw < 40:
        return "booktabs", 0

    # Bridge 1-2px scan dropout / mild 0.4deg tilt on tall full-page tables, and cap kernel
    # height at 140px so a 1200px table border never breaks on a single noisy scan row!
    roi_bridge = cv2.dilate(roi, np.ones((3, 3), np.uint8))
    k_v = min(140, max(24, round(0.30 * rh)))
    vert = cv2.morphologyEx(roi_bridge, cv2.MORPH_OPEN, np.ones((k_v, 1), np.uint8))
    n_v, _lbl, st_v, _ = cv2.connectedComponentsWithStats(vert, connectivity=8)

    v_xs: list[float] = []
    max_vw = max(14, round(0.45 * body_pitch_px))
    for i in range(1, n_v):
        vx, _vy, vw, vh, _area = st_v[i]
        if vh >= k_v and vw <= max_vw:
            v_xs.append(float(vx + 0.5 * vw))

    if not v_xs:
        return "booktabs", 0

    edge_tol = max(16.0, 0.55 * body_pitch_px)
    has_left = any(x <= edge_tol for x in v_xs)
    has_right = any(x >= rw - edge_tol for x in v_xs)
    if has_left and has_right:
        return "full_grid", len(v_xs)
    return "open_sides", len(v_xs)


def _classify_graphic_kind(
    work_gray: np.ndarray,
    bw: np.ndarray,
    bbox: tuple[float, float, float, float],
    *,
    work_rgb: np.ndarray | None = None,
    px_per_pt: float = 2.0,
) -> tuple[Literal["vector_diagram", "photo"], float, float, bool, bool, float]:
    """Physics-based vectorizability gate: clean bimodal line-art vs non-vectorizable scalar figure.

    Returns `(kind, ink_fill, midtone_ratio, has_color, is_halftone, halftone_dot_density)`.
    Routes to `"photo"` (publishing-grade raster restoration) whenever ANY of 3 non-vectorizable
    physical conditions hold:
      1. Genuine non-paper chroma (color photo, heatmap, watercolor, tinted illustration);
      2. Continuous-tone midtone shading or heavy photographic ink fill;
      3. High-frequency AM/FM halftone screening or fine stipple engraving (where polygon tracing
         would shatter into thousands of jagged micro-contours).
    """
    h, w = work_gray.shape
    x0, y0 = max(0, int(bbox[0])), max(0, int(bbox[1]))
    x1, y1 = min(w, int(bbox[2])), min(h, int(bbox[3]))
    g_roi = work_gray[y0:y1, x0:x1]
    b_roi = bw[y0:y1, x0:x1]
    if g_roi.size == 0:
        return "vector_diagram", 0.0, 0.0, False, False, 0.0

    ink_fill = float(np.mean(b_roi > 0))
    has_color = False
    if work_rgb is not None and work_rgb.shape[:2] == work_gray.shape[:2]:
        rgb_roi = work_rgb[y0:y1, x0:x1].astype(np.float32)
        # White-balance against page paper RGB so aged yellow paper NEVER triggers false chroma!
        paper_rgb = np.array(
            [max(80.0, float(np.percentile(work_rgb[:, :, c], 95))) for c in range(3)],
            dtype=np.float32,
        )
        wb = np.clip(rgb_roi * (255.0 / paper_rgb.reshape(1, 1, 3)), 0.0, 255.0)
        chroma = wb.max(axis=2) - wb.min(axis=2)
        luma_wb = 0.299 * wb[:, :, 0] + 0.587 * wb[:, :, 1] + 0.114 * wb[:, :, 2]
        color_frac = float(np.mean((chroma >= 30.0) & (luma_wb < 238.0)))
        has_color = color_frac >= 0.020

    # Halftone / stipple screening dot-density check on binary ink mask (DPI-normalized to physical pt^2)
    scale_ratio = max(0.35, min(4.0, float(px_per_pt) / 2.0))
    dot_area_min = max(1, round(2.0 * (scale_ratio**2)))
    dot_area_max = max(8, round(42.0 * (scale_ratio**2)))
    dot_max_dim = max(4, round(10.0 * scale_ratio))
    n_cc, _lbl_c, st_c, _ = cv2.connectedComponentsWithStats(b_roi, connectivity=8)
    small_dots = 0
    for cid in range(1, n_cc):
        area_c = int(st_c[cid, cv2.CC_STAT_AREA])
        cw_c = int(st_c[cid, cv2.CC_STAT_WIDTH])
        ch_c = int(st_c[cid, cv2.CC_STAT_HEIGHT])
        if dot_area_min <= area_c <= dot_area_max and max(cw_c, ch_c) <= dot_max_dim:
            asp = max(cw_c, ch_c) / max(min(cw_c, ch_c), 1)
            if asp <= 3.5:
                small_dots += 1
    area_kpix = max(float(g_roi.size) / (1000.0 * (scale_ratio**2)), 1.0)
    dot_density = small_dots / area_kpix
    is_halftone = small_dots >= 120 and dot_density >= 1.8 and ink_fill >= 0.10

    # Continuous-tone midtone check (erode physical ~1.5pt anti-aliasing edges first)
    k_er_sz = max(3, round(3.0 * scale_ratio))
    if k_er_sz % 2 == 0:
        k_er_sz += 1
    eroded = cv2.erode(b_roi, np.ones((k_er_sz, k_er_sz), np.uint8))
    min_eroded_px = max(20, round(80.0 * (scale_ratio**2)))
    midtone_ratio = 0.0
    if int(np.sum(eroded > 0)) >= min_eroded_px:
        paper = float(np.percentile(work_gray, 95))
        ink = float(np.percentile(g_roi[eroded > 0], 5))
        span = max(paper - ink, 30.0)
        norm_vals = (paper - g_roi[eroded > 0].astype(np.float32)) / span
        midtone_ratio = float(np.mean((norm_vals >= 0.18) & (norm_vals <= 0.78)))

    is_photo = (
        has_color
        or is_halftone
        or (midtone_ratio >= 0.22 and ink_fill >= 0.14)
        or ink_fill >= 0.42
    )
    return (
        ("photo" if is_photo else "vector_diagram"),
        round(ink_fill, 4),
        round(midtone_ratio, 4),
        has_color,
        is_halftone,
        round(dot_density, 3),
    )


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(area_a + area_b - inter, 1.0)


def detect_page_layout_and_nontext(
    work_gray: np.ndarray,
    body_pitch_px: float,
    *,
    margin_left_px: float | None = None,
    margin_right_px: float | None = None,
    use_doclayout: bool = True,
    work_rgb: np.ndarray | None = None,
) -> tuple[list[NonTextRegion], list[DocLayoutBox]]:
    """Run PP-DocLayoutV3 once per page, returning `(nontext_regions, all_doclayout_boxes)`."""
    dl_boxes: list[DocLayoutBox] = []
    if use_doclayout and doclayout_available():
        dl_boxes = run_doclayout(work_gray, min_score=0.45)

    regions = detect_nontext_regions(
        work_gray,
        body_pitch_px=body_pitch_px,
        margin_left_px=margin_left_px,
        margin_right_px=margin_right_px,
        use_doclayout=use_doclayout,
        precomputed_doclayout=dl_boxes if dl_boxes else None,
        work_rgb=work_rgb,
    )
    return regions, dl_boxes


def detect_nontext_regions(
    work_gray: np.ndarray,
    body_pitch_px: float,
    *,
    margin_left_px: float | None = None,
    margin_right_px: float | None = None,
    use_doclayout: bool = True,
    precomputed_doclayout: list[DocLayoutBox] | None = None,
    work_rgb: np.ndarray | None = None,
) -> list[NonTextRegion]:
    """Detect all tables, vector diagrams, photos, and display formulas on a deskewed grayscale page.

    Uses Paddle's flagship PP-DocLayoutV3 ONNX model by default for maximum cross-book generalization
    (handling borderless tables, photographs, charts, and multi-line piecewise display formulas),
    with automatic morphological fallback when `use_doclayout=False` or rapid-layout is unavailable.
    """
    h, w = work_gray.shape
    roi_band = work_gray[int(0.08 * h) : int(0.92 * h), int(0.05 * w) : int(0.95 * w)]
    otsu_t, _ = cv2.threshold(roi_band, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    bw = (work_gray <= otsu_t).astype(np.uint8) * 255
    bw[: int(0.08 * h), :] = 0
    bw[int(0.92 * h) :, :] = 0
    bw[:, : int(0.04 * w)] = 0
    bw[:, int(0.96 * w) :] = 0

    # Primary path: Paddle PP-DocLayoutV3 (0.27s/page, generalized across arbitrary book layouts)
    if use_doclayout and (precomputed_doclayout is not None or doclayout_available()):
        dl_boxes = (
            precomputed_doclayout
            if precomputed_doclayout is not None
            else run_doclayout(work_gray, min_score=0.45)
        )
        if dl_boxes:
            dl_regions: list[NonTextRegion] = []
            for db in sorted(dl_boxes, key=lambda x: -x.score):
                lbl = db.label
                if lbl == "table" and db.score >= 0.50:
                    if any(r.kind == "table" and _box_iou(r.bbox_px, db.bbox_px) > 0.5 for r in dl_regions):
                        continue
                    t_style, n_vr = _classify_table_style(bw, db.bbox_px, body_pitch_px)
                    dl_regions.append(
                        NonTextRegion(
                            region_index=len(dl_regions),
                            kind="table",
                            bbox_px=db.bbox_px,
                            table_style=t_style,
                            n_vert_rules=n_vr,
                            confidence=db.score,
                            source="pp_doclayout_v3",
                        )
                    )
                elif lbl in {"image", "chart"} and db.score >= 0.45:
                    if any(
                        r.kind in {"vector_diagram", "photo"} and _box_iou(r.bbox_px, db.bbox_px) > 0.5
                        for r in dl_regions
                    ):
                        continue
                    g_kind, fill, mid, has_col, is_ht, dot_d = _classify_graphic_kind(
                        work_gray,
                        bw,
                        db.bbox_px,
                        work_rgb=work_rgb,
                        px_per_pt=max(0.8, min(5.0, float(body_pitch_px) / 14.0)) if body_pitch_px > 0 else 2.0,
                    )
                    dl_regions.append(
                        NonTextRegion(
                            region_index=len(dl_regions),
                            kind=g_kind,
                            bbox_px=db.bbox_px,
                            ink_fill=fill,
                            midtone_ratio=mid,
                            has_color=has_col,
                            is_halftone=is_ht,
                            halftone_dot_density=dot_d,
                            confidence=db.score,
                            source="pp_doclayout_v3",
                        )
                    )
                elif lbl == "display_formula" and db.score >= 0.55:
                    if any(
                        r.kind == "display_formula" and _box_iou(r.bbox_px, db.bbox_px) > 0.5
                        for r in dl_regions
                    ):
                        continue
                    dl_regions.append(
                        NonTextRegion(
                            region_index=len(dl_regions),
                            kind="display_formula",
                            bbox_px=db.bbox_px,
                            confidence=db.score,
                            source="pp_doclayout_v3",
                        )
                    )

            dl_regions.sort(key=lambda r: (r.bbox_px[1], r.bbox_px[0]))
            for idx, r in enumerate(dl_regions):
                r.region_index = idx
            return dl_regions

    # Fallback path: zero-dependency morphological rule + connected-component detector
    text_w = (
        (margin_right_px - margin_left_px)
        if (margin_left_px is not None and margin_right_px is not None)
        else 0.76 * w
    )

    regions: list[NonTextRegion] = []

    # ------------------------------------------------------------------
    # 1. Table Detection (aligned horizontal rule stacks inside body zone)
    # ------------------------------------------------------------------
    min_tbl_w = max(120, round(0.45 * text_w))
    max_rule_h = max(12, round(0.32 * body_pitch_px))
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, min_tbl_w), np.uint8))
    n_hr, _lh, st_h, _ = cv2.connectedComponentsWithStats(horiz, connectivity=8)

    h_rules: list[tuple[float, float, float, float]] = []
    for i in range(1, n_hr):
        x, y, rw, rh, area = st_h[i]
        # Stay inside main body vertical zone (skip header rule at top < 12% and bottom > 90%)
        if (
            rw >= min_tbl_w
            and rh <= max_rule_h
            and area >= 0.45 * rw
            and 0.12 * h <= y <= 0.89 * h
        ):
            h_rules.append((float(x), float(y), float(x + rw), float(y + rh)))
    h_rules.sort(key=lambda r: r[1])

    # Group consecutive horizontal rules belonging to the same table
    tbl_clusters: list[list[tuple[float, float, float, float]]] = []
    max_row_gap = max(120.0, 7.2 * body_pitch_px)
    for r in h_rules:
        placed = False
        for cl in tbl_clusters:
            last = cl[-1]
            h_ov = min(r[2], last[2]) - max(r[0], last[0])
            min_w = min(r[2] - r[0], last[2] - last[0])
            if h_ov >= 0.72 * min_w and 0.4 * body_pitch_px <= (r[1] - last[3]) <= max_row_gap:
                cl.append(r)
                placed = True
                break
        if not placed:
            tbl_clusters.append([r])

    occupied_mask = np.zeros_like(bw)
    for cl in tbl_clusters:
        if len(cl) < 3:
            continue
        tx0 = min(r[0] for r in cl)
        ty0 = min(r[1] for r in cl)
        tx1 = max(r[2] for r in cl)
        ty1 = max(r[3] for r in cl)
        if (ty1 - ty0) < 2.2 * body_pitch_px:
            continue
        t_style, n_vr = _classify_table_style(bw, (tx0, ty0, tx1, ty1), body_pitch_px)
        regions.append(
            NonTextRegion(
                region_index=len(regions),
                kind="table",
                bbox_px=(round(tx0, 1), round(ty0, 1), round(tx1, 1), round(ty1, 1)),
                table_style=t_style,
                n_horiz_rules=len(cl),
                n_vert_rules=n_vr,
            )
        )
        pad = round(0.4 * body_pitch_px)
        occupied_mask[
            max(0, int(ty0) - pad) : min(h, int(ty1) + pad),
            max(0, int(tx0) - pad) : min(w, int(tx1) + pad),
        ] = 255

    # ------------------------------------------------------------------
    # 2. Vector Diagram / Photo Detection (large non-text connected components)
    # ------------------------------------------------------------------
    bw_rem = cv2.bitwise_and(bw, cv2.bitwise_not(occupied_mask))
    # Mask top header & bottom folio bands (< 10% and > 90%)
    bw_rem[: int(0.10 * h), :] = 0
    bw_rem[int(0.90 * h) :, :] = 0

    n_cc, _lc, st_c, _ = cv2.connectedComponentsWithStats(bw_rem, connectivity=8)
    min_gfx_w = max(2.8 * body_pitch_px, 0.06 * w)
    min_gfx_h = max(2.8 * body_pitch_px, 0.055 * h)
    large_boxes: list[tuple[float, float, float, float]] = []

    for i in range(1, n_cc):
        x, y, cw, ch, area = st_c[i]
        # Exclude single-character glyphs, pure thin horizontal rules, and narrow display-math braces!
        if cw < min_gfx_w or ch < min_gfx_h:
            continue
        if ch <= 0.45 * body_pitch_px or cw <= 1.25 * body_pitch_px:
            continue
        if area < 200:
            continue
        large_boxes.append((float(x), float(y), float(x + cw), float(y + ch)))

    if large_boxes:
        merged_gfx = _merge_boxes_within(
            large_boxes, gap_x=1.4 * body_pitch_px, gap_y=1.4 * body_pitch_px
        )
        # Absorb small satellite strokes/axis labels tightly hugging each graphic envelope
        # (e.g. `O`, `x`, `y`, `1`, `-1`, `y=|x|`), while strictly rejecting distant prose/captions!
        final_gfx: list[tuple[float, float, float, float]] = []
        sat_pad_x = 0.85 * body_pitch_px
        sat_pad_y = 0.70 * body_pitch_px
        for gx0, gy0, gx1, gy1 in merged_gfx:
            ex0, ey0, ex1, ey1 = gx0, gy0, gx1, gy1
            for i in range(1, n_cc):
                x, y, cw, ch, area = st_c[i]
                if area < 4 or cw > 3.5 * body_pitch_px or ch > 1.6 * body_pitch_px:
                    continue
                bx0, by0, bx1, by1 = float(x), float(y), float(x + cw), float(y + ch)
                if (
                    bx0 >= gx0 - sat_pad_x
                    and bx1 <= gx1 + sat_pad_x
                    and by0 >= gy0 - sat_pad_y
                    and by1 <= gy1 + sat_pad_y
                ):
                    # Avoid absorbing caption lines directly underneath the bottom edge
                    if by0 > gy1 + 0.35 * body_pitch_px:
                        continue
                    ex0 = min(ex0, bx0)
                    ey0 = min(ey0, by0)
                    ex1 = max(ex1, bx1)
                    ey1 = max(ey1, by1)
            final_gfx.append((ex0, ey0, ex1, ey1))

        for gx0, gy0, gx1, gy1 in sorted(final_gfx, key=lambda b: (b[1], b[0])):
            g_kind, fill, mid, has_col, is_ht, dot_d = _classify_graphic_kind(
                work_gray,
                bw_rem,
                (gx0, gy0, gx1, gy1),
                work_rgb=work_rgb,
                px_per_pt=max(0.8, min(5.0, float(body_pitch_px) / 14.0)) if body_pitch_px > 0 else 2.0,
            )
            regions.append(
                NonTextRegion(
                    region_index=len(regions),
                    kind=g_kind,
                    bbox_px=(round(gx0, 1), round(gy0, 1), round(gx1, 1), round(gy1, 1)),
                    ink_fill=fill,
                    midtone_ratio=mid,
                    has_color=has_col,
                    is_halftone=is_ht,
                    halftone_dot_density=dot_d,
                )
            )

    regions.sort(key=lambda r: (r.bbox_px[1], r.bbox_px[0]))
    for idx, r in enumerate(regions):
        r.region_index = idx
    return regions
