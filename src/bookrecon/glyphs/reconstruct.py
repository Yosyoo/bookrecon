"""Out-of-library vector font reconstruction from super-resolved glyph atlas (S4 part 3)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from PIL import Image
from pydantic import BaseModel

from ..util import file_hash, write_json
from .atlas import GlyphAtlas
from .retrieve import (
    CandidateFont,
    _align_and_metrics,
    _compute_sdf,
    render_candidate_glyph_4x,
)


class FontReconstructionResult(BaseModel):
    schema_version: str = "2.0"
    font_path: str
    font_sha256: str
    font_name: str
    units_per_em: int = 1000
    glyphs_reconstructed: int
    delta_px_used: float
    sigma_px_used: float
    mean_contour_points: float
    harfbuzz_verified: bool
    pil_verified: bool


def recover_clean_glyph_4x(
    blur_4x: np.ndarray,
    sigma_4x: float,
    delta_4x: float,
    *,
    iterations: int = 25,
    tv_weight: float = 0.006,
    step_size: float = 0.85,
) -> np.ndarray:
    """Invert forward degradation `G_sigma * Dilate_delta(u) = blur_4x`.

    Step 1: Solve convex TV-regularized deblurring for post-spread mask `v` via FISTA.
    Step 2: Undo subpixel ink spread `delta_4x` via exact Euclidean signed-distance shift.
    """
    obs = np.clip(blur_4x.astype(np.float32), 0.0, 1.0)
    if sigma_4x < 0.25:
        v = obs.copy()
    else:
        ksize = max(3, math.ceil(sigma_4x * 3.5) * 2 + 1)

        def blur(x: np.ndarray) -> np.ndarray:
            return cv2.GaussianBlur(
                x, (ksize, ksize), sigmaX=sigma_4x, sigmaY=sigma_4x, borderType=cv2.BORDER_REPLICATE
            )

        v = obs.copy()
        y = obs.copy()
        t = 1.0
        for _ in range(iterations):
            grad_data = blur(blur(y) - obs)
            # Isotropic TV gradient
            gx = np.roll(y, -1, axis=1) - y
            gy = np.roll(y, -1, axis=0) - y
            norm = np.sqrt(gx * gx + gy * gy + 1e-4)
            nx, ny = gx / norm, gy / norm
            div = (nx - np.roll(nx, 1, axis=1)) + (ny - np.roll(ny, 1, axis=0))
            v_next = np.clip(y - step_size * (grad_data - tv_weight * div), 0.0, 1.0)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            y = v_next + ((t - 1.0) / t_next) * (v_next - v)
            v = v_next
            t = t_next

    # Step 2: Undo book-wide ink spread via exact signed-distance level-set shift
    if abs(delta_4x) >= 0.05:
        sdf = _compute_sdf(v)
        # Positive delta_4x dilated the ink; shift inward by -delta_4x
        u = np.clip(0.5 + (-delta_4x) - sdf, 0.0, 1.0).astype(np.float32)
        return u
    return v.astype(np.float32)


def _signed_area_2d(pts: np.ndarray) -> float:
    """Shoelace signed area in Y-up coordinates (>0 = CCW, <0 = CW)."""
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _smooth_closed_curve(pts: np.ndarray, passes: int = 2) -> np.ndarray:
    out = pts.astype(np.float64).copy()
    for _ in range(passes):
        out = 0.25 * np.roll(out, 1, axis=0) + 0.50 * out + 0.25 * np.roll(out, -1, axis=0)
    return out


def _mask_to_tt_glyph(
    clean_4x: np.ndarray,
    pitch_4x: float,
    *,
    units_per_em: int = 1000,
    ascender: int = 880,
    descender: int = -120,
    min_contour_area_px2: float = 12.0,
) -> tuple[Any, int]:
    """Vectorize a 4x clean glyph mask into a TrueType `glyf` object with smooth quadratic curves.

    Returns `(tt_glyph, total_points)`.
    """
    # Upsample 2x (to 8x ~ 2400 dpi) for crisp subpixel contour extraction
    s4 = clean_4x.shape[0]
    s8 = s4 * 2
    hi = cv2.resize(clean_4x, (s8, s8), interpolation=cv2.INTER_CUBIC)
    bw = (hi >= 0.5).astype(np.uint8) * 255

    contours, hierarchy = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    pen = TTGlyphPen(None)
    total_pts = 0

    if not contours or hierarchy is None:
        return pen.glyph(), 0

    hier = hierarchy[0]
    pitch_8x = pitch_4x * 2.0
    scale_to_em = units_per_em / pitch_8x
    # Center the 8x canvas onto the CJK em-square: x in [0, 1000], y in [descender, ascender]
    center_img = (s8 - 1) * 0.5
    em_cx = units_per_em * 0.5
    em_cy = 0.5 * (ascender + descender)
    eps = max(0.8, 0.0042 * pitch_8x)

    for idx, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < min_contour_area_px2 or len(cnt) < 4:
            continue

        pts_img = cnt.reshape(-1, 2).astype(np.float64)
        # Gentle smoothing removes 1-px raster staircases before simplification
        pts_img = _smooth_closed_curve(pts_img, passes=2)
        approx = cv2.approxPolyDP(pts_img.astype(np.float32), epsilon=eps, closed=True)
        if len(approx) < 3:
            continue
        poly = approx.reshape(-1, 2).astype(np.float64)

        # Convert image coordinates (Y-down) -> font coordinates (Y-up)
        fx = em_cx + (poly[:, 0] - center_img) * scale_to_em
        fy = em_cy - (poly[:, 1] - center_img) * scale_to_em
        fpts = np.column_stack([fx, fy])

        # Enforce TrueType winding: outer (parent == -1) must be CW (area < 0); holes CCW (area > 0)
        is_hole = int(hier[idx][3]) >= 0
        s_area = _signed_area_2d(fpts)
        if (not is_hole and s_area > 0) or (is_hole and s_area < 0):
            fpts = fpts[::-1]

        # Round to integer font units and deduplicate consecutive identical vertices
        ipts = [(round(x), round(y)) for x, y in fpts]
        dedup: list[tuple[int, int]] = []
        for p in ipts:
            if not dedup or p != dedup[-1]:
                dedup.append(p)
        if len(dedup) >= 2 and dedup[0] == dedup[-1]:
            dedup.pop()
        if len(dedup) < 3:
            continue

        # Emit smooth quadratic Bezier spline for gentle turns, crisp line corners for sharp turns
        n = len(dedup)
        # Determine which vertices are sharp corners (cos(angle) > -0.65 -> bend > ~50 deg)
        is_corner: list[bool] = []
        for i in range(n):
            p_prev = dedup[(i - 1) % n]
            p_cur = dedup[i]
            p_next = dedup[(i + 1) % n]
            v1 = (p_cur[0] - p_prev[0], p_cur[1] - p_prev[1])
            v2 = (p_next[0] - p_cur[0], p_next[1] - p_cur[1])
            n1 = math.hypot(*v1)
            n2 = math.hypot(*v2)
            if n1 < 1e-6 or n2 < 1e-6:
                is_corner.append(True)
                continue
            cos_turn = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
            # Keep corners sharper than ~45 deg as on-curve vertices; smoother turns as qCurve
            is_corner.append(cos_turn < 0.70)

        # Build sequence of on-curve / off-curve segments
        if all(is_corner):
            pen.moveTo(dedup[0])
            for p in dedup[1:]:
                pen.lineTo(p)
            pen.closePath()
            total_pts += n
        else:
            # Start at an on-curve point (either a corner or midpoint of first edge)
            if is_corner[0]:
                start = dedup[0]
                pen.moveTo(start)
                idx_seq = list(range(1, n)) + [0]
            else:
                start = ((dedup[-1][0] + dedup[0][0]) // 2, (dedup[-1][1] + dedup[0][1]) // 2)
                pen.moveTo(start)
                idx_seq = list(range(n))

            i = 0
            while i < len(idx_seq):
                cur_i = idx_seq[i]
                if is_corner[cur_i]:
                    pen.lineTo(dedup[cur_i])
                    i += 1
                else:
                    # Collect consecutive smooth vertices as quadratic off-curve controls
                    controls: list[tuple[int, int]] = []
                    while i < len(idx_seq) and not is_corner[idx_seq[i]]:
                        controls.append(dedup[idx_seq[i]])
                        i += 1
                    if i < len(idx_seq):
                        end_pt = dedup[idx_seq[i]]
                        pen.qCurveTo(*controls, end_pt)
                        i += 1
                    else:
                        pen.qCurveTo(*controls, start)
            pen.closePath()
            total_pts += n

    return pen.glyph(), total_pts


def _make_notdef_glyph(units_per_em: int = 1000) -> Any:
    pen = TTGlyphPen(None)
    pen.moveTo((100, 0))
    pen.lineTo((100, 750))
    pen.lineTo((600, 750))
    pen.lineTo((600, 0))
    pen.closePath()
    pen.moveTo((180, 80))
    pen.lineTo((520, 80))
    pen.lineTo((520, 670))
    pen.lineTo((180, 670))
    pen.closePath()
    return pen.glyph()


def reconstruct_font_from_atlas(
    atlas: GlyphAtlas,
    output_ttf: str | Path,
    *,
    delta_px: float = 0.0,
    font_name: str = "BookReconReconstructed",
    units_per_em: int = 1000,
    ascender: int = 880,
    descender: int = -120,
    meta_output: str | Path | None = None,
) -> FontReconstructionResult:
    """Reconstruct a valid embeddable TrueType font (.ttf) from a 4x super-resolved GlyphAtlas."""
    out_path = Path(output_ttf)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    upscale = atlas.upscale
    pitch_4x = atlas.body_pitch_px * upscale
    sigma_4x = atlas.sigma_px * upscale
    delta_4x = delta_px * upscale

    glyph_order = [".notdef", "space"]
    glyf_table: dict[str, Any] = {
        ".notdef": _make_notdef_glyph(units_per_em),
        "space": TTGlyphPen(None).glyph(),
    }
    hmtx: dict[str, tuple[int, int]] = {
        ".notdef": (700, 100),
        "space": (units_per_em // 3, 0),
    }
    cmap: dict[int, str] = {0x20: "space"}

    pt_counts: list[int] = []
    for ch, entry in sorted(atlas.entries.items(), key=lambda kv: ord(kv[0])):
        cp = ord(ch)
        gname = f"uni{cp:04X}"
        blur_img = np.asarray(Image.open(entry.blur_4x_path).convert("L"), dtype=np.float32)
        blur_4x = 1.0 - blur_img / 255.0

        clean_4x = recover_clean_glyph_4x(blur_4x, sigma_4x=sigma_4x, delta_4x=delta_4x)
        tt_glyph, n_pts = _mask_to_tt_glyph(
            clean_4x,
            pitch_4x=pitch_4x,
            units_per_em=units_per_em,
            ascender=ascender,
            descender=descender,
        )
        if n_pts == 0:
            continue

        glyph_order.append(gname)
        glyf_table[gname] = tt_glyph
        cmap[cp] = gname
        lsb = tt_glyph.xMin if hasattr(tt_glyph, "xMin") and tt_glyph.xMin is not None else 0
        # CJK ideographs & fullwidth punctuation get exact 1-em advance
        adv = units_per_em if cp >= 0x2E80 else units_per_em // 2
        hmtx[gname] = (adv, int(lsb))
        pt_counts.append(n_pts)

    fb = FontBuilder(units_per_em, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf_table)
    fb.setupHorizontalMetrics(hmtx)
    fb.setupHorizontalHeader(ascent=ascender, descent=descender)
    fb.setupNameTable(
        {
            "familyName": font_name,
            "styleName": "Regular",
            "uniqueFontIdentifier": f"BookRecon-{font_name}",
            "fullName": f"{font_name} Regular",
            "psName": f"{font_name}-Regular",
            "version": "Version 2.0",
        }
    )
    fb.setupOS2(
        sTypoAscender=ascender,
        sTypoDescender=descender,
        usWinAscent=ascender,
        usWinDescent=abs(descender),
    )
    fb.setupPost()
    fb.save(str(out_path))

    # Independent verification: fontTools + PIL + HarfBuzz
    tt = TTFont(str(out_path))
    tt.close()

    pil_ok = False
    hb_ok = False
    sample_chars = list(atlas.entries.keys())[:3]
    if sample_chars:
        cand = CandidateFont(
            font_id=font_name,
            family=font_name,
            subfamily="Regular",
            postscript_name=f"{font_name}-Regular",
            path=str(out_path),
            face_index=0,
            sha256=file_hash(out_path),
        )
        rendered = render_candidate_glyph_4x(
            cand, sample_chars[0], round(pitch_4x), atlas.canvas_1x_px * upscale
        )
        pil_ok = rendered is not None and float(rendered.max()) > 0.5

        import uharfbuzz as hb

        blob = hb.Blob.from_file_path(str(out_path))
        face = hb.Face(blob)
        hb_font = hb.Font(face)
        buf = hb.Buffer()
        buf.add_str("".join(sample_chars))
        buf.guess_segment_properties()
        hb.shape(hb_font, buf)
        hb_ok = len(buf.glyph_infos) == len(sample_chars) and all(
            g.codepoint > 0 for g in buf.glyph_infos
        )

    res = FontReconstructionResult(
        font_path=str(out_path),
        font_sha256=file_hash(out_path),
        font_name=font_name,
        units_per_em=units_per_em,
        glyphs_reconstructed=len(pt_counts),
        delta_px_used=round(delta_px, 4),
        sigma_px_used=round(atlas.sigma_px, 4),
        mean_contour_points=round(float(np.mean(pt_counts)) if pt_counts else 0.0, 2),
        harfbuzz_verified=hb_ok,
        pil_verified=pil_ok,
    )
    if meta_output is not None:
        write_json(meta_output, res.model_dump())
    return res


def evaluate_clean_glyph_iou(
    test_font: CandidateFont,
    truth_font: CandidateFont,
    chars: list[str],
    *,
    size_px: int = 168,
    canvas_px: int = 240,
) -> dict[str, float]:
    """Compare clean 1200-dpi rendered glyphs of `test_font` vs `truth_font` (P2 Gate 2 metric)."""
    ious, nccs, chams = [], [], []
    for ch in chars:
        p = render_candidate_glyph_4x(test_font, ch, size_px, canvas_px)
        t = render_candidate_glyph_4x(truth_font, ch, size_px, canvas_px)
        if p is None or t is None:
            continue
        iou, ncc, cham = _align_and_metrics(p, t, float(size_px))
        ious.append(iou)
        nccs.append(ncc)
        chams.append(cham)
    return {
        "n_chars": len(ious),
        "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 5),
        "mean_ncc": round(float(np.mean(nccs)) if nccs else 0.0, 5),
        "mean_chamfer_norm": round(float(np.mean(chams)) if chams else 0.0, 5),
    }
