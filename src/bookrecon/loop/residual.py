"""Forward prediction, Huber/MDL objective, and structured residual feature extraction (S9)."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from ..forward.degrade import apply_degradation
from ..forward.warp import warp_ideal_image
from ..program import DegradationParams, GeometryField

LN2 = math.log(2.0)


class LineResidualStats(BaseModel):
    line_index: int
    bbox_px: tuple[float, float, float, float]
    dx_px: float
    dy_px: float
    drift_dx_px: float  # right-half dx minus left-half dx (tracking / size error)
    rms_residual: float
    max_slot_rms: float
    median_slot_rms: float


class SlotAnomaly(BaseModel):
    line_index: int
    bbox_px: tuple[float, float, float, float]
    slot_rms: float
    line_median_rms: float
    pos_energy: float
    neg_energy: float


class MissingRegionBox(BaseModel):
    bbox_px: tuple[float, float, float, float]
    area_px: float
    mean_under_ink: float


class ResidualReport(BaseModel):
    """Physically structured diagnostic signatures extracted from `r = I_obs - I_pred`."""

    huber_loss: float
    rms_error: float
    # 1. Global stroke halo / ink-spread / weight signature
    ring_mean_signed: float
    ring_consistency: float  # |mean| / (std + eps) across stroke boundary rings
    # 2. Coherent regional/page geometry shift signature
    patch_median_shift_px: float
    patch_shift_coherence: float  # 0..1 directional alignment across page patches
    n_active_patches: int
    # 3. Isolated line drift / spec-exception signature
    outlier_line_indices: list[int] = Field(default_factory=list)
    max_line_offset_px: float = 0.0
    max_line_stretch_px: float = 0.0
    # 4. Localized single-slot shape substitution (content error) signature
    slot_anomalies: list[SlotAnomaly] = Field(default_factory=list)
    # 5. Unexplained dark ink outside all compiled line boxes (missing graphic/line)
    missing_regions: list[MissingRegionBox] = Field(default_factory=list)
    line_stats: list[LineResidualStats] = Field(default_factory=list)


def predict_scan_page(
    ideal_gray: np.ndarray,
    field: GeometryField,
    degradation: DegradationParams,
    *,
    add_noise: bool = False,
) -> np.ndarray:
    """Evaluate forward print-scan model `Î_p = Degrade(Warp(ideal_gray, W_p), D_p)` (deterministic)."""
    warped = warp_ideal_image(ideal_gray, field, border_value=255)
    # Deterministic expectation for residual comparison (noise_sigma=0 unless requested)
    deg_det = degradation if add_noise else degradation.model_copy(update={"noise_sigma": 0.0, "jpeg_quality": None})
    return apply_degradation(warped, deg_det, supersample=1)


def compute_huber_pixel_loss(
    obs_gray: np.ndarray,
    pred_gray: np.ndarray,
    *,
    delta: float = 0.10,
) -> float:
    """Mean Huber loss on normalized residual `(obs - pred) / 255.0` (spec Eq. 2)."""
    r = (obs_gray.astype(np.float32) - pred_gray.astype(np.float32)) / 255.0
    abs_r = np.abs(r)
    quad = np.minimum(abs_r, delta)
    lin = abs_r - quad
    loss = 0.5 * quad * quad + delta * lin
    return float(np.mean(loss))


def compute_mdl_objective(
    obs_gray: np.ndarray,
    pred_gray: np.ndarray,
    *,
    spec_bits: float = 12.0,
    exception_bits: float = 0.0,
    content_nll: float = 0.0,
    bspline_energy: float = 0.0,
    pixel_weight: float = 10000.0,
) -> dict[str, float]:
    """Total MDL objective `ℒ` in nats: pixel Huber term + description lengths + warp prior."""
    huber = compute_huber_pixel_loss(obs_gray, pred_gray)
    pix_term = pixel_weight * huber
    mdl_nats = (spec_bits + exception_bits) * LN2
    warp_term = 0.5 * bspline_energy
    total = pix_term + mdl_nats + content_nll + warp_term
    return {
        "huber_loss": round(huber, 6),
        "pixel_term": round(pix_term, 4),
        "mdl_nats": round(mdl_nats, 4),
        "content_nll": round(content_nll, 4),
        "warp_term": round(warp_term, 4),
        "total_mdl": round(total, 4),
    }


def analyze_page_residuals(
    obs_gray: np.ndarray,
    pred_gray: np.ndarray,
    line_boxes_px: list[tuple[float, float, float, float]],
    pitch_px: float,
) -> ResidualReport:
    """Extract physically interpretable residual signatures for S9 5-class attribution."""
    h, w = obs_gray.shape
    huber = compute_huber_pixel_loss(obs_gray, pred_gray)
    raw_diff = (obs_gray.astype(np.float32) - pred_gray.astype(np.float32)) / 255.0
    rms_error = float(np.sqrt(np.mean(raw_diff**2)))

    # Normalize both images to ink density in [0, 1] using observed paper/ink span
    paper = float(np.percentile(obs_gray, 92))
    ink_lo = float(np.percentile(obs_gray, 2))
    span = max(paper - ink_lo, 35.0)
    obs_ink = np.clip((paper - obs_gray.astype(np.float32)) / span, 0.0, 1.0)
    pred_ink = np.clip((paper - pred_gray.astype(np.float32)) / span, 0.0, 1.0)

    # Signed ink residual: >0 means pred has EXTRA ink; <0 means scan has MISSING ink (pred too light)
    r_ink = pred_ink - obs_ink

    # ------------------------------------------------------------------
    # Signature 1: Global stroke halo / ink-spread / weight error
    # Check outer 1-2 px boundary ring around predicted strokes across whole page
    # ------------------------------------------------------------------
    pred_bin = (pred_ink >= 0.40).astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    dil = cv2.dilate(pred_bin, k3)
    ero = cv2.erode(pred_bin, k3)
    ring_mask = (dil - ero) > 0
    if int(np.sum(ring_mask)) >= 200:
        ring_vals = r_ink[ring_mask]
        ring_mean = float(np.mean(ring_vals))
        ring_std = float(np.std(ring_vals))
        ring_consistency = abs(ring_mean) / (ring_std + 0.05)
    else:
        ring_mean = 0.0
        ring_consistency = 0.0

    # ------------------------------------------------------------------
    # Signature 2: Coherent regional/page geometry shift
    # Measure local phase-correlation displacements across a 5x7 patch grid
    # ------------------------------------------------------------------
    patch_sz = max(64, (round(2.2 * pitch_px) // 2) * 2)
    half_p = patch_sz // 2
    hanning = cv2.createHanningWindow((patch_sz, patch_sz), cv2.CV_32F)
    patch_shifts: list[tuple[float, float]] = []
    xs_g = np.linspace(0.10 * w, 0.90 * w, 5)
    ys_g = np.linspace(0.10 * h, 0.90 * h, 7)
    for py in ys_g:
        for px in xs_g:
            iy, ix = round(py), round(px)
            if ix - half_p < 0 or iy - half_p < 0 or ix + half_p >= w or iy + half_p >= h:
                continue
            p_p = pred_ink[iy - half_p : iy + half_p, ix - half_p : ix + half_p]
            p_o = obs_ink[iy - half_p : iy + half_p, ix - half_p : ix + half_p]
            if float(np.mean(p_p > 0.25)) < 0.025 or float(np.mean(p_o > 0.25)) < 0.025:
                continue
            (dx, dy), resp = cv2.phaseCorrelate(p_p, p_o, window=hanning)
            if resp >= 0.15 and math.hypot(dx, dy) <= 18.0:
                patch_shifts.append((float(dx), float(dy)))

    if len(patch_shifts) >= 4:
        arr_s = np.asarray(patch_shifts, dtype=np.float64)
        mags = np.linalg.norm(arr_s, axis=1)
        patch_med_shift = float(np.median(mags))
        # Coherence = magnitude of mean shift divided by mean magnitude (1.0 = pure translation,
        # moderate ~0.5..0.9 for smooth rotation/curl, near 0 for random noise/weight errors)
        mean_vec = np.mean(arr_s, axis=0)
        mean_mag = float(np.mean(mags)) + 1e-6
        # Also check spatial smoothness: fraction of patches shifting >= 0.65 px
        frac_shifted = float(np.mean(mags >= 0.65))
        dir_align = float(np.linalg.norm(mean_vec) / mean_mag)
        patch_coherence = max(dir_align * frac_shifted, frac_shifted * 0.85 if patch_med_shift >= 1.2 else 0.0)
    else:
        patch_med_shift = 0.0
        patch_coherence = 0.0

    # ------------------------------------------------------------------
    # Signature 3 & 4: Per-line drift (spec_exception) & single-slot shape anomaly (content)
    # ------------------------------------------------------------------
    line_stats: list[LineResidualStats] = []
    slot_anomalies: list[SlotAnomaly] = []
    pad = max(6, round(0.25 * pitch_px))

    for l_idx, (bx0, by0, bx1, by1) in enumerate(line_boxes_px):
        x0 = max(0, round(bx0) - pad)
        y0 = max(0, round(by0) - pad)
        x1 = min(w, round(bx1) + pad)
        y1 = min(h, round(by1) + pad)
        if x1 - x0 < round(1.5 * pitch_px) or y1 - y0 < 12:
            continue

        lp = pred_ink[y0:y1, x0:x1]
        lo = obs_ink[y0:y1, x0:x1]
        lr = r_ink[y0:y1, x0:x1]
        l_rms = float(np.sqrt(np.mean(lr**2)))

        # Line-level shift via phase correlation
        hann_l = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
        (ldx, ldy), lresp = cv2.phaseCorrelate(lp, lo, window=hann_l)
        if lresp < 0.12 or math.hypot(ldx, ldy) > 16.0:
            ldx, ldy = 0.0, 0.0

        # Left-half vs right-half dx detects horizontal tracking/size drift along this line
        drift_dx = 0.0
        lw = x1 - x0
        if lw >= round(6.0 * pitch_px):
            mid = lw // 2
            h_half = cv2.createHanningWindow((mid, y1 - y0), cv2.CV_32F)
            (dx_l, _), r_l = cv2.phaseCorrelate(lp[:, :mid], lo[:, :mid], window=h_half)
            (dx_r, _), r_r = cv2.phaseCorrelate(
                lp[:, lw - mid :], lo[:, lw - mid :], window=h_half
            )
            if r_l >= 0.12 and r_r >= 0.12 and abs(dx_l) < 12.0 and abs(dx_r) < 12.0:
                drift_dx = float(dx_r - dx_l)

        # Slide character-width slots along the line to detect isolated single-char content errors
        step = max(8, round(pitch_px))
        slot_vals: list[tuple[float, float, float, float, float]] = []  # (rms, pos_e, neg_e, sx0, sx1)
        for sx in range(round(bx0), max(round(bx0) + 1, round(bx1) - step + 1), step):
            sx0 = max(0, sx)
            sx1 = min(w, sx + step)
            sy0 = max(0, round(by0))
            sy1 = min(h, round(by1))
            if sx1 - sx0 < 6 or sy1 - sy0 < 6:
                continue
            sr = r_ink[sy0:sy1, sx0:sx1]
            s_rms = float(np.sqrt(np.mean(sr**2)))
            pos_e = float(np.mean(np.maximum(sr, 0.0)))
            neg_e = float(np.mean(np.maximum(-sr, 0.0)))
            slot_vals.append((s_rms, pos_e, neg_e, float(sx0), float(sx1)))

        if slot_vals:
            rms_arr = np.array([v[0] for v in slot_vals], dtype=np.float64)
            med_s = float(np.median(rms_arr))
            max_s = float(np.max(rms_arr))
            # A substituted character creates high localized RMS with BOTH pos & neg strokes
            # while surrounding slots on the same line stay clean!
            if med_s < 0.22:
                for s_rms, pos_e, neg_e, sx0, sx1 in slot_vals:
                    if (
                        s_rms >= 0.22
                        and s_rms >= max(1.75 * med_s, med_s + 0.10)
                        and (pos_e >= 0.025 or neg_e >= 0.025)
                    ):
                        slot_anomalies.append(
                            SlotAnomaly(
                                line_index=l_idx,
                                bbox_px=(sx0, float(by0), sx1, float(by1)),
                                slot_rms=round(s_rms, 4),
                                line_median_rms=round(med_s, 4),
                                pos_energy=round(pos_e, 4),
                                neg_energy=round(neg_e, 4),
                            )
                        )
        else:
            med_s, max_s = l_rms, l_rms

        line_stats.append(
            LineResidualStats(
                line_index=l_idx,
                bbox_px=(round(bx0, 1), round(by0, 1), round(bx1, 1), round(by1, 1)),
                dx_px=round(float(ldx), 3),
                dy_px=round(float(ldy), 3),
                drift_dx_px=round(drift_dx, 3),
                rms_residual=round(l_rms, 4),
                max_slot_rms=round(max_s, 4),
                median_slot_rms=round(med_s, 4),
            )
        )

    # Identify isolated outlier lines (spec_exception) relative to page median line shift
    outlier_lines: list[int] = []
    max_line_off = 0.0
    max_line_stretch = 0.0
    if len(line_stats) >= 3:
        med_dx = float(np.median([ls.dx_px for ls in line_stats]))
        med_dy = float(np.median([ls.dy_px for ls in line_stats]))
        med_drift = float(np.median([ls.drift_dx_px for ls in line_stats]))
        for ls in line_stats:
            off = math.hypot(ls.dx_px - med_dx, ls.dy_px - med_dy)
            stretch = abs(ls.drift_dx_px - med_drift)
            max_line_off = max(max_line_off, off)
            max_line_stretch = max(max_line_stretch, stretch)
            if off >= 1.8 or stretch >= 2.2:
                outlier_lines.append(ls.line_index)

    # ------------------------------------------------------------------
    # Signature 5: Unexplained dark ink completely outside all compiled line boxes
    # ------------------------------------------------------------------
    covered = np.zeros((h, w), dtype=np.uint8)
    pad_cov = max(8, round(0.35 * pitch_px))
    for bx0, by0, bx1, by1 in line_boxes_px:
        cv2.rectangle(
            covered,
            (max(0, round(bx0) - pad_cov), max(0, round(by0) - pad_cov)),
            (min(w - 1, round(bx1) + pad_cov), min(h - 1, round(by1) + pad_cov)),
            255,
            thickness=-1,
        )
    # Ignore extreme 4% page borders (scan frame shadows)
    border_mask = np.zeros((h, w), dtype=np.uint8)
    border_mask[int(0.04 * h) : int(0.96 * h), int(0.04 * w) : int(0.96 * w)] = 255

    # Unexplained scan ink: scan is dark (>0.40) while prediction is paper (<0.12) outside covered boxes
    unexplained = ((obs_ink >= 0.40) & (pred_ink <= 0.12) & (covered == 0) & (border_mask > 0)).astype(
        np.uint8
    )
    # Group nearby strokes (e.g. a missing line, figure, or ornament)
    gk = max(7, round(0.45 * pitch_px) | 1)
    grouped = cv2.dilate(unexplained, np.ones((gk, gk), np.uint8))
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    missing_regions: list[MissingRegionBox] = []
    min_ink_pixels = max(60.0, 0.20 * pitch_px * pitch_px)
    for cid in range(1, n_cc):
        x, y, bw, bh, _area = stats[cid]
        sub_mask = (labels[y : y + bh, x : x + bw] == cid) & (unexplained[y : y + bh, x : x + bw] > 0)
        ink_px = float(np.sum(sub_mask))
        if ink_px >= min_ink_pixels:
            mean_u = float(np.mean((obs_ink[y : y + bh, x : x + bw])[sub_mask]))
            missing_regions.append(
                MissingRegionBox(
                    bbox_px=(float(x), float(y), float(x + bw), float(y + bh)),
                    area_px=round(ink_px, 1),
                    mean_under_ink=round(mean_u, 4),
                )
            )
    missing_regions.sort(key=lambda m: -m.area_px)

    return ResidualReport(
        huber_loss=round(huber, 6),
        rms_error=round(rms_error, 5),
        ring_mean_signed=round(ring_mean, 5),
        ring_consistency=round(ring_consistency, 4),
        patch_median_shift_px=round(patch_med_shift, 4),
        patch_shift_coherence=round(patch_coherence, 4),
        n_active_patches=len(patch_shifts),
        outlier_line_indices=outlier_lines,
        max_line_offset_px=round(max_line_off, 4),
        max_line_stretch_px=round(max_line_stretch, 4),
        slot_anomalies=slot_anomalies[:30],
        missing_regions=missing_regions[:15],
        line_stats=line_stats,
    )


def save_residual_triptych(
    obs_gray: np.ndarray,
    pred_gray: np.ndarray,
    output_path: str | Path,
    *,
    max_width: int = 1800,
) -> Path:
    """Render side-by-side triptych: (Observed | Predicted | Residual Heatmap Red=Missing Blue=Extra)."""
    h, w = obs_gray.shape
    diff = (pred_gray.astype(np.float32) - obs_gray.astype(np.float32)) / 255.0
    # Heatmap on white background: red = obs darker than pred (missing ink), blue = pred darker (extra ink)
    heat = np.full((h, w, 3), 255, dtype=np.uint8)
    miss = np.clip(diff * 2.5, 0.0, 1.0)  # pred > obs -> obs is darker (missing ink) -> RED
    extra = np.clip(-diff * 2.5, 0.0, 1.0)  # obs > pred -> pred is darker (extra ink) -> BLUE
    heat[:, :, 1] = np.clip(255 - np.rint((miss + extra) * 230), 0, 255).astype(np.uint8)
    heat[:, :, 2] = np.clip(255 - np.rint(miss * 230), 0, 255).astype(np.uint8)
    heat[:, :, 0] = np.clip(255 - np.rint(extra * 230), 0, 255).astype(np.uint8)

    obs_rgb = np.stack([obs_gray] * 3, axis=-1)
    pred_rgb = np.stack([pred_gray] * 3, axis=-1)
    sep = np.full((h, 4, 3), 180, dtype=np.uint8)
    trip = np.concatenate([obs_rgb, sep, pred_rgb, sep, heat], axis=1)

    if trip.shape[1] > max_width:
        scale = max_width / trip.shape[1]
        trip = cv2.resize(
            trip, (max_width, max(1, round(trip.shape[0] * scale))), interpolation=cv2.INTER_AREA
        )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(trip, mode="RGB").save(out)
    return out
