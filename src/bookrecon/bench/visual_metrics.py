"""Diagnostic page-pair visual comparison metrics (for offline facsimile diagnostics & reporting)."""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field


class PageVisualScore(BaseModel):
    page_number: int
    row_profile_corr: float
    col_profile_corr: float
    ink_iou: float
    vertical_fill_ratio: float
    ink_mass_ratio: float = 1.0
    leading_ratio: float = 1.0
    worst_band_corr: float = 1.0
    page_overflow: int = 0
    shift_dx_px: float
    shift_dy_px: float
    flagged_bands: list[int] = Field(default_factory=list)


def _to_ink_01(gray: np.ndarray) -> np.ndarray:
    """Convert grayscale page image to normalized [0, 1] ink density (0=paper, 1=ink)."""
    paper = float(np.percentile(gray, 95))
    ink = min(float(np.percentile(gray, 1)), paper - 30.0)
    return np.clip((paper - gray.astype(np.float32)) / max(paper - ink, 30.0), 0.0, 1.0)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    aa = a - float(a.mean())
    bb = b - float(b.mean())
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom < 1e-6:
        return 0.0
    return float(np.clip(np.sum(aa * bb) / denom, -1.0, 1.0))


def _estimate_leading_px_autocorr(
    profile_1d: np.ndarray, min_lag: int = 12, max_lag: int = 80
) -> float | None:
    """Estimate dominant vertical line-spacing (px) directly from a page row-ink profile via autocorrelation."""
    sig = profile_1d - float(profile_1d.mean())
    norm = float(np.dot(sig, sig))
    if norm < 1e-6 or len(sig) < max_lag + 4:
        return None
    ac = np.correlate(sig, sig, mode="full")[len(sig) - 1 :] / norm
    hi = min(max_lag, len(ac) - 1)
    if hi <= min_lag + 2:
        return None
    seg = ac[min_lag : hi + 1]
    peak_idx = int(np.argmax(seg))
    if float(seg[peak_idx]) < 0.12:
        return None
    return float(min_lag + peak_idx)


def evaluate_page_pair(
    scan_gray: np.ndarray,
    rendered_gray: np.ndarray,
    page_number: int,
) -> tuple[PageVisualScore, np.ndarray]:
    """Subpixel-align rendered page onto scan and compute multi-metric visual fidelity + heatmap."""
    rh, rw = rendered_gray.shape[:2]
    scan_rs = cv2.resize(scan_gray, (rw, rh), interpolation=cv2.INTER_AREA)

    s_ink = _to_ink_01(scan_rs)
    r_ink = _to_ink_01(rendered_gray)

    ds_w, ds_h = max(64, rw // 4), max(64, rh // 4)
    s_small = cv2.GaussianBlur(cv2.resize(s_ink, (ds_w, ds_h)), (5, 5), 1.5)
    r_small = cv2.GaussianBlur(cv2.resize(r_ink, (ds_w, ds_h)), (5, 5), 1.5)
    (dx_s, dy_s), _resp = cv2.phaseCorrelate(
        r_small.astype(np.float32), s_small.astype(np.float32)
    )
    dx = float(np.clip(dx_s * 4.0, -0.04 * rw, 0.04 * rw))
    dy = float(np.clip(dy_s * 4.0, -0.04 * rh, 0.04 * rh))

    mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    r_aligned = cv2.warpAffine(
        r_ink,
        mat,
        (rw, rh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )

    row_s = cv2.GaussianBlur(s_ink.mean(axis=1, keepdims=True), (1, 15), 4.0).ravel()
    row_r = cv2.GaussianBlur(r_aligned.mean(axis=1, keepdims=True), (1, 15), 4.0).ravel()
    col_s = cv2.GaussianBlur(s_ink.mean(axis=0, keepdims=True), (15, 1), 4.0).ravel()
    col_r = cv2.GaussianBlur(r_aligned.mean(axis=0, keepdims=True), (15, 1), 4.0).ravel()
    row_corr = _safe_corr(row_s, row_r)
    col_corr = _safe_corr(col_s, col_r)

    kern = np.ones((3, 3), dtype=np.uint8)
    s_bin = (s_ink >= 0.30).astype(np.uint8)
    r_bin = (r_aligned >= 0.30).astype(np.uint8)
    s_dil = cv2.dilate(s_bin, kern)
    r_dil = cv2.dilate(r_bin, kern)
    inter = int(np.sum((s_bin & r_dil) > 0) + np.sum((r_bin & s_dil) > 0))
    denom_iou = int(np.sum(s_bin > 0) + np.sum(r_bin > 0))
    ink_iou = float(inter / max(denom_iou, 1))

    y_lo, y_hi = int(0.08 * rh), int(0.92 * rh)
    s_rows = np.where(s_ink[y_lo:y_hi].mean(axis=1) > 0.008)[0]
    r_rows = np.where(r_aligned[y_lo:y_hi].mean(axis=1) > 0.008)[0]
    s_span = float(s_rows[-1] - s_rows[0]) if len(s_rows) >= 2 else float(y_hi - y_lo)
    r_span = float(r_rows[-1] - r_rows[0]) if len(r_rows) >= 2 else float(y_hi - y_lo)
    v_fill_ratio = float(r_span / max(s_span, 1.0))

    flagged: list[int] = []
    band_corrs: list[float] = []
    band_h = max(1, (y_hi - y_lo) // 8)
    for b_idx in range(8):
        by0 = y_lo + b_idx * band_h
        by1 = min(y_hi, by0 + band_h)
        s_mass = float(s_ink[by0:by1].mean())
        r_mass = float(r_aligned[by0:by1].mean())
        if max(s_mass, r_mass) < 0.01:
            continue
        b_corr = _safe_corr(row_s[by0:by1], row_r[by0:by1])
        band_corrs.append(b_corr)
        mass_diff = abs(s_mass - r_mass) / max(s_mass, r_mass, 1e-4)
        if b_corr < 0.30 and mass_diff > 0.45:
            flagged.append(b_idx)

    s_mass_all = float(s_ink[y_lo:y_hi].mean())
    r_mass_all = float(r_aligned[y_lo:y_hi].mean())
    ink_mass_ratio = float(r_mass_all / max(s_mass_all, 1e-4))
    raw_row_s = s_ink[y_lo:y_hi].mean(axis=1)
    raw_row_r = r_aligned[y_lo:y_hi].mean(axis=1)
    lead_s = _estimate_leading_px_autocorr(raw_row_s)
    lead_r = _estimate_leading_px_autocorr(raw_row_r)
    leading_ratio = float(lead_r / lead_s) if (lead_s and lead_r and lead_s > 0) else 1.0
    worst_band_corr = float(min(band_corrs)) if band_corrs else row_corr

    diff = s_ink - r_aligned
    heat = np.full((rh, rw, 3), 255, dtype=np.uint8)
    matched = np.minimum(s_ink, r_aligned)
    miss = np.clip(diff, 0.0, 1.0)
    extra = np.clip(-diff, 0.0, 1.0)
    heat[:, :, 0] = np.clip(255 - (matched * 180 + miss * 220), 0, 255).astype(np.uint8)
    heat[:, :, 1] = np.clip(255 - (matched * 180 + miss * 220 + extra * 200), 0, 255).astype(
        np.uint8
    )
    heat[:, :, 2] = np.clip(255 - (matched * 180 + extra * 220), 0, 255).astype(np.uint8)

    score = PageVisualScore(
        page_number=page_number,
        row_profile_corr=round(row_corr, 4),
        col_profile_corr=round(col_corr, 4),
        ink_iou=round(ink_iou, 4),
        vertical_fill_ratio=round(v_fill_ratio, 4),
        ink_mass_ratio=round(ink_mass_ratio, 4),
        leading_ratio=round(leading_ratio, 4),
        worst_band_corr=round(worst_band_corr, 4),
        shift_dx_px=round(dx, 2),
        shift_dy_px=round(dy, 2),
        flagged_bands=flagged,
    )
    return score, heat


def build_red_blue_diff(scan_gray: np.ndarray, ren_gray: np.ndarray) -> np.ndarray:
    """Diagnostic diff image for offline facsimile inspection (NEVER fed into v14 VLM prompts)."""
    rh, rw = ren_gray.shape[:2]
    sc_rs = cv2.resize(scan_gray, (rw, rh), interpolation=cv2.INTER_AREA)
    s_ink = _to_ink_01(sc_rs)
    r_ink = _to_ink_01(ren_gray)

    k = np.ones((3, 3), dtype=np.uint8)
    sb = (s_ink >= 0.25).astype(np.uint8)
    rb = (r_ink >= 0.25).astype(np.uint8)
    sd = cv2.dilate(sb, k)
    rd = cv2.dilate(rb, k)

    missing = (sb > 0) & (rd == 0)
    extra = (rb > 0) & (sd == 0)
    matched = (sb > 0) & (rd > 0)

    canvas = np.full((rh, rw, 3), 252, dtype=np.uint8)
    canvas[matched] = (175, 175, 175)
    canvas[missing] = (30, 30, 235)
    canvas[extra] = (235, 95, 25)
    return canvas
