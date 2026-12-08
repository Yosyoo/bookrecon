"""Forward scan degradation model and ESF-based parameter estimator (S8 / M3)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf, erfinv

from ..program import DegradationParams


def _subpixel_ink_spread(ink_mask_01: np.ndarray, delta_px: float) -> np.ndarray:
    """Continuously dilate (delta > 0) or erode (delta < 0) an ink image in [0, 1].

    Input `ink_mask_01` has 1.0 = ink, 0.0 = paper.
    Uses Euclidean signed distance field so subpixel shifts are smooth and continuous.
    """
    if abs(delta_px) < 1e-4:
        return ink_mask_01.astype(np.float32, copy=False)

    binary = (ink_mask_01 >= 0.5).astype(np.uint8)
    if not np.any(binary) or np.all(binary):
        return ink_mask_01.astype(np.float32, copy=False)

    # Distance outside ink (>=1 on first bg pixel) and inside ink (>=1 on first ink pixel)
    dist_out = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5)
    dist_in = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    # Continuous signed distance from pixel boundary: -0.5 inside border, +0.5 outside border
    sdf = np.where(binary > 0, -(dist_in - 0.5), dist_out - 0.5)
    # Shift boundary outward by delta_px: new ink where sdf <= delta_px
    shifted = delta_px - sdf
    # Smooth 1-px anti-aliased transition
    out = np.clip(0.5 + shifted, 0.0, 1.0)
    return out.astype(np.float32)


def apply_degradation(
    clean_gray: np.ndarray,
    params: DegradationParams,
    *,
    rng: np.random.Generator | None = None,
    supersample: int = 1,
) -> np.ndarray:
    """Apply print-scan forward degradation to a clean grayscale image (0=ink, 255=paper).

    If `supersample > 1`, `clean_gray` is assumed to be rendered at `supersample * target_dpi`;
    ink spread and PSF blur are applied at high resolution before area-downsampling to 1x,
    then tone mapping, sensor noise, and optional JPEG compression are applied at 1x.
    """
    if clean_gray.ndim != 2:
        raise ValueError("clean_gray must be a 2D grayscale image")
    if supersample < 1:
        raise ValueError("supersample must be >= 1")

    # Convert to ink density in [0, 1] (1 = ink, 0 = paper)
    ink = 1.0 - np.clip(clean_gray.astype(np.float32) / 255.0, 0.0, 1.0)

    # 1. Subpixel ink spread (at current resolution)
    if abs(params.delta_px) >= 1e-4:
        ink = _subpixel_ink_spread(ink, params.delta_px * supersample)

    # 2. Optical PSF Gaussian blur
    sigma_hi = params.sigma_px * supersample
    if sigma_hi > 1e-3:
        ksize = max(3, math.ceil(sigma_hi * 4.0) * 2 + 1)
        ink = cv2.GaussianBlur(
            ink, (ksize, ksize), sigmaX=sigma_hi, sigmaY=sigma_hi, borderType=cv2.BORDER_REPLICATE
        )

    # 3. Area downsample from supersampled grid to scan pixel grid
    if supersample > 1:
        h_hi, w_hi = ink.shape
        w_out = max(1, round(w_hi / supersample))
        h_out = max(1, round(h_hi / supersample))
        ink = cv2.resize(ink, (w_out, h_out), interpolation=cv2.INTER_AREA)

    # 4. Paper / ink tone mapping
    gray = params.paper_level - ink * (params.paper_level - params.ink_level)

    # 5. Additive Gaussian sensor noise
    if params.noise_sigma > 0:
        gen = rng if rng is not None else np.random.default_rng(0)
        gray = gray + gen.normal(0.0, params.noise_sigma, size=gray.shape).astype(np.float32)

    out = np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    # 6. Optional JPEG compression artifact
    if params.jpeg_quality is not None:
        ok, buf = cv2.imencode(
            ".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(params.jpeg_quality)]
        )
        if ok:
            decoded = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if decoded is not None:
                out = decoded

    return out


def _fit_esf_sigma(profile: np.ndarray) -> float | None:
    """Fit Gaussian ESF to a 1D normalized monotonic edge profile in [0, 1].

    Model: p(x) = 0.5 * (1 + erf(sign * (x - x0) / (sqrt(2) * sigma)))
    Returns estimated sigma (in pixels) if fit R^2 >= 0.985, else None.
    """
    n = len(profile)
    if n < 7:
        return None
    # Ensure increasing direction (ink=0 -> paper=1)
    if profile[0] > profile[-1]:
        p = profile[::-1]
    else:
        p = profile

    # Require clean plateau on both ends (rejects overlapping thin strokes)
    if p[0] > 0.16 or p[-1] < 0.84:
        return None

    # Must be mostly monotonic
    diffs = np.diff(p)
    if np.min(diffs) < -0.04:
        return None

    # Use interior transition points for closed-form erfinv linear init
    xs = np.arange(n, dtype=np.float64)
    mid = (p >= 0.08) & (p <= 0.92)
    if int(np.sum(mid)) < 2:
        # Very sharp edge (sigma < ~0.4 px): still try nonlinear fit with tight init
        x0_init = float(np.interp(0.5, p, xs))
        sigma_init = 0.35
    else:
        z = erfinv(2.0 * np.clip(p[mid], 1e-4, 1.0 - 1e-4) - 1.0) * math.sqrt(2.0)
        xm = xs[mid]
        if len(xm) >= 2 and np.std(xm) > 1e-6:
            slope, intercept = np.polyfit(xm, z, 1)
            if slope <= 0.05:
                return None
            sigma_init = float(np.clip(1.0 / slope, 0.15, 5.0))
            x0_init = float(-intercept / slope)
        else:
            x0_init = float(np.interp(0.5, p, xs))
            sigma_init = 0.6

    x0_init = float(np.clip(x0_init, 0.55, n - 1.55))
    sigma_init = float(np.clip(sigma_init, 0.15, 5.0))

    def residual(theta: np.ndarray) -> np.ndarray:
        x0, sig = theta
        pred = 0.5 * (1.0 + erf((xs - x0) / (math.sqrt(2.0) * sig)))
        return pred - p

    res = least_squares(
        residual,
        x0=np.array([x0_init, sigma_init], dtype=np.float64),
        bounds=([0.5, 0.10], [n - 1.5, 5.5]),
        max_nfev=30,
    )
    if not res.success:
        return None

    ss_res = float(np.sum(res.fun**2))
    ss_tot = float(np.sum((p - np.mean(p)) ** 2))
    if ss_tot < 1e-6:
        return None
    r2 = 1.0 - ss_res / ss_tot
    if r2 < 0.985:
        return None

    return float(res.x[1])


def _collect_edge_sigmas(
    gray: np.ndarray,
    ink_level: float,
    paper_level: float,
    *,
    max_edges: int = 400,
    half_win: int = 3,
) -> list[float]:
    """Extract clean horizontal & vertical edge profiles and fit ESF sigma."""
    h, w = gray.shape
    span = max(paper_level - ink_level, 20.0)
    norm = np.clip((gray.astype(np.float32) - ink_level) / span, 0.0, 1.0)

    # Crop 5% border to skip scan frame borders
    y0, y1 = int(0.05 * h), int(0.95 * h)
    x0, x1 = int(0.05 * w), int(0.95 * w)
    roi = norm[y0:y1, x0:x1]
    if roi.shape[0] < 20 or roi.shape[1] < 20:
        return []

    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    abs_gx = np.abs(gx)
    abs_gy = np.abs(gy)

    sigmas: list[float] = []
    half_budget = max_edges // 2

    # 1. Clean horizontal edges (high |gy|, very low |gx| -> horizontal rules, horizontal strokes)
    h_mask = (abs_gy > 0.40) & (abs_gx < 0.15 * abs_gy)
    # Require local neighbor consistency along x (straight edge at least 5 px wide)
    h_run = cv2.boxFilter(h_mask.astype(np.float32), -1, (5, 1), normalize=True) >= 0.8
    # Local maximum in y
    gy_dil = cv2.dilate(abs_gy, np.ones((3, 1), np.uint8))
    h_peaks = np.argwhere(h_run & (abs_gy >= gy_dil - 1e-5))

    if len(h_peaks) > 0:
        step = max(1, len(h_peaks) // (half_budget * 3))
        for r, c in h_peaks[::step]:
            if r < half_win or r + half_win + 1 > roi.shape[0] or c < 2 or c + 3 > roi.shape[1]:
                continue
            # Average 3 parallel columns to suppress sensor noise without blurring the edge
            prof = roi[r - half_win : r + half_win + 1, c - 1 : c + 2].mean(axis=1)
            sig = _fit_esf_sigma(prof)
            if sig is not None:
                sigmas.append(sig)
                if len(sigmas) >= half_budget:
                    break

    # 2. Clean vertical edges (high |gx|, very low |gy| -> vertical strokes)
    v_mask = (abs_gx > 0.40) & (abs_gy < 0.15 * abs_gx)
    v_run = cv2.boxFilter(v_mask.astype(np.float32), -1, (1, 5), normalize=True) >= 0.8
    gx_dil = cv2.dilate(abs_gx, np.ones((1, 3), np.uint8))
    v_peaks = np.argwhere(v_run & (abs_gx >= gx_dil - 1e-5))

    v_count = 0
    if len(v_peaks) > 0:
        step = max(1, len(v_peaks) // (half_budget * 3))
        for r, c in v_peaks[::step]:
            if c < half_win or c + half_win + 1 > roi.shape[1] or r < 2 or r + 3 > roi.shape[0]:
                continue
            prof = roi[r - 1 : r + 2, c - half_win : c + half_win + 1].mean(axis=0)
            sig = _fit_esf_sigma(prof)
            if sig is not None:
                sigmas.append(sig)
                v_count += 1
                if v_count >= half_budget:
                    break

    return sigmas


def estimate_degradation(
    pages: Sequence[np.ndarray],
    *,
    max_edges_per_page: int = 300,
    pixel_box_correction: bool = True,
) -> DegradationParams:
    """Estimate scan degradation parameters (paper/ink tone, noise, PSF sigma) from raw scans.

    Args:
        pages: One or more 2D uint8 grayscale scan images.
        max_edges_per_page: Max fitted ESF transects per page.
        pixel_box_correction: Subtract pixel-integration variance (1/12) from apparent ESF variance.
    """
    if not pages:
        raise ValueError("At least one page image is required")

    paper_vals: list[float] = []
    ink_vals: list[float] = []
    noise_vals: list[float] = []
    all_sigmas: list[float] = []

    for gray in pages:
        if gray.ndim != 2:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        roi = gray[int(0.05 * h) : int(0.95 * h), int(0.05 * w) : int(0.95 * w)]

        # Paper level: high-percentile bright background
        paper = float(np.percentile(roi, 92))
        paper_vals.append(paper)

        # Threshold ink to separate deep stroke cores from background
        _otsu_t, bw = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        # Erode ink by 1 px so edge anti-aliasing does not bias ink_level upward
        core_ink = cv2.erode(bw, np.ones((3, 3), np.uint8)) > 0
        if int(np.sum(core_ink)) >= 50:
            ink = float(np.percentile(roi[core_ink], 3))
        elif int(np.sum(bw > 0)) >= 20:
            ink = float(np.percentile(roi[bw > 0], 2))
        else:
            ink = 25.0
        ink = min(ink, paper - 25.0)
        ink_vals.append(max(0.0, ink))

        # Background noise from pixels well away from ink
        bg_mask = cv2.dilate(bw, np.ones((9, 9), np.uint8)) == 0
        if int(np.sum(bg_mask)) > 1000:
            # Horizontal first-difference suppresses slow illumination gradient
            diff = np.diff(roi.astype(np.float32), axis=1)
            valid = bg_mask[:, :-1] & bg_mask[:, 1:]
            bg_diffs = diff[valid]
            if len(bg_diffs) > 500:
                mad = float(np.median(np.abs(bg_diffs - np.median(bg_diffs))))
                # std(X1 - X2) = sqrt(2) * sigma, MAD = 0.6745 * std
                noise_vals.append(mad * 1.4826 / math.sqrt(2.0))

        # ESF edge fitting
        page_sigmas = _collect_edge_sigmas(roi, ink, paper, max_edges=max_edges_per_page)
        all_sigmas.extend(page_sigmas)

    paper_level = float(np.median(paper_vals))
    ink_level = float(np.median(ink_vals))
    noise_sigma = float(np.median(noise_vals)) if noise_vals else 2.0

    if all_sigmas:
        # Use lower-half / 35th percentile rather than upper tail because slightly soft or
        # slightly tilted strokes only bias apparent sigma upward, never downward.
        arr = np.array(all_sigmas, dtype=np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med))) + 1e-6
        inliers = arr[np.abs(arr - med) <= 2.5 * mad]
        raw_sigma = float(np.median(inliers)) if len(inliers) else med
        if pixel_box_correction:
            # Pixel box integration contributes ~1/12 px^2 variance
            sigma_px = math.sqrt(max(0.0, raw_sigma**2 - 1.0 / 12.0))
        else:
            sigma_px = raw_sigma
    else:
        sigma_px = 0.8

    return DegradationParams(
        sigma_px=round(float(np.clip(sigma_px, 0.0, 6.0)), 4),
        delta_px=0.0,  # delta_px is jointly anchored in S4 with known-weight fonts
        ink_level=round(float(np.clip(ink_level, 0.0, 200.0)), 2),
        paper_level=round(float(np.clip(paper_level, 100.0, 255.0)), 2),
        noise_sigma=round(float(np.clip(noise_sigma, 0.0, 40.0)), 3),
        edge_samples=len(all_sigmas),
    )
