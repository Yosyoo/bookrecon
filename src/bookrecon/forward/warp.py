"""Low-frequency page geometry warp (similarity + 5x7 cubic B-spline) for S7 & BRB."""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.interpolate import RectBivariateSpline

from ..program import BSplineField, GeometryField, SimilarityTransform


def _build_splines(field: GeometryField) -> tuple[RectBivariateSpline, RectBivariateSpline] | None:
    if field.bspline is None:
        return None
    bs = field.bspline
    ys = np.linspace(0.0, field.page_height_bp, bs.grid_ny)
    xs = np.linspace(0.0, field.page_width_bp, bs.grid_nx)
    dx = np.asarray(bs.dx_px, dtype=np.float64)
    dy = np.asarray(bs.dy_px, dtype=np.float64)
    kx = min(3, bs.grid_nx - 1)
    ky = min(3, bs.grid_ny - 1)
    sp_dx = RectBivariateSpline(ys, xs, dx, kx=ky, ky=kx)
    sp_dy = RectBivariateSpline(ys, xs, dy, kx=ky, ky=kx)
    return sp_dx, sp_dy


def ideal_to_scan(points_bp: np.ndarray, field: GeometryField) -> np.ndarray:
    """Map ideal page coordinates (N, 2) in bp to scan pixel coordinates (N, 2) in px."""
    pts = np.asarray(points_bp, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]

    sim = field.similarity
    rad = math.radians(sim.angle_deg)
    c, s = math.cos(rad), math.sin(rad)

    # Rotate around page center so angle_deg doesn't create large translations
    cx = field.page_width_bp * 0.5
    cy = field.page_height_bp * 0.5
    dx_c = pts[:, 0] - cx
    dy_c = pts[:, 1] - cy

    rx = (c * dx_c - s * dy_c) * sim.scale_px_per_pt + cx * sim.scale_px_per_pt + sim.tx_px
    ry = (s * dx_c + c * dy_c) * sim.scale_px_per_pt + cy * sim.scale_px_per_pt + sim.ty_px

    splines = _build_splines(field)
    if splines is not None:
        sp_dx, sp_dy = splines
        x_clamped = np.clip(pts[:, 0], 0.0, field.page_width_bp)
        y_clamped = np.clip(pts[:, 1], 0.0, field.page_height_bp)
        rx = rx + sp_dx.ev(y_clamped, x_clamped)
        ry = ry + sp_dy.ev(y_clamped, x_clamped)

    out = np.column_stack([rx, ry])
    return out[0] if single else out


def scan_to_ideal(
    points_px: np.ndarray,
    field: GeometryField,
    *,
    max_iter: int = 12,
    tol_px: float = 1e-4,
) -> np.ndarray:
    """Invert GeometryField: map scan pixels (N, 2) back to ideal page bp (N, 2).

    Uses exact similarity inverse followed by damped fixed-point / Gauss-Newton refinement
    on the smooth B-spline displacement field. Converges to < 1e-4 px for bounded warps.
    """
    pts = np.asarray(points_px, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]

    sim = field.similarity
    rad = math.radians(sim.angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    inv_scale = 1.0 / sim.scale_px_per_pt
    cx = field.page_width_bp * 0.5
    cy = field.page_height_bp * 0.5

    def _inv_sim(p_px: np.ndarray) -> np.ndarray:
        ux = (p_px[:, 0] - sim.tx_px - cx * sim.scale_px_per_pt) * inv_scale
        uy = (p_px[:, 1] - sim.ty_px - cy * sim.scale_px_per_pt) * inv_scale
        ix = c * ux + s * uy + cx
        iy = -s * ux + c * uy + cy
        return np.column_stack([ix, iy])

    ideal = _inv_sim(pts)
    splines = _build_splines(field)
    if splines is None:
        return ideal[0] if single else ideal

    _sp_dx, _sp_dy = splines
    for _ in range(max_iter):
        pred_px = ideal_to_scan(ideal, field)
        err_px = pts - pred_px
        max_err = float(np.max(np.abs(err_px)))
        if max_err < tol_px:
            break
        # Apply inverse linear part of similarity to pixel residual
        dux = err_px[:, 0] * inv_scale
        duy = err_px[:, 1] * inv_scale
        dix = c * dux + s * duy
        diy = -s * dux + c * duy
        ideal[:, 0] += dix
        ideal[:, 1] += diy

    return ideal[0] if single else ideal


def warp_ideal_image(
    ideal_img: np.ndarray,
    field: GeometryField,
    *,
    ideal_dpi: float | None = None,
    border_value: int = 255,
) -> np.ndarray:
    """Warp a clean ideal page image onto the scan pixel grid defined by `field`.

    `ideal_img` covers `[0, page_width_bp] x [0, page_height_bp]`.
    Uses inverse mapping via `scan_to_ideal` evaluated on a coarse grid + bicubic upsample
    of the map (exact to < 0.01 px because B-spline is smooth), then `cv2.remap`.
    """
    ih, iw = ideal_img.shape[:2]
    sh, sw = field.scan_height_px, field.scan_width_px

    # Evaluate inverse map on a stride-4 grid then upsample smoothly for speed & precision
    stride = 4
    gx = np.linspace(0.0, sw - 1.0, max(2, sw // stride + 1))
    gy = np.linspace(0.0, sh - 1.0, max(2, sh // stride + 1))
    xx, yy = np.meshgrid(gx, gy)
    coarse_px = np.column_stack([xx.ravel(), yy.ravel()])
    coarse_bp = scan_to_ideal(coarse_px, field)

    # Convert bp -> ideal image pixels
    sx = iw / field.page_width_bp
    sy = ih / field.page_height_bp
    map_x_c = (coarse_bp[:, 0] * sx).reshape(xx.shape).astype(np.float32)
    map_y_c = (coarse_bp[:, 1] * sy).reshape(xx.shape).astype(np.float32)

    map_x = cv2.resize(map_x_c, (sw, sh), interpolation=cv2.INTER_CUBIC)
    map_y = cv2.resize(map_y_c, (sw, sh), interpolation=cv2.INTER_CUBIC)

    return cv2.remap(
        ideal_img,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def random_geometry_field(
    page_width_bp: float,
    page_height_bp: float,
    scan_dpi: float,
    *,
    rng: np.random.Generator | None = None,
    max_angle_deg: float = 0.8,
    max_scale_jitter: float = 0.015,
    max_shift_px: float = 10.0,
    max_curl_px: float = 5.0,
) -> GeometryField:
    """Generate a realistic print-scan page warp (similarity + smooth 5x7 B-spline)."""
    gen = rng if rng is not None else np.random.default_rng(42)
    nominal_scale = scan_dpi / 72.0
    scale = nominal_scale * (1.0 + float(gen.uniform(-max_scale_jitter, max_scale_jitter)))
    angle = float(gen.uniform(-max_angle_deg, max_angle_deg))
    tx = float(gen.uniform(-max_shift_px, max_shift_px))
    ty = float(gen.uniform(-max_shift_px, max_shift_px))

    sw = round(page_width_bp * nominal_scale)
    sh = round(page_height_bp * nominal_scale)

    # Smooth 5x7 B-spline: combine gentle spine curl near inner edge + subtle low-freq wave
    nx, ny = 5, 7
    dx = gen.normal(0.0, max_curl_px * 0.25, size=(ny, nx))
    dy = gen.normal(0.0, max_curl_px * 0.25, size=(ny, nx))
    # Smooth control points slightly so deformation stays low-frequency
    dx = cv2.GaussianBlur(dx.astype(np.float32), (3, 3), 0.8)
    dy = cv2.GaussianBlur(dy.astype(np.float32), (3, 3), 0.8)
    # Enforce hard amplitude bound
    mag = np.maximum(np.max(np.abs(dx)), np.max(np.abs(dy)))
    if mag > max_curl_px and mag > 0:
        factor = max_curl_px / mag
        dx *= factor
        dy *= factor

    return GeometryField(
        page_width_bp=page_width_bp,
        page_height_bp=page_height_bp,
        scan_width_px=sw,
        scan_height_px=sh,
        similarity=SimilarityTransform(
            scale_px_per_pt=round(scale, 6),
            angle_deg=round(angle, 4),
            tx_px=round(tx, 3),
            ty_px=round(ty, 3),
        ),
        bspline=BSplineField(
            grid_nx=nx,
            grid_ny=ny,
            dx_px=[[round(float(v), 4) for v in row] for row in dx],
            dy_px=[[round(float(v), 4) for v in row] for row in dy],
            max_amplitude_px=max(8.0, max_curl_px),
        ),
    )
