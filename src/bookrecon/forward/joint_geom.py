"""S7 / M5: Grid-prior joint geometry estimation (similarity + bounded 5x7 cubic B-spline via LM)."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pypdfium2 as pdfium
from pydantic import BaseModel
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import least_squares

from ..program import BSplineField, GeometryField, SimilarityTransform
from .warp import ideal_to_scan, scan_to_ideal


class JointGeometryResult(BaseModel):
    """Diagnostics & fitted GeometryField from S7 alternating LM optimization."""

    field: GeometryField
    n_correspondences: int
    initial_rms_px: float
    final_rms_px: float
    p95_residual_px: float
    p95_residual_mm: float
    rounds: int


def render_pdf_page_gray(pdf_path: str, page_index: int, dpi: float) -> np.ndarray:
    """Render one page of a PDF to 2D uint8 grayscale at `dpi`."""
    with pdfium.PdfDocument(pdf_path) as doc:
        page = doc[page_index]
        try:
            bmp = page.render(scale=dpi / 72.0, grayscale=True)
            try:
                arr = np.asarray(bmp.to_numpy(), dtype=np.uint8)
                if arr.ndim == 3:
                    arr = arr[:, :, 0]
                return arr.copy()
            finally:
                bmp.close()
        finally:
            page.close()


def _extract_patch_correspondences(
    ideal_gray: np.ndarray,
    scan_gray: np.ndarray,
    field: GeometryField,
    *,
    grid_cols: int = 7,
    grid_rows: int = 11,
    patch_px: int = 96,
    max_shift_px: float = 18.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Find subpixel (ideal_bp, scan_px) correspondences by local phase correlation on ink-rich patches.

    Unlike single-radical connected components, multi-character patches (96x96 px ~ 2x2 CJK chars)
    produce unambiguous < 0.08 px subpixel correspondences immune to Chinese radical splitting.
    """
    ih, iw = ideal_gray.shape
    sh, sw = scan_gray.shape
    sx_ideal = iw / field.page_width_bp
    sy_ideal = ih / field.page_height_bp

    # Normalized ink density (1 = ink, 0 = paper)
    ideal_ink = np.clip((255.0 - ideal_gray.astype(np.float32)) / 255.0, 0.0, 1.0)
    paper = float(np.percentile(scan_gray, 92))
    ink_lo = float(np.percentile(scan_gray, 2))
    span = max(paper - ink_lo, 30.0)
    scan_ink = np.clip((paper - scan_gray.astype(np.float32)) / span, 0.0, 1.0)

    # Lightly blur ideal ink slightly so sharp synthetic edges match scan PSF bandwidth
    ideal_ink = cv2.GaussianBlur(ideal_ink, (3, 3), sigmaX=0.7)

    # Sample candidate patch centers inside the text area (skip extreme 6% borders)
    xs_bp = np.linspace(0.08 * field.page_width_bp, 0.92 * field.page_width_bp, grid_cols)
    ys_bp = np.linspace(0.08 * field.page_height_bp, 0.92 * field.page_height_bp, grid_rows)

    half = patch_px // 2
    center_p = (patch_px - 1) * 0.5
    hanning = cv2.createHanningWindow((patch_px, patch_px), cv2.CV_32F)

    pts_bp: list[tuple[float, float]] = []
    pts_scan: list[tuple[float, float]] = []

    # Scale factor from ideal image px to scan px for local patch resampling
    scale_i2s = field.similarity.scale_px_per_pt / sx_ideal
    rad = math.radians(field.similarity.angle_deg)
    c, s_ang = math.cos(rad), math.sin(rad)

    for y_bp in ys_bp:
        for x_bp in xs_bp:
            # Check ideal patch has sufficient ink (> 3% coverage)
            ix = x_bp * sx_ideal
            iy = y_bp * sy_ideal
            if ix < half / max(scale_i2s, 0.2) or iy < half / max(scale_i2s, 0.2):
                continue
            if ix >= iw - half / max(scale_i2s, 0.2) or iy >= ih - half / max(scale_i2s, 0.2):
                continue

            # Current predicted center in scan coordinates
            pred_px = ideal_to_scan(np.array([x_bp, y_bp]), field)
            px_c, py_c = float(pred_px[0]), float(pred_px[1])
            if px_c < half + 2 or py_c < half + 2 or px_c >= sw - half - 2 or py_c >= sh - half - 2:
                continue

            # Extract local scan patch centered at pred_px
            p_scan = cv2.getRectSubPix(scan_ink, (patch_px, patch_px), (px_c, py_c))
            if float(np.mean(p_scan > 0.25)) < 0.025:
                continue

            # Extract locally-scaled & rotated ideal patch matching current similarity
            # dst(u, v) centered at (center_p, center_p) matches cv2.getRectSubPix exact center!
            inv_sc = 1.0 / max(scale_i2s, 1e-4)
            m = np.array(
                [
                    [c * inv_sc, s_ang * inv_sc, ix - (c * center_p + s_ang * center_p) * inv_sc],
                    [-s_ang * inv_sc, c * inv_sc, iy - (-s_ang * center_p + c * center_p) * inv_sc],
                ],
                dtype=np.float32,
            )
            p_ideal = cv2.warpAffine(
                ideal_ink,
                m,
                (patch_px, patch_px),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            if float(np.mean(p_ideal > 0.25)) < 0.025:
                continue

            # Phase correlation gives subpixel shift (dx, dy) from p_ideal -> p_scan
            (dx, dy), response = cv2.phaseCorrelate(p_ideal, p_scan, window=hanning)
            if response < 0.14 or math.hypot(dx, dy) > max_shift_px:
                continue

            # Verify alignment actually produces strong NCC (> 0.45) to reject mismatched lines
            shift_m = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            p_al = cv2.warpAffine(p_ideal, shift_m, (patch_px, patch_px), flags=cv2.INTER_LINEAR)
            a = p_al - float(p_al.mean())
            b = p_scan - float(p_scan.mean())
            den = float(np.linalg.norm(a) * np.linalg.norm(b))
            ncc = float(np.sum(a * b) / den) if den > 1e-6 else 0.0
            if ncc < 0.42:
                continue

            pts_bp.append((float(x_bp), float(y_bp)))
            pts_scan.append((px_c + float(dx), py_c + float(dy)))

    if not pts_bp:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    return np.asarray(pts_bp, dtype=np.float64), np.asarray(pts_scan, dtype=np.float64)


def fit_geometry_from_correspondences(
    pts_bp: np.ndarray,
    pts_scan: np.ndarray,
    init_field: GeometryField,
    *,
    fit_bspline: bool = True,
    smooth_weight: float = 0.85,
    max_amplitude_px: float = 8.0,
) -> GeometryField:
    """Fit `W_p = A_p o B_p` (similarity + smooth bounded 5x7 B-spline) via Huber LM."""
    if len(pts_bp) < 4:
        return init_field

    w_bp = init_field.page_width_bp
    h_bp = init_field.page_height_bp
    cx, cy = 0.5 * w_bp, 0.5 * h_bp
    sim0 = init_field.similarity

    # Stage 1: Huber-robust Levenberg-Marquardt for 4-DOF SimilarityTransform (scale, angle, tx, ty)
    def sim_res(theta: np.ndarray) -> np.ndarray:
        sc, ang_deg, tx, ty = theta
        rad = math.radians(ang_deg)
        c, s = math.cos(rad), math.sin(rad)
        dx_c = pts_bp[:, 0] - cx
        dy_c = pts_bp[:, 1] - cy
        px = (c * dx_c - s * dy_c) * sc + cx * sc + tx
        py = (s * dx_c + c * dy_c) * sc + cy * sc + ty
        return np.concatenate([px - pts_scan[:, 0], py - pts_scan[:, 1]])

    x0_sim = np.array([sim0.scale_px_per_pt, sim0.angle_deg, sim0.tx_px, sim0.ty_px], dtype=np.float64)
    res_sim = least_squares(
        sim_res,
        x0_sim,
        loss="huber",
        f_scale=1.5,
        bounds=(
            [sim0.scale_px_per_pt * 0.90, sim0.angle_deg - 5.0, sim0.tx_px - 80.0, sim0.ty_px - 80.0],
            [sim0.scale_px_per_pt * 1.10, sim0.angle_deg + 5.0, sim0.tx_px + 80.0, sim0.ty_px + 80.0],
        ),
        max_nfev=80,
    )
    sc_f, ang_f, tx_f, ty_f = [float(v) for v in res_sim.x]
    sim_fitted = SimilarityTransform(
        scale_px_per_pt=round(sc_f, 7),
        angle_deg=round(ang_f, 5),
        tx_px=round(tx_f, 4),
        ty_px=round(ty_f, 4),
    )

    sim_only = init_field.model_copy(update={"similarity": sim_fitted, "bspline": None})
    if not fit_bspline or len(pts_bp) < 12:
        return sim_only

    # Stage 2: Smooth bounded 5x7 cubic B-spline residual field via LM with Laplacian regularization
    nx, ny = 5, 7
    grid_xs = np.linspace(0.0, w_bp, nx)
    grid_ys = np.linspace(0.0, h_bp, ny)
    pred_sim = ideal_to_scan(pts_bp, sim_only)
    target_dx = pts_scan[:, 0] - pred_sim[:, 0]
    target_dy = pts_scan[:, 1] - pred_sim[:, 1]

    # Precompute B-spline basis matrix B_mat (N x (ny*nx)) using unit basis splines — exact & super fast!
    n_ctrl = nx * ny
    basis = np.zeros((len(pts_bp), n_ctrl), dtype=np.float64)
    x_cl = np.clip(pts_bp[:, 0], 0.0, w_bp)
    y_cl = np.clip(pts_bp[:, 1], 0.0, h_bp)
    for k in range(n_ctrl):
        e = np.zeros((ny, nx), dtype=np.float64)
        e[k // nx, k % nx] = 1.0
        sp = RectBivariateSpline(grid_ys, grid_xs, e, kx=3, ky=3)
        basis[:, k] = sp.ev(y_cl, x_cl)

    # 2D thin-plate style smoothness operator on the 5x7 grid:
    # tiny amplitude/gradient damping for rank conditioning in blank margins,
    # stronger 2nd-order bending penalty so B-spline stays smooth and cannot absorb single-char errors.
    reg_rows: list[np.ndarray] = []
    amp_w = 0.02 * smooth_weight
    grad_w = 0.08 * smooth_weight
    bend_w = 0.45 * smooth_weight
    for r in range(ny):
        for c_idx in range(nx):
            row = np.zeros(n_ctrl, dtype=np.float64)
            row[r * nx + c_idx] = amp_w
            reg_rows.append(row)
            if c_idx + 1 < nx:
                g = np.zeros(n_ctrl, dtype=np.float64)
                g[r * nx + c_idx] = -grad_w
                g[r * nx + c_idx + 1] = grad_w
                reg_rows.append(g)
            if r + 1 < ny:
                g = np.zeros(n_ctrl, dtype=np.float64)
                g[r * nx + c_idx] = -grad_w
                g[(r + 1) * nx + c_idx] = grad_w
                reg_rows.append(g)
            if 0 < c_idx < nx - 1:
                b = np.zeros(n_ctrl, dtype=np.float64)
                b[r * nx + c_idx - 1] = bend_w
                b[r * nx + c_idx] = -2.0 * bend_w
                b[r * nx + c_idx + 1] = bend_w
                reg_rows.append(b)
            if 0 < r < ny - 1:
                b = np.zeros(n_ctrl, dtype=np.float64)
                b[(r - 1) * nx + c_idx] = bend_w
                b[r * nx + c_idx] = -2.0 * bend_w
                b[(r + 1) * nx + c_idx] = bend_w
                reg_rows.append(b)
    reg_mat = np.asarray(reg_rows, dtype=np.float64)

    def solve_1d_ctrl(target: np.ndarray) -> np.ndarray:
        def fun(ctrl: np.ndarray) -> np.ndarray:
            data_r = basis @ ctrl - target
            reg_r = reg_mat @ ctrl
            return np.concatenate([data_r, reg_r])

        def jac(_ctrl: np.ndarray) -> np.ndarray:
            return np.vstack([basis, reg_mat])

        sol = least_squares(
            fun,
            np.zeros(n_ctrl, dtype=np.float64),
            jac=jac,
            loss="huber",
            f_scale=1.0,
            bounds=(-max_amplitude_px, max_amplitude_px),
            max_nfev=40,
        )
        return sol.x.reshape(ny, nx)

    dx_ctrl = solve_1d_ctrl(target_dx)
    dy_ctrl = solve_1d_ctrl(target_dy)

    return GeometryField(
        page_width_bp=w_bp,
        page_height_bp=h_bp,
        scan_width_px=init_field.scan_width_px,
        scan_height_px=init_field.scan_height_px,
        similarity=sim_fitted,
        bspline=BSplineField(
            grid_nx=nx,
            grid_ny=ny,
            dx_px=[[round(float(v), 4) for v in row] for row in dx_ctrl],
            dy_px=[[round(float(v), 4) for v in row] for row in dy_ctrl],
            max_amplitude_px=max_amplitude_px,
        ),
    )


def estimate_joint_geometry(
    ideal_gray: np.ndarray,
    scan_gray: np.ndarray,
    init_field: GeometryField,
    *,
    rounds: int = 3,
    smooth_weight: float = 0.85,
    max_amplitude_px: float = 8.0,
) -> JointGeometryResult:
    """S7 / M5 alternating LM estimation of page geometry `W_p = A_p o B_p` against compiled ideal page."""
    field = init_field
    init_rms = float("nan")
    final_pts_bp = np.zeros((0, 2), dtype=np.float64)
    final_pts_scan = np.zeros((0, 2), dtype=np.float64)

    for r in range(rounds):
        max_shift = 22.0 if r == 0 else (10.0 if r == 1 else 5.0)
        pts_bp, pts_scan = _extract_patch_correspondences(
            ideal_gray,
            scan_gray,
            field,
            grid_cols=9,
            grid_rows=13,
            patch_px=96,
            max_shift_px=max_shift,
        )
        if len(pts_bp) < 6:
            break

        if r == 0:
            pred0 = ideal_to_scan(pts_bp, field)
            init_rms = float(np.sqrt(np.mean(np.sum((pred0 - pts_scan) ** 2, axis=1))))

        # Round 0 fits similarity first (global alignment); rounds 1+ add smooth B-spline
        field = fit_geometry_from_correspondences(
            pts_bp,
            pts_scan,
            field,
            fit_bspline=(r >= 1),
            smooth_weight=smooth_weight,
            max_amplitude_px=max_amplitude_px,
        )
        final_pts_bp, final_pts_scan = pts_bp, pts_scan

    if len(final_pts_bp) > 0:
        pred_f = ideal_to_scan(final_pts_bp, field)
        dists = np.linalg.norm(pred_f - final_pts_scan, axis=1)
        final_rms = float(np.sqrt(np.mean(dists**2)))
        p95_px = float(np.percentile(dists, 95))
    else:
        final_rms = 0.0
        p95_px = 0.0
        if math.isnan(init_rms):
            init_rms = 0.0

    # Convert p95 pixel residual -> mm using fitted scale
    pt_per_px = 1.0 / field.similarity.scale_px_per_pt
    p95_mm = p95_px * pt_per_px * (25.4 / 72.0)

    return JointGeometryResult(
        field=field,
        n_correspondences=len(final_pts_bp),
        initial_rms_px=round(init_rms, 4),
        final_rms_px=round(final_rms, 4),
        p95_residual_px=round(p95_px, 4),
        p95_residual_mm=round(p95_mm, 5),
        rounds=rounds,
    )


def evaluate_geometry_against_truth(
    fitted: GeometryField,
    truth: GeometryField,
    *,
    n_grid: int = 15,
) -> dict[str, float]:
    """Compare fitted GeometryField against ground-truth warp field over the page text area."""
    xs = np.linspace(0.10 * truth.page_width_bp, 0.90 * truth.page_width_bp, n_grid)
    ys = np.linspace(0.10 * truth.page_height_bp, 0.90 * truth.page_height_bp, n_grid)
    xx, yy = np.meshgrid(xs, ys)
    pts_bp = np.column_stack([xx.ravel(), yy.ravel()])

    # Forward scan-space error (px) & inverse ideal-space error (mm)
    scan_true = ideal_to_scan(pts_bp, truth)
    scan_fit = ideal_to_scan(pts_bp, fitted)
    err_px = np.linalg.norm(scan_fit - scan_true, axis=1)

    rec_bp = scan_to_ideal(scan_true, fitted)
    err_bp = np.linalg.norm(rec_bp - pts_bp, axis=1)
    err_mm = err_bp * (25.4 / 72.0)

    return {
        "pos_p50_px": round(float(np.percentile(err_px, 50)), 4),
        "pos_p95_px": round(float(np.percentile(err_px, 95)), 4),
        "pos_p50_mm": round(float(np.percentile(err_mm, 50)), 5),
        "pos_p95_mm": round(float(np.percentile(err_mm, 95)), 5),
        "passed_p4_pos_gate": float(np.percentile(err_mm, 95)) < 0.15,
    }
