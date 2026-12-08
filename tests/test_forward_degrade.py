"""Tests for v2 forward print-scan model: degradation (S8) and B-spline geometry warp (S7)."""

from __future__ import annotations

import numpy as np

from bookrecon.forward import (
    apply_degradation,
    estimate_degradation,
    ideal_to_scan,
    random_geometry_field,
    scan_to_ideal,
    warp_ideal_image,
)
from bookrecon.program import DegradationParams


def _synthetic_edge_page(h: int = 800, w: int = 600) -> np.ndarray:
    """Clean synthetic page with horizontal/vertical rules and thick blocks for ESF testing."""
    img = np.full((h, w), 255, dtype=np.uint8)
    # Horizontal bars (like rules and horizontal CJK strokes)
    for y in range(100, 700, 45):
        img[y : y + 10, 60:540] = 0
    # Vertical bars
    for x in range(80, 520, 55):
        img[100:700, x : x + 10] = 0
    return img


def test_geometry_field_roundtrip_subpixel():
    rng = np.random.default_rng(7)
    field = random_geometry_field(
        page_width_bp=453.0,
        page_height_bp=623.0,
        scan_dpi=300.0,
        rng=rng,
        max_angle_deg=1.1,
        max_scale_jitter=0.02,
        max_curl_px=6.0,
    )
    xs = np.linspace(15.0, 438.0, 20)
    ys = np.linspace(15.0, 608.0, 20)
    xx, yy = np.meshgrid(xs, ys)
    pts_bp = np.column_stack([xx.ravel(), yy.ravel()])

    pts_px = ideal_to_scan(pts_bp, field)
    recovered_bp = scan_to_ideal(pts_px, field)
    recovered_px = ideal_to_scan(recovered_bp, field)

    max_err_px = float(np.max(np.linalg.norm(pts_px - recovered_px, axis=1)))
    assert max_err_px < 0.01, f"Roundtrip registration error too high: {max_err_px}"


def test_warp_ideal_image_preserves_shape_and_ink():
    clean = _synthetic_edge_page(600, 450)
    field = random_geometry_field(108.0, 144.0, scan_dpi=300.0, rng=np.random.default_rng(11))
    warped = warp_ideal_image(clean, field)
    assert warped.shape == (field.scan_height_px, field.scan_width_px)
    assert float(np.mean(warped < 128)) > 0.05
    assert float(np.mean(warped > 200)) > 0.50


def test_degradation_psf_and_tone_recovery():
    clean_hi = _synthetic_edge_page(1600, 1200)
    for true_sigma in (0.65, 1.05, 1.55):
        truth = DegradationParams(
            sigma_px=true_sigma,
            delta_px=0.15,
            ink_level=26.0,
            paper_level=244.0,
            noise_sigma=2.5,
        )
        rng = np.random.default_rng(42)
        degraded = apply_degradation(clean_hi, truth, rng=rng, supersample=2)
        est = estimate_degradation([degraded], max_edges_per_page=250)

        assert est.edge_samples >= 40
        assert abs(est.sigma_px - true_sigma) < 0.22, (
            f"sigma mismatch: est={est.sigma_px}, truth={true_sigma}"
        )
        assert abs(est.paper_level - truth.paper_level) < 5.0
        assert abs(est.ink_level - truth.ink_level) < 8.0
        assert abs(est.noise_sigma - truth.noise_sigma) < 1.2
