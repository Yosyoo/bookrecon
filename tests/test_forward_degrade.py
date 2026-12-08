"""Tests for forward print-scan optical & ink degradation model (S8)."""

from __future__ import annotations

import numpy as np

from bookrecon.forward import apply_degradation, estimate_degradation
from bookrecon.program import DegradationParams


def _synthetic_edge_page(h: int = 800, w: int = 600) -> np.ndarray:
    """Clean synthetic page with horizontal/vertical bars for ESF testing."""
    img = np.full((h, w), 255, dtype=np.uint8)
    for y in range(100, 700, 45):
        img[y : y + 10, 60:540] = 0
    for x in range(80, 520, 55):
        img[100:700, x : x + 10] = 0
    return img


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
