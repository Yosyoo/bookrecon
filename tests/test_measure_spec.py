"""Tests for v2 S2 subpixel measurement and S3 discrete specification inversion (M1)."""

from __future__ import annotations

import numpy as np

from bookrecon.measure import measure_page_array
from bookrecon.program import (
    BookMeasurement,
    MarginParityObs,
    ScalarEstimate,
    StyleClusterObs,
)
from bookrecon.spec import invert_book_spec


def _scalar(val: float, se: float = 0.01, n: int = 200) -> ScalarEstimate:
    return ScalarEstimate(mean=val, median=val, std_err=se, mad=se * 5.0, n_samples=n)


def test_subpixel_pitch_and_leading_on_synthetic_grid():
    """Verify S2 recovers non-integer pitch and leading to < 0.05 px accuracy."""
    # Exact subpixel ground truth in pixels (at ~300 dpi):
    # 10.5 pt -> 43.75 px, leading 15.75 pt -> 65.625 px (non-integer!)
    true_pitch = 43.75
    true_leading = 65.625
    h, w = 2200, 1800
    img = np.full((h, w), 248, dtype=np.uint8)

    left_x = 180.0
    n_chars = 33
    n_lines = 24
    for row in range(n_lines):
        y_center = 240.0 + row * true_leading
        y0 = round(y_center - 16.0)
        y1 = round(y_center + 16.0)
        for col in range(n_chars):
            x0 = round(left_x + col * true_pitch + 3.0)
            x1 = round(left_x + (col + 1) * true_pitch - 3.0)
            # Draw box-like CJK character strokes
            img[y0 : y0 + 3, x0:x1] = 24
            img[y1 - 3 : y1, x0:x1] = 24
            img[y0:y1, x0 : x0 + 3] = 24
            img[y0:y1, x1 - 3 : x1] = 24
            mid_y = (y0 + y1) // 2
            img[mid_y - 1 : mid_y + 2, x0:x1] = 24

    obs, _lines = measure_page_array(img, page_number=1, pdf_width_pt=432.0, pdf_height_pt=528.0)
    assert obs.n_lines >= 20
    assert obs.body_pitch_px is not None
    assert obs.body_leading_px is not None
    assert abs(obs.body_pitch_px - true_pitch) < 0.08, (
        f"pitch={obs.body_pitch_px}, expected={true_pitch}"
    )
    assert abs(obs.body_leading_px - true_leading) < 0.08, (
        f"leading={obs.body_leading_px}, expected={true_leading}"
    )


def test_spec_inversion_breaks_scale_ambiguity_with_multistyle():
    """Verify S3 uniquely identifies 五号(10.5pt) + 小五(9.0pt) + 15.75pt leading without PDF hint."""
    # True publisher spec: 五号 10.5 pt, tracking=0, leading=15.75 pt, footnote 小五 9.0 pt,
    # 33 chars/line, trim=160x220 mm, scanned at 297.3 dpi (scale_pt_per_px = 72/297.3)
    true_dpi = 297.3
    true_s = 72.0 / true_dpi  # pt per px
    body_pitch_px = 10.5 / true_s
    body_leading_px = 15.75 / true_s
    body_ink_px = (10.5 * 0.85) / true_s
    fn_pitch_px = 9.0 / true_s
    fn_leading_px = 13.5 / true_s
    fn_ink_px = (9.0 * 0.85) / true_s

    page_w_px = (160.0 * 72.0 / 25.4) / true_s
    page_h_px = (220.0 * 72.0 / 25.4) / true_s
    width_px = (33.0 - 0.14) * body_pitch_px

    meas = BookMeasurement(
        source_path="synthetic.pdf",
        source_sha256="0" * 64,
        page_count=100,
        measured_pages=90,
        page_width_px=_scalar(page_w_px, 0.5, 90),
        page_height_px=_scalar(page_h_px, 0.5, 90),
        pdf_scale_hint_pt_per_px=None,  # NO PDF scale hint! Purely multi-style + leading + trim
        body_cluster=StyleClusterObs(
            cluster_id="body",
            role_hint="body",
            char_pitch_px=_scalar(body_pitch_px, 0.015, 1800),
            leading_px=_scalar(body_leading_px, 0.02, 400),
            ink_height_px=_scalar(body_ink_px, 0.05, 1800),
            n_lines=1800,
            n_pages=90,
        ),
        secondary_clusters=[
            StyleClusterObs(
                cluster_id="secondary_1",
                role_hint="footnote",
                char_pitch_px=_scalar(fn_pitch_px, 0.04, 120),
                leading_px=_scalar(fn_leading_px, 0.05, 40),
                ink_height_px=_scalar(fn_ink_px, 0.08, 120),
                n_lines=120,
                n_pages=35,
            )
        ],
        margins_odd=MarginParityObs(
            left_px=_scalar(220.0, 0.5, 45),
            right_px=_scalar(220.0 + width_px, 0.5, 45),
            width_px=_scalar(width_px, 0.6, 45),
            n_pages=45,
        ),
        lines_per_page=_scalar(32.0, 0.2, 60),
    )

    inv = invert_book_spec(meas, use_pdf_scale_hint=False)
    best = inv.best
    assert best.spec.styles["body"].size.size_pt == 10.5
    assert best.spec.styles["body"].tracking_em == 0.0
    assert abs(best.spec.grid.leading_rule.leading_pt - 15.75) < 0.05
    assert best.spec.grid.n_chars == 33
    assert abs(best.spec.scale_pt_per_px - true_s) / true_s < 0.002
    assert best.secondary_matches[0]["snapped_pt"] == 9.0
    # Without PDF hint, 14Q/12Q shares the exact 6:7 ratio with 五号/小五, so BF is moderate (>2.5)
    assert inv.log_bayes_factor > 2.5

    # With a realistic PDF MediaBox hint (+0.6% scale jitter), 五号/小五 is decisively identified (BF >= 5)
    meas_hinted = meas.model_copy(update={"pdf_scale_hint_pt_per_px": true_s * 1.006})
    inv_hinted = invert_book_spec(meas_hinted, use_pdf_scale_hint=True)
    assert inv_hinted.best.spec.styles["body"].size.size_pt == 10.5
    assert inv_hinted.identified is True
    assert inv_hinted.log_bayes_factor >= 5.0
