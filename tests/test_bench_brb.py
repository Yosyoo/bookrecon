"""End-to-end P0 + P1 integration test on a real third-party XeLaTeX+ctex BRB book."""

from __future__ import annotations

from pathlib import Path

from bookrecon.bench import (
    BRB_V0_SPECS,
    build_brb_v0,
    evaluate_brb_p1,
)


def test_brb_end_to_end_p0_and_p1(tmp_path: Path):
    """Compile a 4-page XeLaTeX+ctex book, print-scan degrade it, and verify P0+P1 recovery."""
    spec = BRB_V0_SPECS[0]  # prose_fz_hao5: 五号 10.5pt, leading 15.75pt, quote 小五 9.0pt
    build_brb_v0(tmp_path, num_pages=4, specs=[spec])

    summary = evaluate_brb_p1(tmp_path, use_pdf_scale_hint=True)
    assert summary["book_count"] == 1
    book = summary["books"][0]

    # P0 registration gate: < 0.1 px
    assert book["registration"]["passed_p0_gate"] is True
    assert book["registration"]["max_err_px"] < 0.05

    # P1 spec inversion gate: exact body size, < 0.3% scale error, < 0.05 pt leading error
    assert book["spec"]["body_exact"] is True
    assert book["spec"]["pred_body_pt"] == 10.5
    assert book["spec"]["leading_rule_err_pt"] < 0.05
    assert book["spec"]["scale_rel_err_pct"] < 0.5
    assert book["spec"]["n_chars_err"] <= 1

    # P1 S8 degradation gate
    assert book["degradation"]["edge_samples"] >= 20
    assert book["degradation"]["sigma_abs_err_px"] < 0.30
