"""Evaluation metrics for BRB (P0 registration, P1 spec + degradation, P2-P4 text/layout)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..forward import estimate_degradation, ideal_to_scan, scan_to_ideal
from ..measure import measure_book
from ..program import DegradationParams, GeometryField, SpecInversionResult
from ..spec import invert_book_spec


def evaluate_registration_roundtrip(
    warp_truth_path: str | Path,
    *,
    n_grid: int = 15,
) -> dict[str, float]:
    """Measure exact forward-inverse coordinate registration accuracy (P0 gate: < 0.1 px)."""
    data = json.loads(Path(warp_truth_path).read_text(encoding="utf-8"))
    errs: list[float] = []
    for p in data["pages"]:
        field = GeometryField.model_validate(p["geometry"])
        xs = np.linspace(10.0, field.page_width_bp - 10.0, n_grid)
        ys = np.linspace(10.0, field.page_height_bp - 10.0, n_grid)
        xx, yy = np.meshgrid(xs, ys)
        pts_bp = np.column_stack([xx.ravel(), yy.ravel()])
        pts_px = ideal_to_scan(pts_bp, field)
        rec_bp = scan_to_ideal(pts_px, field)
        rec_px = ideal_to_scan(rec_bp, field)
        dist = np.linalg.norm(pts_px - rec_px, axis=1)
        errs.extend(dist.tolist())
    arr = np.asarray(errs, dtype=np.float64)
    return {
        "mean_err_px": round(float(np.mean(arr)), 6),
        "p95_err_px": round(float(np.percentile(arr, 95)), 6),
        "max_err_px": round(float(np.max(arr)), 6),
        "passed_p0_gate": float(np.max(arr)) < 0.1,
    }


def evaluate_spec_inversion(
    result: SpecInversionResult,
    truth_spec: dict[str, Any],
    warp_truth: dict[str, Any],
) -> dict[str, Any]:
    """Score S3 discrete specification inversion against known ground truth (P1 gates)."""
    best = result.best
    pred_body_pt = best.spec.styles["body"].size.size_pt
    true_body_pt = float(truth_spec["body_size_pt"])
    body_exact = abs(pred_body_pt - true_body_pt) < 0.05

    pred_lead_pt = best.spec.grid.leading_rule.leading_pt
    true_lead_pt = float(truth_spec["body_leading_pt"])
    leading_rule_err_pt = abs(pred_lead_pt - true_lead_pt)
    implied_leading_err_pt = (
        abs(best.implied_leading_pt - true_lead_pt)
        if best.implied_leading_pt is not None
        else float("nan")
    )

    # True mean scale_pt_per_px across the scanned pages
    true_scales = [
        1.0 / float(p["geometry"]["similarity"]["scale_px_per_pt"]) for p in warp_truth["pages"]
    ]
    true_scale = float(np.median(true_scales))
    scale_rel_err = abs(best.spec.scale_pt_per_px - true_scale) / true_scale

    # Grid width check
    true_n = int(truth_spec["n_chars_target"])
    pred_n = best.spec.grid.n_chars
    n_chars_err = abs(pred_n - true_n)

    # Secondary style check (if detected)
    true_sec_pt = float(truth_spec["secondary_size_pt"])
    sec_exact: bool | None = None
    if best.secondary_matches:
        sec_exact = any(abs(m["snapped_pt"] - true_sec_pt) < 0.05 for m in best.secondary_matches)

    passed_spec = (
        body_exact
        and scale_rel_err < 0.003
        and leading_rule_err_pt < 0.05
    )

    return {
        "body_exact": body_exact,
        "pred_body_pt": pred_body_pt,
        "true_body_pt": true_body_pt,
        "pred_body_name": best.spec.styles["body"].size.name,
        "pred_tracking_em": best.spec.styles["body"].tracking_em,
        "pred_leading_rule_pt": pred_lead_pt,
        "implied_leading_pt": best.implied_leading_pt,
        "true_leading_pt": true_lead_pt,
        "leading_rule_err_pt": round(leading_rule_err_pt, 4),
        "implied_leading_err_pt": round(implied_leading_err_pt, 4),
        "pred_scale_pt_per_px": best.spec.scale_pt_per_px,
        "true_scale_pt_per_px": round(true_scale, 7),
        "scale_rel_err_pct": round(scale_rel_err * 100.0, 4),
        "pred_n_chars": pred_n,
        "true_n_chars": true_n,
        "n_chars_err": n_chars_err,
        "secondary_exact": sec_exact,
        "identified": result.identified,
        "log_bayes_factor": result.log_bayes_factor,
        "passed_p1_spec_gate": passed_spec,
    }


def evaluate_degradation_recovery(
    est: DegradationParams,
    truth: DegradationParams,
) -> dict[str, Any]:
    """Compare S8 estimated degradation parameters against ground truth."""
    return {
        "est_sigma_px": est.sigma_px,
        "true_sigma_px": truth.sigma_px,
        "sigma_abs_err_px": round(abs(est.sigma_px - truth.sigma_px), 4),
        "est_paper_level": est.paper_level,
        "true_paper_level": truth.paper_level,
        "paper_abs_err": round(abs(est.paper_level - truth.paper_level), 2),
        "est_ink_level": est.ink_level,
        "true_ink_level": truth.ink_level,
        "ink_abs_err": round(abs(est.ink_level - truth.ink_level), 2),
        "est_noise_sigma": est.noise_sigma,
        "true_noise_sigma": truth.noise_sigma,
        "noise_abs_err": round(abs(est.noise_sigma - truth.noise_sigma), 3),
        "edge_samples": est.edge_samples,
    }


def evaluate_brb_p1(
    bench_dir: str | Path,
    *,
    use_pdf_scale_hint: bool = True,
) -> dict[str, Any]:
    """Run full P0 + P1 evaluation (registration, S2, S3, S8) across all books in a BRB directory."""
    root = Path(bench_dir)
    index = json.loads((root / "index.json").read_text(encoding="utf-8"))
    per_book: list[dict[str, Any]] = []

    for b in index["books"]:
        book_id = b["book_id"]
        scanned_pdf = Path(b["scanned_pdf"])
        warp_path = Path(b["warp_truth_json"])
        warp_truth = json.loads(warp_path.read_text(encoding="utf-8"))
        truth_spec = b["spec"]

        # P0: registration roundtrip
        reg = evaluate_registration_roundtrip(warp_path)

        # P1-a: S2 subpixel measurement + S3 discrete spec inversion
        meas = measure_book(scanned_pdf)
        inv = invert_book_spec(meas, use_pdf_scale_hint=use_pdf_scale_hint)
        spec_eval = evaluate_spec_inversion(inv, truth_spec, warp_truth)

        # P1-b: S8 degradation estimation (on first 4 scanned pages)
        scan_dir = scanned_pdf.parent / "scan_pages"
        sample_pngs = sorted(scan_dir.glob("page-*.png"))[:4]
        pages_arr = [np.asarray(Image.open(p).convert("L"), dtype=np.uint8) for p in sample_pngs]
        deg_est = estimate_degradation(pages_arr)
        deg_truth = DegradationParams.model_validate(warp_truth["degradation_truth"])
        deg_eval = evaluate_degradation_recovery(deg_est, deg_truth)

        per_book.append(
            {
                "book_id": book_id,
                "genre": b["genre"],
                "split": b["split"],
                "registration": reg,
                "spec": spec_eval,
                "degradation": deg_eval,
                "measurement_summary": {
                    "measured_pages": meas.measured_pages,
                    "body_pitch_px": meas.body_cluster.char_pitch_px.model_dump()
                    if meas.body_cluster
                    else None,
                    "body_leading_px": meas.body_cluster.leading_px.model_dump()
                    if (meas.body_cluster and meas.body_cluster.leading_px)
                    else None,
                    "n_secondary_clusters": len(meas.secondary_clusters),
                },
            }
        )

    n_books = max(1, len(per_book))
    summary = {
        "benchmark": index.get("benchmark", "BRB"),
        "book_count": len(per_book),
        "use_pdf_scale_hint": use_pdf_scale_hint,
        "p0_max_reg_err_px": round(max(b["registration"]["max_err_px"] for b in per_book), 6),
        "p1_spec_acc": round(
            sum(1 for b in per_book if b["spec"]["passed_p1_spec_gate"]) / n_books, 4
        ),
        "p1_body_size_acc": round(
            sum(1 for b in per_book if b["spec"]["body_exact"]) / n_books, 4
        ),
        "p1_mean_scale_rel_err_pct": round(
            float(np.mean([b["spec"]["scale_rel_err_pct"] for b in per_book])), 4
        ),
        "p1_mean_leading_err_pt": round(
            float(np.mean([b["spec"]["implied_leading_err_pt"] for b in per_book])), 4
        ),
        "p1_mean_sigma_err_px": round(
            float(np.mean([b["degradation"]["sigma_abs_err_px"] for b in per_book])), 4
        ),
        "books": per_book,
    }
    return summary
