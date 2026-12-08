"""S9 / M6: MDL-gated closed-loop refinement driver + loop.jsonl & review.html report."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from ..forward.joint_geom import estimate_joint_geometry
from ..program import DegradationParams, GeometryField
from ..util import write_json
from .attribution import AttributionDecision, VLMCallback, attribute_residuals
from .residual import (
    analyze_page_residuals,
    compute_mdl_objective,
    predict_scan_page,
    save_residual_triptych,
)


class LoopIterationLog(BaseModel):
    round: int
    mdl_before: float
    mdl_after: float
    huber_before: float
    huber_after: float
    attribution: AttributionDecision
    accepted: bool
    action_summary: str
    triptych_path: str | None = None


class LoopResult(BaseModel):
    page_number: int
    converged: bool
    rounds_executed: int
    initial_mdl: float
    final_mdl: float
    mdl_reduction: float
    final_field: GeometryField
    final_degradation: DegradationParams
    iterations: list[LoopIterationLog] = Field(default_factory=list)
    review_html_path: str | None = None


def _bspline_bending_energy(field: GeometryField) -> float:
    if field.bspline is None:
        return 0.0
    dx = np.asarray(field.bspline.dx_px, dtype=np.float64)
    dy = np.asarray(field.bspline.dy_px, dtype=np.float64)
    return float(
        0.02 * (np.sum(np.diff(dx, axis=0) ** 2) + np.sum(np.diff(dx, axis=1) ** 2))
        + 0.02 * (np.sum(np.diff(dy, axis=0) ** 2) + np.sum(np.diff(dy, axis=1) ** 2))
    )


def _optimize_degradation_params(
    ideal_gray: np.ndarray,
    scan_gray: np.ndarray,
    field: GeometryField,
    init_deg: DegradationParams,
) -> DegradationParams:
    """Coordinate search on (delta_px, sigma_px, ink_level, paper_level) minimizing Huber pixel loss."""
    best = init_deg
    best_pred = predict_scan_page(ideal_gray, field, best)
    best_loss = compute_mdl_objective(scan_gray, best_pred)["huber_loss"]

    # 1. Search ink spread delta_px (coarse then fine)
    for step_grid in (
        [-0.35, -0.20, -0.10, 0.0, 0.10, 0.20, 0.35, 0.50],
        [-0.08, -0.04, 0.04, 0.08],
    ):
        base_d = best.delta_px
        cands = [float(np.clip(base_d + d if len(step_grid) == 4 else d, -1.0, 1.5)) for d in step_grid]
        for d in cands:
            trial = best.model_copy(update={"delta_px": round(d, 4)})
            loss = compute_mdl_objective(scan_gray, predict_scan_page(ideal_gray, field, trial))["huber_loss"]
            if loss < best_loss - 1e-6:
                best_loss = loss
                best = trial

    # 2. Search PSF sigma_px around current estimate
    for ds in (-0.30, -0.15, 0.15, 0.30, -0.07, 0.07):
        s_cand = float(np.clip(best.sigma_px + ds, 0.15, 3.5))
        trial = best.model_copy(update={"sigma_px": round(s_cand, 4)})
        loss = compute_mdl_objective(scan_gray, predict_scan_page(ideal_gray, field, trial))["huber_loss"]
        if loss < best_loss - 1e-6:
            best_loss = loss
            best = trial

    # 3. Tone calibration (ink_level & paper_level)
    for d_ink in (-15.0, -7.0, 7.0, 15.0):
        trial = best.model_copy(update={"ink_level": round(float(np.clip(best.ink_level + d_ink, 0.0, 160.0)), 2)})
        loss = compute_mdl_objective(scan_gray, predict_scan_page(ideal_gray, field, trial))["huber_loss"]
        if loss < best_loss - 1e-6:
            best_loss = loss
            best = trial

    return best


def _write_review_html(result: LoopResult, output_html: Path) -> None:
    rows_html = []
    for it in result.iterations:
        img_tag = ""
        if it.triptych_path and Path(it.triptych_path).is_file():
            rel = Path(it.triptych_path).name
            img_tag = f'<img src="{rel}" style="width:100%;border:1px solid #ddd;" />'
        status = "ACCEPTED" if it.accepted else "REJECTED (MDL guard)"
        rows_html.append(
            f"""
            <section style="margin-bottom:24px;padding:12px;border:1px solid #ccc;border-radius:6px;">
              <h3>Round {it.round}: {it.attribution.category} ({status})</h3>
              <p><b>Solver:</b> {it.attribution.dispatch_solver} |
                 <b>Confidence:</b> {it.attribution.confidence:.2f} |
                 <b>MDL:</b> {it.mdl_before:.2f} &rarr; {it.mdl_after:.2f} |
                 <b>Huber:</b> {it.huber_before:.5f} &rarr; {it.huber_after:.5f}</p>
              <p><b>Action:</b> {it.action_summary}</p>
              <p><b>Rationale:</b> {it.attribution.rationale}</p>
              {img_tag}
            </section>
            """
        )
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>BookRecon v2 S9 Closed-Loop Review - Page {result.page_number}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1200px;margin:20px auto;padding:0 16px;}}</style>
</head><body>
<h1>BookRecon v2 Residual Attribution Closed-Loop Review (Page {result.page_number})</h1>
<p>Converged: <b>{result.converged}</b> | Rounds: {result.rounds_executed} |
   MDL: {result.initial_mdl:.2f} &rarr; {result.final_mdl:.2f} (&Delta; = {result.mdl_reduction:+.2f})</p>
<p>Triptych legend: <b>Left</b> = Observed Scan | <b>Middle</b> = Forward Prediction | <b>Right</b> = Residual (Red = Missing Ink, Blue = Extra Ink)</p>
{''.join(rows_html)}
</body></html>"""
    output_html.write_text(html, encoding="utf-8")


def refine_page_closed_loop(
    ideal_gray: np.ndarray,
    scan_gray: np.ndarray,
    init_field: GeometryField,
    init_degradation: DegradationParams,
    line_boxes_px: list[tuple[float, float, float, float]],
    pitch_px: float,
    output_dir: str | Path,
    *,
    page_number: int = 1,
    max_rounds: int = 3,
    content_fixer: Callable[[list[dict[str, Any]]], np.ndarray | None] | None = None,
    spec_fixer: Callable[[list[int]], tuple[np.ndarray, float] | None] | None = None,
    vlm_callback: VLMCallback | None = None,
) -> LoopResult:
    """Run S9 / M6 residual-attribution closed loop with strict MDL acceptance guard (<= 3 rounds)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cur_ideal = ideal_gray
    cur_field = init_field
    cur_deg = init_degradation
    exception_bits = 0.0

    pred0 = predict_scan_page(cur_ideal, cur_field, cur_deg)
    mdl0 = compute_mdl_objective(
        scan_gray, pred0, exception_bits=exception_bits, bspline_energy=_bspline_bending_energy(cur_field)
    )
    initial_mdl = mdl0["total_mdl"]
    cur_mdl = initial_mdl
    cur_huber = mdl0["huber_loss"]

    iterations: list[LoopIterationLog] = []
    converged = False
    loop_log_path = out / "loop.jsonl"
    log_lines: list[str] = []

    for rnd in range(1, max_rounds + 1):
        pred = predict_scan_page(cur_ideal, cur_field, cur_deg)
        trip_path = save_residual_triptych(scan_gray, pred, out / f"round-{rnd}-triptych.png")
        report = analyze_page_residuals(scan_gray, pred, line_boxes_px, pitch_px)
        decision = attribute_residuals(report, triptych_path=trip_path, vlm_callback=vlm_callback)

        if decision.category == "clean":
            converged = True
            it = LoopIterationLog(
                round=rnd,
                mdl_before=cur_mdl,
                mdl_after=cur_mdl,
                huber_before=cur_huber,
                huber_after=cur_huber,
                attribution=decision,
                accepted=True,
                action_summary="Page converged; no further updates required.",
                triptych_path=str(trip_path),
            )
            iterations.append(it)
            log_lines.append(json.dumps(it.model_dump(), ensure_ascii=False))
            break

        # Dispatch solver according to attribution category
        cand_ideal = cur_ideal
        cand_field = cur_field
        cand_deg = cur_deg
        cand_exc_bits = exception_bits
        action = ""

        if decision.category == "geometry":
            jg = estimate_joint_geometry(cur_ideal, scan_gray, cur_field, rounds=2)
            cand_field = jg.field
            action = f"S7 joint geometry: rms {jg.initial_rms_px:.3f}->{jg.final_rms_px:.3f} px (n={jg.n_correspondences})"
        elif decision.category == "degradation_weight":
            cand_deg = _optimize_degradation_params(cur_ideal, scan_gray, cur_field, cur_deg)
            action = (
                f"S8 degradation refit: delta {cur_deg.delta_px:+.2f}->{cand_deg.delta_px:+.2f}, "
                f"sigma {cur_deg.sigma_px:.2f}->{cand_deg.sigma_px:.2f}"
            )
        elif decision.category == "spec_exception" and spec_fixer is not None:
            fix = spec_fixer(decision.targets.get("outlier_line_indices", []))
            if fix is not None:
                cand_ideal, add_bits = fix
                cand_exc_bits = exception_bits + add_bits
                action = f"S6 spec exception applied on lines {decision.targets.get('outlier_line_indices', [])} (+{add_bits} bits)"
            else:
                action = "S6 spec exception flagged for review (no auto-fix improvement)"
        elif decision.category == "content" and content_fixer is not None:
            fixed_img = content_fixer(decision.targets.get("slot_anomalies", []))
            if fixed_img is not None:
                cand_ideal = fixed_img
                action = f"S5 targeted content re-decode on {len(decision.targets.get('slot_anomalies', []))} slot(s)"
            else:
                action = "S5 content anomaly queued for review"
        else:
            action = f"Queued {decision.category} for review (zero text-area raster policy)"

        # Evaluate candidate under strict MDL acceptance criterion
        cand_pred = predict_scan_page(cand_ideal, cand_field, cand_deg)
        cand_mdl_dict = compute_mdl_objective(
            scan_gray,
            cand_pred,
            exception_bits=cand_exc_bits,
            bspline_energy=_bspline_bending_energy(cand_field),
        )
        new_mdl = cand_mdl_dict["total_mdl"]
        new_huber = cand_mdl_dict["huber_loss"]
        accepted = new_mdl < cur_mdl - 1e-3

        it = LoopIterationLog(
            round=rnd,
            mdl_before=cur_mdl,
            mdl_after=new_mdl,
            huber_before=cur_huber,
            huber_after=new_huber,
            attribution=decision,
            accepted=accepted,
            action_summary=action,
            triptych_path=str(trip_path),
        )
        iterations.append(it)
        log_lines.append(json.dumps(it.model_dump(), ensure_ascii=False))

        if accepted:
            cur_ideal = cand_ideal
            cur_field = cand_field
            cur_deg = cand_deg
            exception_bits = cand_exc_bits
            cur_mdl = new_mdl
            cur_huber = new_huber
        else:
            # Stop early if attributed solver couldn't reduce MDL
            break

    # Save final post-loop triptych
    final_pred = predict_scan_page(cur_ideal, cur_field, cur_deg)
    save_residual_triptych(scan_gray, final_pred, out / "final-triptych.png")
    loop_log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    review_html = out / "review.html"
    res = LoopResult(
        page_number=page_number,
        converged=converged,
        rounds_executed=len(iterations),
        initial_mdl=round(initial_mdl, 4),
        final_mdl=round(cur_mdl, 4),
        mdl_reduction=round(initial_mdl - cur_mdl, 4),
        final_field=cur_field,
        final_degradation=cur_deg,
        iterations=iterations,
        review_html_path=str(review_html),
    )
    _write_review_html(res, review_html)
    write_json(out / "loop-result.json", res.model_dump())
    return res
