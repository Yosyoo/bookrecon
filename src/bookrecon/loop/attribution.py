"""S9 / M6: 5-class residual error attribution classifier (rules + optional VLM triptych escalation)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .residual import ResidualReport

ErrorCategory = Literal[
    "clean",
    "content",
    "degradation_weight",
    "geometry",
    "spec_exception",
    "missing_region",
]

_DISPATCH_MAP: dict[ErrorCategory, str] = {
    "clean": "none",
    "content": "S5_content_redecode",
    "degradation_weight": "S8_S4_degradation_weight",
    "geometry": "S7_joint_geometry",
    "spec_exception": "S3_S6_spec_exception",
    "missing_region": "S1_graphics_missing_region",
}


class AttributionDecision(BaseModel):
    category: ErrorCategory
    confidence: float = Field(ge=0.0, le=1.0)
    dispatch_solver: str
    scores: dict[str, float] = Field(default_factory=dict)
    vlm_escalated: bool = False
    rationale: str = ""
    targets: dict[str, Any] = Field(default_factory=dict)


VLMCallback = Callable[[Path, ResidualReport, dict[str, float]], tuple[ErrorCategory, str] | None]


def attribute_residuals(
    report: ResidualReport,
    *,
    triptych_path: Path | None = None,
    vlm_callback: VLMCallback | None = None,
    vlm_conf_threshold: float = 0.70,
) -> AttributionDecision:
    """Classify dominant residual error into 5 physical causes & select targeted solver.

    Categories (per technical_spec_v2.md S9):
      1. `geometry`: coherent regional/page translation, rotation, or curl
      2. `degradation_weight`: symmetric stroke halo across all lines (ink spread / PSF / weight)
      3. `missing_region`: unexplained dark scan ink outside all compiled line boxes
      4. `spec_exception`: isolated line(s) drifting vertically/horizontally or stretching vs rest of page
      5. `content`: localized single-slot shape substitution inside well-aligned lines
    """
    n_lines = max(1, len(report.line_stats))
    frac_outlier_lines = len(report.outlier_line_indices) / n_lines

    # 1. Geometry score: coherent multi-patch shift across the page (>= 0.85 px)
    geom_score = 0.0
    if report.patch_median_shift_px >= 0.70 and report.patch_shift_coherence >= 0.35:
        geom_score = min(
            1.5,
            0.55 * (report.patch_median_shift_px / 1.0) * max(0.5, report.patch_shift_coherence),
        )

    # 2. Degradation / font weight score: strong uniform-sign halo around ALL stroke edges
    #    WITHOUT large global geometry shift!
    deg_score = 0.0
    if abs(report.ring_mean_signed) >= 0.045 and report.ring_consistency >= 0.28:
        # Attenuate if global shift is large (a 2-px shift creates one-sided halos, though mean_signed~0)
        shift_guard = max(0.25, 1.0 - 0.30 * max(0.0, report.patch_median_shift_px - 0.7))
        deg_score = min(
            1.5,
            (abs(report.ring_mean_signed) / 0.08 + report.ring_consistency * 0.8) * 0.45 * shift_guard,
        )

    # 3. Missing region score: substantial unexplained ink completely outside compiled line boxes
    miss_score = 0.0
    if report.missing_regions:
        tot_miss_area = sum(m.area_px for m in report.missing_regions)
        max_miss = report.missing_regions[0].area_px
        if max_miss >= 120.0:
            miss_score = min(1.5, 0.50 + 0.35 * (tot_miss_area / 600.0))

    # 4. Spec / line-exception score: isolated line(s) offset or stretched while page is aligned
    spec_score = 0.0
    if report.outlier_line_indices and frac_outlier_lines <= 0.35 and report.patch_median_shift_px < 1.1:
        max_dev = max(report.max_line_offset_px, report.max_line_stretch_px)
        if max_dev >= 1.8:
            spec_score = min(1.5, 0.45 + 0.22 * (max_dev - 1.2))

    # 5. Content error score: localized slot shape anomaly on otherwise well-aligned lines
    content_score = 0.0
    if report.slot_anomalies and report.patch_median_shift_px < 1.0:
        # Exclude slots belonging to outlier-shifted lines (those are spec_exception, not content)
        outlier_set = set(report.outlier_line_indices)
        clean_line_anoms = [a for a in report.slot_anomalies if a.line_index not in outlier_set]
        if clean_line_anoms:
            best_a = max(clean_line_anoms, key=lambda a: a.slot_rms)
            # Strong single-slot contrast over line median AND balanced pos/neg (substitution) or strong spike
            contrast = best_a.slot_rms / max(best_a.line_median_rms, 0.04)
            if best_a.slot_rms >= 0.22 and contrast >= 1.85:
                # Penalize if uniform halo is clearly the global cause
                halo_guard = max(0.2, 1.0 - 0.8 * max(0.0, report.ring_consistency - 0.35))
                content_score = min(
                    1.5,
                    (0.45 + 0.30 * (best_a.slot_rms / 0.25) + 0.15 * min(contrast, 4.0)) * 0.55 * halo_guard,
                )

    raw_scores: dict[str, float] = {
        "geometry": round(geom_score, 4),
        "degradation_weight": round(deg_score, 4),
        "missing_region": round(miss_score, 4),
        "spec_exception": round(spec_score, 4),
        "content": round(content_score, 4),
    }

    ranked = sorted(raw_scores.items(), key=lambda kv: -kv[1])
    top_cat_str, top_val = ranked[0]
    sec_val = ranked[1][1]

    if top_val < 0.35 and report.rms_error < 0.10:
        return AttributionDecision(
            category="clean",
            confidence=0.95,
            dispatch_solver=_DISPATCH_MAP["clean"],
            scores=raw_scores,
            rationale="All residual signatures below threshold; page converged.",
        )

    top_cat: ErrorCategory = top_cat_str  # type: ignore[assignment]
    # Calibrated confidence from top score strength and margin over runner-up
    margin = top_val - sec_val
    conf = float(min(0.99, max(0.35, 0.50 + 0.35 * min(top_val, 1.0) + 0.35 * min(margin, 0.6))))

    vlm_used = False
    rationale = f"Rule attribution -> {top_cat} (score={top_val:.3f}, margin={margin:.3f})"

    # Optional VLM escalation on low-confidence ambiguous triptychs (never guesses coordinates!)
    if conf < vlm_conf_threshold and vlm_callback is not None and triptych_path is not None:
        vlm_res = vlm_callback(triptych_path, report, raw_scores)
        if vlm_res is not None:
            top_cat, vlm_reason = vlm_res
            vlm_used = True
            conf = max(conf, 0.78)
            rationale = f"VLM triptych escalation -> {top_cat}: {vlm_reason}"

    targets: dict[str, Any] = {}
    if top_cat == "spec_exception":
        targets["outlier_line_indices"] = report.outlier_line_indices
    elif top_cat == "content":
        outlier_set = set(report.outlier_line_indices)
        targets["slot_anomalies"] = [
            a.model_dump() for a in report.slot_anomalies if a.line_index not in outlier_set
        ][:10]
    elif top_cat == "missing_region":
        targets["missing_regions"] = [m.model_dump() for m in report.missing_regions[:5]]
    elif top_cat == "degradation_weight":
        targets["ring_mean_signed"] = report.ring_mean_signed
    elif top_cat == "geometry":
        targets["patch_median_shift_px"] = report.patch_median_shift_px

    return AttributionDecision(
        category=top_cat,
        confidence=round(conf, 4),
        dispatch_solver=_DISPATCH_MAP[top_cat],
        scores=raw_scores,
        vlm_escalated=vlm_used,
        rationale=rationale,
        targets=targets,
    )
