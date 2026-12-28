"""Multi-scale error attribution engine routing residuals to Book, Template, Page, Region, or Solver (V17.4).

Transforms raw verification telemetry and character-level error signatures into structured
`AttributedError` reports so visual feedback acts at the true causal layer instead of blindly
patching individual page bodies.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any, Literal

from pydantic import BaseModel, Field

from .char_metrology import CharErrorSignature

ErrorScope = Literal["book", "template", "page", "region", "solver", "content"]
ErrorRoute = Literal[
    "book_design",
    "template_calibration",
    "vlm_semantic_repair",
    "constraint_solver",
    "font_reselection",
    "asset_reextraction",
]


class AttributedError(BaseModel):
    """One structured, actionable error diagnosis with explicit causal scope and routing."""

    scope: ErrorScope
    target: str
    error_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    route: ErrorRoute
    affected_regions: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)
    recommendation: str = ""


class BookAttributionReport(BaseModel):
    """Aggregated multi-scale error attribution across book, template, page, and region scopes."""

    book_errors: list[AttributedError] = Field(default_factory=list)
    template_errors: dict[str, list[AttributedError]] = Field(default_factory=dict)
    page_errors: dict[int, list[AttributedError]] = Field(default_factory=dict)

    def all_errors(self) -> list[AttributedError]:
        out = list(self.book_errors)
        for errs in self.template_errors.values():
            out.extend(errs)
        for errs in self.page_errors.values():
            out.extend(errs)
        return out


def attribute_page_errors(
    tel: dict[str, Any],
    *,
    template_id: str | None = None,
    char_signature: CharErrorSignature | None = None,
) -> list[AttributedError]:
    """Attribute verification errors for a single page to their causal layer and handler."""
    pnum = int(tel.get("page_number", 0))
    target_page = f"page:{pnum}"
    errors: list[AttributedError] = []

    # 0. Template matching confidence / mismatch attribution
    if tel.get("template_match_is_unknown") or (
        tel.get("template_match_confidence") is not None
        and float(tel.get("template_match_confidence", 1.0)) < 0.35
    ):
        errors.append(
            AttributedError(
                scope="template",
                target=template_id or target_page,
                error_type="template_mismatch",
                confidence=0.86,
                route="template_calibration",
                evidence={
                    "template_id": template_id,
                    "template_match_confidence": tel.get("template_match_confidence"),
                    "template_match_is_unknown": tel.get("template_match_is_unknown"),
                },
                recommendation="Re-match page to discovered templates or register a dedicated PageTemplate.",
            )
        )

    # 1. Hard completeness & structural integrity
    is_intentional_blank = bool(
        tel.get("is_blank_page")
        or tel.get("layout_mode") == "blank"
        or tel.get("semantic_role") == "blank"
    )
    if tel.get("compiled_via_fallback") or not tel.get("compiled"):
        errors.append(
            AttributedError(
                scope="page",
                target=target_page,
                error_type="diagnostic_fallback_or_uncompiled",
                confidence=1.0,
                route="vlm_semantic_repair",
                evidence={"compiled": tel.get("compiled"), "fallback": tel.get("compiled_via_fallback")},
                recommendation="Re-compose page from scan with structured IR/plan repair; never treat fallback as valid.",
            )
        )

    if (tel.get("image_xobjects") or 0) > 0:
        errors.append(
            AttributedError(
                scope="page",
                target=target_page,
                error_type="raster_xobject_leak",
                confidence=1.0,
                route="asset_reextraction",
                evidence={"image_xobjects": tel.get("image_xobjects")},
                recommendation="Re-vectorize offending figure/logo asset; zero raster XObjects allowed.",
            )
        )

    if tel.get("missing_figures") or float(tel.get("figure_recall", 1.0)) < 1.0:
        errors.append(
            AttributedError(
                scope="page",
                target=target_page,
                error_type="figure_missing",
                confidence=0.98,
                route="vlm_semantic_repair",
                evidence={
                    "missing_figures": tel.get("missing_figures") or [],
                    "figure_recall": tel.get("figure_recall"),
                },
                recommendation="Bind missing figure asset reference(s) and verify caption grouping.",
            )
        )

    if tel.get("missing_tables"):
        errors.append(
            AttributedError(
                scope="page",
                target=target_page,
                error_type="table_missing",
                confidence=0.96,
                route="vlm_semantic_repair",
                evidence={"missing_tables": tel.get("missing_tables")},
                recommendation="Restore missing table block from 2D table builder / sub-inspector.",
            )
        )

    if float(tel.get("formula_recall", 1.0)) < 1.0 or tel.get("missing_formulas"):
        errors.append(
            AttributedError(
                scope="page",
                target=target_page,
                error_type="formula_missing",
                confidence=0.92,
                route="vlm_semantic_repair",
                evidence={
                    "formula_recall": tel.get("formula_recall"),
                    "missing_formulas": tel.get("missing_formulas") or [],
                },
                recommendation="Restore missing display/inline LaTeX formula(s) via MiTeX.",
            )
        )

    cjk_rec = float(tel.get("cjk_recall", 1.0))
    fragment_issues = tel.get("fragment_issues") or []
    if fragment_issues or (not is_intentional_blank and (cjk_rec < 0.96 or tel.get("missing_lines"))):
        errors.append(
            AttributedError(
                scope="content",
                target=target_page,
                error_type="content_loss",
                confidence=0.95,
                route="vlm_semantic_repair",
                evidence={"cjk_recall": cjk_rec, "missing_lines_count": len(tel.get("missing_lines") or []),
                          "fragment_issues": fragment_issues},
                recommendation="Check omitted or repeated source passages without altering intact blocks.",
            )
        )

    # 2. Pagination / vertical overflow attribution
    page_count = int(tel.get("page_count", 1) or 1)
    overflow_pt = float(tel.get("overflow_pt", 0.0) or 0.0)
    if page_count > 1:
        # Small overflow (<= 48pt, ~1-3 lines) is primarily a solver / template spacing budget problem;
        # large overflow (> 48pt) usually indicates wrong page template, inflated figure, or duplicated content.
        if 0.0 < overflow_pt <= 48.0:
            errors.append(
                AttributedError(
                    scope="solver",
                    target=target_page,
                    error_type="mild_vertical_overflow",
                    confidence=0.90,
                    route="constraint_solver",
                    evidence={"page_count": page_count, "overflow_pt": overflow_pt},
                    recommendation="Run bounded vertical-budget solver (leading/block-gap within uncertainty bounds).",
                )
            )
        else:
            errors.append(
                AttributedError(
                    scope="template" if template_id else "page",
                    target=template_id or target_page,
                    error_type="severe_vertical_overflow",
                    confidence=0.92,
                    route="template_calibration" if template_id else "vlm_semantic_repair",
                    evidence={"page_count": page_count, "overflow_pt": overflow_pt},
                    recommendation="Inspect page template density (e.g. TOC/code/tabular spacing) or structural bloat.",
                )
            )

    # 3. Layout & local-region geometry attribution
    layout = tel.get("layout") if isinstance(tel.get("layout"), dict) else None
    if layout:
        pitch_d = layout.get("pitch_delta_pt")
        if pitch_d is not None and abs(float(pitch_d)) >= 0.65:
            errors.append(
                AttributedError(
                    scope="template" if template_id else "solver",
                    target=template_id or target_page,
                    error_type="leading_pitch_drift",
                    confidence=0.88,
                    route="template_calibration" if template_id else "constraint_solver",
                    evidence={"pitch_delta_pt": float(pitch_d), "pitch_pairs": layout.get("pitch_pairs", 0)},
                    recommendation="Adjust leading parameter directly from measured baseline pitch residual.",
                )
            )

        brk_err = layout.get("line_break_error_rate")
        elig = int(layout.get("eligible_breaks", 0) or 0)
        if elig >= 3 and brk_err is not None and float(brk_err) >= 0.20:
            errors.append(
                AttributedError(
                    scope="solver",
                    target=target_page,
                    error_type="body_width_or_linebreak",
                    confidence=0.84,
                    route="constraint_solver",
                    evidence={"line_break_error_rate": float(brk_err), "eligible_breaks": elig},
                    recommendation="Optimize tracking and unlocked body frame width within measured uncertainty.",
                )
            )

        # Region-level attribution (distinguishes rigid shift vs internal spacing drift)
        local_regions = layout.get("local_regions") or []
        shift_signs: list[float] = []
        for lr in local_regions:
            if not isinstance(lr, dict) or not lr.get("displacement_reliable"):
                continue
            rid = str(lr.get("region_id", ""))
            kind = str(lr.get("displacement_kind", ""))
            dy = lr.get("dy_pt")
            drift = lr.get("within_region_dy_drift_pt")
            if dy is not None:
                shift_signs.append(float(dy))
            if kind == "spacing_drift" and drift is not None and abs(float(drift)) >= 4.0:
                errors.append(
                    AttributedError(
                        scope="region",
                        target=f"{target_page}:{rid}",
                        error_type="local_region_spacing_drift",
                        confidence=0.86,
                        route="constraint_solver",
                        affected_regions=[rid],
                        evidence={"within_region_dy_drift_pt": float(drift), "pitch_delta_pt": lr.get("pitch_delta_pt")},
                        recommendation=f"Recalibrate local region {rid} line pitch without altering global book leading.",
                    )
                )
            elif kind in ("rigid_shift", "mixed_shift_and_spacing") and dy is not None and abs(float(dy)) >= 6.0:
                errors.append(
                    AttributedError(
                        scope="region",
                        target=f"{target_page}:{rid}",
                        error_type="local_region_shift",
                        confidence=0.82,
                        route="vlm_semantic_repair",
                        affected_regions=[rid],
                        evidence={"dx_pt": lr.get("dx_pt"), "dy_pt": float(dy), "kind": kind},
                        recommendation=f"Check ordering, separator spacing, or grouping above region {rid}.",
                    )
                )
        # Opposite-direction shifts on the same page strongly indicate page structure/order issue, NOT global leading!
        if len(shift_signs) >= 2 and min(shift_signs) < -5.0 and max(shift_signs) > 5.0:
            errors.append(
                AttributedError(
                    scope="page",
                    target=target_page,
                    error_type="opposite_region_shifts",
                    confidence=0.88,
                    route="vlm_semantic_repair",
                    evidence={"region_dy_pt": shift_signs},
                    recommendation="Fix inter-block spacing, missing divider, or reading order; keep book leading intact.",
                )
            )

    # 4. Character-level residual signature diagnosis (GPT Section 11.2)
    if char_signature is not None and char_signature.sample_count >= 12:
        if char_signature.uniform_dx_pt is not None and abs(char_signature.uniform_dx_pt) >= 3.5:
            errors.append(
                AttributedError(
                    scope="template" if template_id else "book",
                    target=template_id or "book.margins",
                    error_type="frame_origin_shift",
                    confidence=0.85,
                    route="book_design",
                    evidence={"uniform_dx_pt": char_signature.uniform_dx_pt},
                    recommendation="Adjust inner/outer margin origin to eliminate uniform horizontal character offset.",
                )
            )
        if char_signature.intra_line_dx_slope is not None and abs(char_signature.intra_line_dx_slope) >= 0.015:
            errors.append(
                AttributedError(
                    scope="book",
                    target="book.typography",
                    error_type="tracking_or_font_width_drift",
                    confidence=0.83,
                    route="constraint_solver",
                    evidence={"intra_line_dx_slope": char_signature.intra_line_dx_slope},
                    recommendation="Calibrate character tracking or re-verify body font advance width.",
                )
            )
        if char_signature.first_line_extra_dx_pt is not None and abs(char_signature.first_line_extra_dx_pt) >= 4.0:
            errors.append(
                AttributedError(
                    scope="page",
                    target=target_page,
                    error_type="paragraph_indent_error",
                    confidence=0.84,
                    route="vlm_semantic_repair",
                    evidence={"first_line_extra_dx_pt": char_signature.first_line_extra_dx_pt},
                    recommendation="Verify 2em vs 0em paragraph first-line indentation on affected paragraphs.",
                )
            )
        if char_signature.latin_abs_dx_excess_pt is not None and char_signature.latin_abs_dx_excess_pt >= 3.0:
            errors.append(
                AttributedError(
                    scope="book",
                    target="book.latin_font",
                    error_type="latin_font_metrics_mismatch",
                    confidence=0.80,
                    route="font_reselection",
                    evidence={"latin_abs_dx_excess_pt": char_signature.latin_abs_dx_excess_pt},
                    recommendation="Re-select Latin companion font to match scanned advance widths.",
                )
            )

    return errors


def attribute_book_errors(
    page_telemetries: list[dict[str, Any]],
    *,
    page_to_template: dict[int, str] | None = None,
    char_signatures_by_page: dict[int, CharErrorSignature] | None = None,
) -> BookAttributionReport:
    """Aggregate per-page telemetry into book-scale, template-scale, and page-scale attributions."""
    p2t = page_to_template or {}
    sigs = char_signatures_by_page or {}
    report = BookAttributionReport()

    for tel in page_telemetries:
        pnum = int(tel.get("page_number", 0))
        report.page_errors[pnum] = attribute_page_errors(
            tel,
            template_id=p2t.get(pnum),
            char_signature=sigs.get(pnum),
        )

    # Book-scale consensus: systematic pitch or horizontal origin shift across >= 2 pages with >= 75% sign agreement
    all_pitch: list[float] = []
    all_dx: list[float] = []
    by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Only ordinary prose/body pages vote on book-wide body pitch & margins!
    # Title, blank, TOC, and anchored frontmatter pages have distinct framing and MUST NOT pollute body consensus.
    _NON_BODY_MODES = frozenset({"blank", "anchored", "grid"})
    for tel in page_telemetries:
        pnum = int(tel.get("page_number", 0))
        tid = p2t.get(pnum)
        if tid:
            by_template[tid].append(tel)
        lay = tel.get("layout") if isinstance(tel.get("layout"), dict) else None
        is_body_voter = (
            str(tel.get("layout_mode") or "flow") not in _NON_BODY_MODES
            and not bool(tel.get("compiled_via_fallback"))
        )
        if lay and not lay.get("overflow_comparable_only") and is_body_voter:
            if lay.get("pitch_delta_pt") is not None:
                all_pitch.append(float(lay["pitch_delta_pt"]))
            sig = sigs.get(pnum)
            if sig is not None and sig.uniform_dx_pt is not None and sig.sample_count >= 12:
                all_dx.append(float(sig.uniform_dx_pt))

    if len(all_pitch) >= 2:
        med_p = float(median(all_pitch))
        agree = sum(1 for v in all_pitch if v * med_p > 0) / len(all_pitch)
        if abs(med_p) >= 0.35 and agree >= 0.75:
            report.book_errors.append(
                AttributedError(
                    scope="book",
                    target="book.body_leading",
                    error_type="systematic_book_pitch_drift",
                    confidence=round(min(0.98, 0.75 + 0.2 * agree), 3),
                    route="book_design",
                    evidence={"median_pitch_delta_pt": round(med_p, 3), "pages": len(all_pitch), "sign_agreement": round(agree, 3)},
                    recommendation="Update book-wide `BODY_LEADING` rather than per-page leading overrides.",
                )
            )

    if len(all_dx) >= 2:
        med_dx = float(median(all_dx))
        agree = sum(1 for v in all_dx if v * med_dx > 0) / len(all_dx)
        if abs(med_dx) >= 3.0 and agree >= 0.75:
            report.book_errors.append(
                AttributedError(
                    scope="book",
                    target="book.margins",
                    error_type="systematic_book_margin_shift",
                    confidence=round(min(0.96, 0.72 + 0.2 * agree), 3),
                    route="book_design",
                    evidence={"median_dx_pt": round(med_dx, 2), "pages": len(all_dx), "sign_agreement": round(agree, 3)},
                    recommendation="Recalibrate book-wide mirrored margin origin in `GlobalDesign`.",
                )
            )

    # Template-scale consensus: shared pitch drift or repeated overflow across pages of ONE template
    for tid, tels in by_template.items():
        if len(tels) < 2:
            continue
        t_errs: list[AttributedError] = []
        ov_pages = [int(t["page_number"]) for t in tels if int(t.get("page_count", 1) or 1) > 1]
        if len(ov_pages) / len(tels) >= 0.60:
            t_errs.append(
                AttributedError(
                    scope="template",
                    target=tid,
                    error_type="template_systematic_overflow",
                    confidence=0.92,
                    route="template_calibration",
                    evidence={"overflow_pages": ov_pages, "template_pages": len(tels)},
                    recommendation=f"Tighten vertical rhythm/margins of PageTemplate `{tid}` rather than patching pages individually.",
                )
            )
        t_pitches = [
            float(t["layout"]["pitch_delta_pt"])
            for t in tels
            if isinstance(t.get("layout"), dict) and t["layout"].get("pitch_delta_pt") is not None
        ]
        if len(t_pitches) >= 2:
            med_tp = float(median(t_pitches))
            agree = sum(1 for v in t_pitches if v * med_tp > 0) / len(t_pitches)
            if abs(med_tp) >= 0.40 and agree >= 0.75:
                t_errs.append(
                    AttributedError(
                        scope="template",
                        target=tid,
                        error_type="template_pitch_drift",
                        confidence=0.89,
                        route="template_calibration",
                        evidence={"median_pitch_delta_pt": round(med_tp, 3), "pages": len(t_pitches)},
                        recommendation=f"Calibrate `leading_pt` override on PageTemplate `{tid}`.",
                    )
                )
        if t_errs:
            report.template_errors[tid] = t_errs

    return report
