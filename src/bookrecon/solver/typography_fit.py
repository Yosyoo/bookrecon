"""Typst-in-the-loop hierarchical bounded typography & frame parameter solver (V17.5).

Combines error-signature-guided analytic jumps (frame origin shift, first-line indent, pitch,
overflow) with bounded local coordinate search and discrete font/weight candidate probing,
verifying every proposal through real Typst compilation and dimensionless normalized error metrics.
"""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, Field

from .constraints import SolverParameterBounds, check_hard_constraints


class TypographyParams(BaseModel):
    """Joint continuous + discrete typesetting parameters adjusted strictly inside evidence bounds."""

    leading_scale: float = 1.0
    tracking_em: float = 0.0
    block_gap_scale: float = 1.0
    margin_width_delta_pt: float = 0.0
    margin_left_delta_pt: float = 0.0
    margin_right_delta_pt: float = 0.0
    first_line_indent_em: float | None = None
    toc_row_gap_delta_pt: float = 0.0
    top_offset_delta_pt: float = 0.0
    font_family_override: str | None = None
    font_weight_override: str | None = None

    def key(self) -> tuple[object, ...]:
        return (
            self.leading_scale,
            self.tracking_em,
            self.block_gap_scale,
            self.margin_width_delta_pt,
            self.margin_left_delta_pt,
            self.margin_right_delta_pt,
            self.first_line_indent_em,
            self.toc_row_gap_delta_pt,
            self.top_offset_delta_pt,
            self.font_family_override,
            self.font_weight_override,
        )

    def clamped(self, bounds: SolverParameterBounds) -> TypographyParams:
        ind = self.first_line_indent_em
        if ind is not None:
            ind = round(max(bounds.first_line_indent_em[0], min(bounds.first_line_indent_em[1], ind)), 2)
        return TypographyParams(
            leading_scale=round(
                max(bounds.leading_scale[0], min(bounds.leading_scale[1], self.leading_scale)), 4
            ),
            tracking_em=round(
                max(bounds.tracking_em[0], min(bounds.tracking_em[1], self.tracking_em)), 4
            ),
            block_gap_scale=round(
                max(bounds.block_gap_scale[0], min(bounds.block_gap_scale[1], self.block_gap_scale)), 4
            ),
            margin_width_delta_pt=round(
                max(
                    bounds.margin_width_delta_pt[0],
                    min(bounds.margin_width_delta_pt[1], self.margin_width_delta_pt),
                ),
                2,
            ),
            margin_left_delta_pt=round(
                max(
                    bounds.margin_left_delta_pt[0],
                    min(bounds.margin_left_delta_pt[1], self.margin_left_delta_pt),
                ),
                2,
            ),
            margin_right_delta_pt=round(
                max(
                    bounds.margin_right_delta_pt[0],
                    min(bounds.margin_right_delta_pt[1], self.margin_right_delta_pt),
                ),
                2,
            ),
            first_line_indent_em=ind,
            toc_row_gap_delta_pt=round(
                max(
                    bounds.toc_row_gap_delta_pt[0],
                    min(bounds.toc_row_gap_delta_pt[1], self.toc_row_gap_delta_pt),
                ),
                2,
            ),
            top_offset_delta_pt=round(
                max(
                    bounds.top_offset_delta_pt[0],
                    min(bounds.top_offset_delta_pt[1], self.top_offset_delta_pt),
                ),
                2,
            ),
            font_family_override=self.font_family_override,
            font_weight_override=self.font_weight_override,
        )


class NormalizedEvalMetrics(BaseModel):
    """Dimensionless, cross-size and cross-book comparable typesetting error breakdown."""

    body_size_pt: float = 10.5
    char_p50_em: float | None = None
    char_p90_em: float | None = None
    char_p95_em: float | None = None
    left_edge_err_em: float | None = None
    indent_err_em: float | None = None
    pitch_rel_err: float | None = None
    width_rel_err: float | None = None
    max_region_err_em: float | None = None
    line_break_error_rate: float | None = None
    match_coverage: float | None = None
    measured_char_ratio: float | None = None
    unavailable_metrics: list[str] = Field(default_factory=list)


class TypesetCandidateEval(BaseModel):
    """Measured evaluation of one compiled Typst candidate with dimensionless normalized metrics."""

    params: TypographyParams
    compiled: bool = True
    page_count: int = 1
    overflow_pt: float = 0.0
    line_break_error_rate: float = 0.0
    pitch_delta_pt: float = 0.0
    geometry_error_pp: float = 0.0
    char_p50_pt: float | None = None
    char_p90_pt: float | None = None
    char_p95_pt: float | None = None
    uniform_dx_pt: float | None = None
    first_line_extra_dx_pt: float | None = None
    max_region_err_pt: float | None = None
    match_coverage: float | None = None
    measured_char_ratio: float | None = None
    body_size_pt: float = 10.5
    base_pitch_pt: float = 16.0
    content_preserved: bool = True
    cjk_recall: float = 1.0
    figure_recall: float = 1.0
    image_xobjects: int = 0
    collisions: int = 0

    def normalized_metrics(self) -> NormalizedEvalMetrics:
        """Compute scale-invariant dimensionless error metrics relative to body em & source pitch."""
        em = max(5.5, float(self.body_size_pt))
        bp = max(7.0, float(self.base_pitch_pt))
        unavail: list[str] = []

        def _div_em(v: float | None, name: str) -> float | None:
            if v is None:
                unavail.append(name)
                return None
            return round(abs(float(v)) / em, 4)

        p50_em = _div_em(self.char_p50_pt, "char_p50_em")
        p90_em = _div_em(self.char_p90_pt, "char_p90_em")
        p95_em = _div_em(self.char_p95_pt, "char_p95_em")
        dx_em = _div_em(self.uniform_dx_pt, "left_edge_err_em")
        ind_em = _div_em(self.first_line_extra_dx_pt, "indent_err_em")
        reg_em = _div_em(self.max_region_err_pt, "max_region_err_em")
        pitch_rel = round(abs(float(self.pitch_delta_pt)) / bp, 4) if abs(self.pitch_delta_pt) > 0.0 else 0.0
        width_rel = round(max(0.0, float(self.geometry_error_pp)) / 100.0, 4)

        return NormalizedEvalMetrics(
            body_size_pt=em,
            char_p50_em=p50_em,
            char_p90_em=p90_em,
            char_p95_em=p95_em,
            left_edge_err_em=dx_em,
            indent_err_em=ind_em,
            pitch_rel_err=pitch_rel,
            width_rel_err=width_rel,
            max_region_err_em=reg_em,
            line_break_error_rate=round(max(0.0, float(self.line_break_error_rate)), 4),
            match_coverage=self.match_coverage,
            measured_char_ratio=self.measured_char_ratio,
            unavailable_metrics=unavail,
        )

    def loss(self) -> float:
        """Dimensionless multi-term typesetting objective (lower is better; overflow & collisions dominate)."""
        if not self.compiled:
            return 1e6
        em = max(5.5, float(self.body_size_pt))
        bp = max(7.0, float(self.base_pitch_pt))
        ov_term = 0.0 if self.page_count <= 1 else (100.0 * (self.page_count - 1) + 0.5 * self.overflow_pt)
        coll_term = 3.5 * max(0, int(self.collisions))
        brk_term = 18.0 * max(0.0, self.line_break_error_rate)
        pitch_term = 24.0 * (abs(self.pitch_delta_pt) / bp)
        geom_term = 1.2 * max(0.0, self.geometry_error_pp)
        # Scale-invariant character & frame errors (expressed in multiples of body em)
        char_term = 8.4 * (max(0.0, self.char_p50_pt) / em) if self.char_p50_pt is not None else 0.0
        dx_term = 4.0 * (abs(self.uniform_dx_pt) / em) if self.uniform_dx_pt is not None else 0.0
        reg_term = 1.8 * (max(0.0, self.max_region_err_pt) / em) if self.max_region_err_pt is not None else 0.0
        # Gentle regularization toward measured baseline (never prevents genuine physical corrections)
        reg = (
            6.0 * abs(self.params.leading_scale - 1.0)
            + 32.0 * abs(self.params.tracking_em)
            + 3.5 * abs(self.params.block_gap_scale - 1.0)
            + 0.12 * abs(self.params.margin_width_delta_pt)
            + 0.08 * (abs(self.params.margin_left_delta_pt) + abs(self.params.margin_right_delta_pt))
            + 0.04 * abs(self.params.top_offset_delta_pt)
            + 0.25 * abs(self.params.toc_row_gap_delta_pt)
        )
        return round(ov_term + coll_term + brk_term + pitch_term + geom_term + char_term + dx_term + reg_term + reg, 4)


class TypographySolveResult(BaseModel):
    """Outcome of bounded Typst-in-the-loop typography optimization."""

    best: TypesetCandidateEval
    baseline: TypesetCandidateEval
    improved: bool = False
    evaluations: int = 0
    history: list[TypesetCandidateEval] = Field(default_factory=list)


def solve_page_typography_fit(
    evaluate_fn: Callable[[TypographyParams], TypesetCandidateEval],
    initial: TypographyParams | None = None,
    *,
    bounds: SolverParameterBounds | None = None,
    base_leading_pt: float = 6.0,
    page_body_height_pt: float = 550.0,
    max_evals: int = 9,
    discrete_font_candidates: list[tuple[str | None, str | None]] | None = None,
) -> TypographySolveResult:
    """Optimize continuous + discrete typography/frame parameters via error-signature-guided search."""
    b = bounds or SolverParameterBounds()
    p0 = (initial or TypographyParams()).clamped(b)
    base_eval = evaluate_fn(p0)
    history = [base_eval]
    best = base_eval
    seen: set[tuple[object, ...]] = {p0.key()}

    def _try(cand_params: TypographyParams) -> TypesetCandidateEval | None:
        nonlocal best
        if len(history) >= max_evals:
            return None
        cp = cand_params.clamped(b)
        key = cp.key()
        if key in seen:
            return None
        seen.add(key)
        ev = evaluate_fn(cp)
        history.append(ev)
        # Never accept a candidate that drops valid char match coverage just to game P50!
        cov_drop = (
            base_eval.match_coverage is not None
            and ev.match_coverage is not None
            and ev.match_coverage + 0.05 < base_eval.match_coverage
        )
        guard = check_hard_constraints(
            cjk_recall=ev.cjk_recall,
            baseline_cjk_recall=base_eval.cjk_recall,
            figure_recall=ev.figure_recall,
            baseline_figure_recall=base_eval.figure_recall,
            image_xobjects=ev.image_xobjects,
            baseline_image_xobjects=base_eval.image_xobjects,
            bounds=b,
        )
        if guard.allowed and ev.content_preserved and not cov_drop and ev.compiled and ev.loss() + 1e-4 < best.loss():
            best = ev
        return ev

    # Phase 1: Error-signature-guided analytic jumps (choose subspace directly from physical residuals!)
    if base_eval.compiled:
        # 1a. Uniform horizontal origin shift -> pure frame translation preserving body width
        if (
            base_eval.uniform_dx_pt is not None
            and abs(base_eval.uniform_dx_pt) >= 2.5
            and b.margin_left_delta_pt[0] < b.margin_left_delta_pt[1]
        ):
            dx = float(base_eval.uniform_dx_pt)
            # dx = ren_x - src_x -> subtract dx from left margin, add dx to right margin to translate cleanly!
            _try(
                best.params.model_copy(
                    update={
                        "margin_left_delta_pt": best.params.margin_left_delta_pt - dx,
                        "margin_right_delta_pt": best.params.margin_right_delta_pt + dx,
                    }
                )
            )
            # Also try half-step damped shift in case only partial regions shifted
            _try(
                best.params.model_copy(
                    update={
                        "margin_left_delta_pt": best.params.margin_left_delta_pt - 0.5 * dx,
                        "margin_right_delta_pt": best.params.margin_right_delta_pt + 0.5 * dx,
                    }
                )
            )

        # 1b. First-line extra horizontal offset -> analytic indent jump
        if (
            base_eval.first_line_extra_dx_pt is not None
            and abs(base_eval.first_line_extra_dx_pt) >= 2.5
            and base_eval.body_size_pt > 5.0
        ):
            cur_ind = best.params.first_line_indent_em if best.params.first_line_indent_em is not None else 2.0
            delta_em = -float(base_eval.first_line_extra_dx_pt) / float(base_eval.body_size_pt)
            snapped = round(round((cur_ind + delta_em) * 4.0) / 4.0, 2)
            _try(best.params.model_copy(update={"first_line_indent_em": snapped}))

        # 1c. Measured baseline pitch drift -> analytic leading jump
        if abs(base_eval.pitch_delta_pt) >= 0.25 and base_leading_pt > 0.5:
            lead_jump = best.params.leading_scale * (1.0 - base_eval.pitch_delta_pt / base_leading_pt)
            _try(best.params.model_copy(update={"leading_scale": lead_jump}))

        # 1d. Page overflow -> proportional leading + block-gap tightening
        if best.page_count > 1 and best.overflow_pt > 0.0 and page_body_height_pt > 50.0:
            frac = min(0.14, best.overflow_pt / max(page_body_height_pt * 0.45, 1.0))
            _try(
                best.params.model_copy(
                    update={
                        "leading_scale": best.params.leading_scale * (1.0 - frac),
                        "block_gap_scale": best.params.block_gap_scale * (1.0 - min(0.18, frac * 1.4)),
                    }
                )
            )

    # Phase 2: Bounded local coordinate probing in the active error subspace
    step_proposals: list[TypographyParams] = []
    if best.page_count > 1:
        step_proposals.extend(
            [
                best.params.model_copy(update={"leading_scale": best.params.leading_scale - 0.03}),
                best.params.model_copy(
                    update={
                        "leading_scale": best.params.leading_scale - 0.06,
                        "block_gap_scale": best.params.block_gap_scale - 0.10,
                    }
                ),
                best.params.model_copy(update={"tracking_em": best.params.tracking_em - 0.01}),
            ]
        )
    if best.line_break_error_rate >= 0.08:
        step_proposals.extend(
            [
                best.params.model_copy(update={"tracking_em": best.params.tracking_em - 0.008}),
                best.params.model_copy(update={"tracking_em": best.params.tracking_em + 0.008}),
                best.params.model_copy(update={"tracking_em": best.params.tracking_em + 0.016}),
                best.params.model_copy(update={"tracking_em": best.params.tracking_em - 0.016}),
            ]
        )
        if b.margin_width_delta_pt[0] < b.margin_width_delta_pt[1]:
            step_proposals.extend(
                [
                    best.params.model_copy(
                        update={"margin_width_delta_pt": best.params.margin_width_delta_pt + 4.0}
                    ),
                    best.params.model_copy(
                        update={"margin_width_delta_pt": best.params.margin_width_delta_pt - 4.0}
                    ),
                ]
            )
    elif abs(best.pitch_delta_pt) >= 0.2:
        step = -0.02 if best.pitch_delta_pt > 0 else 0.02
        step_proposals.append(
            best.params.model_copy(update={"leading_scale": best.params.leading_scale + step})
        )

    # Phase 3: Discrete font/weight candidates (if caller supplies candidate overrides)
    for fam_ov, wt_ov in discrete_font_candidates or []:
        step_proposals.append(
            best.params.model_copy(
                update={
                    "font_family_override": fam_ov,
                    "font_weight_override": wt_ov,
                }
            )
        )

    for prop in step_proposals:
        if len(history) >= max_evals:
            break
        _try(prop)

    return TypographySolveResult(
        best=best,
        baseline=base_eval,
        improved=best.loss() + 1e-4 < base_eval.loss(),
        evaluations=len(history),
        history=history,
    )
