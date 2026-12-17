"""Hard non-negotiable typesetting invariants for the constraint solver (V17.3).

Prevents reward hacking:
  - Never delete text or figures to eliminate overflow.
  - Never shrink fonts or vector figures outside verified measurement uncertainty.
  - Never allow raster XObject fallback to masquerade as pure-vector reconstruction.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..evidence.models import EvidenceValue


class SolverParameterBounds(BaseModel):
    """Allowable continuous optimization bounds derived from objective measurement uncertainty."""

    leading_scale: tuple[float, float] = (0.88, 1.08)
    tracking_em: tuple[float, float] = (-0.025, 0.035)
    block_gap_scale: tuple[float, float] = (0.78, 1.25)
    margin_width_delta_pt: tuple[float, float] = (0.0, 0.0)
    margin_left_delta_pt: tuple[float, float] = (-18.0, 18.0)
    margin_right_delta_pt: tuple[float, float] = (-18.0, 18.0)
    first_line_indent_em: tuple[float, float] = (0.0, 3.5)
    toc_row_gap_delta_pt: tuple[float, float] = (-4.0, 6.0)
    top_offset_delta_pt: tuple[float, float] = (-48.0, 48.0)
    font_scale_locked: bool = True
    figure_scale_locked: bool = True

    @classmethod
    def from_evidence(
        cls,
        *,
        body_width_evidence: EvidenceValue | None = None,
        leading_evidence: EvidenceValue | None = None,
        tracking_evidence: EvidenceValue | None = None,
    ) -> SolverParameterBounds:
        """Build solver bounds dynamically from Stage 0 `EvidenceValue` confidence intervals."""
        lead_bounds = (0.88, 1.08)
        if leading_evidence is not None and isinstance(leading_evidence.value, (int, float)):
            val = float(leading_evidence.value)
            rng = leading_evidence.allowable_range(fallback_rel=0.06)
            if rng is not None and val > 1e-4:
                lead_bounds = (
                    max(0.86, min(1.0, rng[0] / val)),
                    min(1.12, max(1.0, rng[1] / val)),
                )

        track_bounds = (-0.025, 0.035)
        if tracking_evidence is not None and isinstance(tracking_evidence.value, (int, float)):
            rng = tracking_evidence.allowable_range(fallback_rel=0.02)
            if rng is not None:
                track_bounds = (max(-0.04, rng[0]), min(0.05, rng[1]))

        width_delta = (0.0, 0.0)
        if (
            body_width_evidence is not None
            and not body_width_evidence.locked
            and isinstance(body_width_evidence.value, (int, float))
        ):
            val = float(body_width_evidence.value)
            rng = body_width_evidence.allowable_range(fallback_rel=0.04)
            if rng is not None:
                width_delta = (
                    max(-18.0, rng[0] - val),
                    min(18.0, rng[1] - val),
                )

        return cls(
            leading_scale=(round(lead_bounds[0], 4), round(lead_bounds[1], 4)),
            tracking_em=(round(track_bounds[0], 4), round(track_bounds[1], 4)),
            margin_width_delta_pt=(round(width_delta[0], 2), round(width_delta[1], 2)),
        )


class CandidateGuardResult(BaseModel):
    """Hard-constraint compliance verdict for a solver candidate."""

    allowed: bool = True
    violations: list[str] = Field(default_factory=list)


def check_hard_constraints(
    *,
    cjk_recall: float,
    baseline_cjk_recall: float,
    figure_recall: float,
    baseline_figure_recall: float,
    image_xobjects: int,
    baseline_image_xobjects: int = 0,
    text_scale: float = 1.0,
    figure_scale: float = 1.0,
    bounds: SolverParameterBounds | None = None,
) -> CandidateGuardResult:
    """Verify a solver candidate obeys all non-negotiable fidelity & editability invariants."""
    b = bounds or SolverParameterBounds()
    violations: list[str] = []

    if cjk_recall + 0.005 < baseline_cjk_recall:
        violations.append(f"content_loss:{cjk_recall:.4f}<{baseline_cjk_recall:.4f}")
    if figure_recall + 1e-6 < baseline_figure_recall:
        violations.append(f"figure_loss:{figure_recall:.3f}<{baseline_figure_recall:.3f}")
    if image_xobjects > max(0, int(baseline_image_xobjects)):
        violations.append(f"raster_xobjects:{image_xobjects}")
    if b.font_scale_locked and abs(text_scale - 1.0) > 1e-4:
        violations.append(f"font_scale_unlocked:{text_scale:.4f}")
    if b.figure_scale_locked and abs(figure_scale - 1.0) > 1e-4:
        violations.append(f"figure_scale_unlocked:{figure_scale:.4f}")

    return CandidateGuardResult(allowed=not violations, violations=violations)
