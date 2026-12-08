"""S3 / M1: Discrete publisher specification inversion via MAP / MDL scoring."""

from __future__ import annotations

import math
from typing import Any

from ..program import (
    BookMeasurement,
    BookSpecV2,
    GridSpec,
    LeadingRule,
    SizeCode,
    SpecHypothesis,
    SpecInversionResult,
    SpecScoreBreakdown,
    StyleV2,
    TrimSpec,
)
from .tables import (
    ALL_SIZE_CODES,
    BODY_SIZE_CODES,
    MM_PER_PT,
    TRACKING_GRID_EM,
    TRIM_SIZES_MM,
    leading_rules_for_size,
)

LN2 = math.log(2.0)

# Typical combined left+right CJK glyph side bearing relative to 1 em (~0.07 em per side)
CJK_SIDE_BEARING_EM = 0.14


def _best_leading_rule(
    implied_leading_pt: float,
    sigma_pt: float,
    body_size_pt: float,
) -> tuple[LeadingRule, float]:
    """Find the lowest-cost discrete leading rule (NLL + MDL prior in nats)."""
    rules = leading_rules_for_size(body_size_pt)
    best_rule = rules[0]
    best_cost = float("inf")
    for r in rules:
        z = (implied_leading_pt - r.leading_pt) / sigma_pt
        cost = 0.5 * (z * z) + r.prior_bits * LN2
        if cost < best_cost:
            best_cost = cost
            best_rule = r
    return best_rule, best_cost


def _best_secondary_size(
    implied_size_pt: float,
    sigma_pt: float,
    body_code: SizeCode,
) -> tuple[SizeCode, float]:
    """Snap a secondary style cluster to the best discrete SizeCode."""
    best_code = ALL_SIZE_CODES[0]
    best_cost = float("inf")
    for code in ALL_SIZE_CODES:
        # Secondary style must be distinct from body size
        if abs(code.size_pt - body_code.size_pt) < 0.35:
            continue
        z = (implied_size_pt - code.size_pt) / sigma_pt
        # Heavy-tailed Student-t(df=4) NLL protects against secondary styles with custom tracking
        nll = 2.5 * math.log1p((z * z) / 4.0)
        # Books rarely mix Q-system with Chinese 号数/点数 system
        sys_mismatch = 2.0 * LN2 if ((body_code.system == "q") != (code.system == "q")) else 0.0
        cost = nll + code.prior_bits * LN2 + sys_mismatch
        if cost < best_cost:
            best_cost = cost
            best_code = code
    return best_code, best_cost


def _best_trim(
    width_mm: float,
    height_mm: float,
) -> tuple[TrimSpec | None, float]:
    """Match implied page trim (mm) against standard Chinese book trim sizes (weak prior)."""
    # Unknown/cropped trim fallback cost in nats
    unknown_cost = 6.5
    best_trim: TrimSpec | None = None
    best_cost = unknown_cost
    sigma_mm = 3.2  # scans often have 2-4 mm crop/border margin

    for trim in TRIM_SIZES_MM:
        dw = (width_mm - trim.width_mm) / sigma_mm
        dh = (height_mm - trim.height_mm) / sigma_mm
        # Student-t(df=5) so slightly cropped scans degrade gracefully
        nll = 3.0 * math.log1p((dw * dw + dh * dh) / 5.0)
        cost = nll + trim.prior_bits * LN2
        if cost < best_cost:
            best_cost = cost
            best_trim = trim

    return best_trim, best_cost


def invert_book_spec(
    measurement: BookMeasurement,
    *,
    bf_threshold: float = 5.0,
    top_k: int = 5,
    use_pdf_scale_hint: bool = True,
) -> SpecInversionResult:
    """Infer book-wide discrete typographic specification from S2 subpixel measurements.

    Enumerates (body_size, tracking_em) pairs. Each pair uniquely fixes the global scale
    `s = body_size * (1 + tracking_em) / body_pitch_px`, under which leading, secondary styles,
    grid width, trim size, ink-height ratio, and optional PDF MediaBox hint are jointly scored.
    """
    if measurement.body_cluster is None or measurement.body_cluster.char_pitch_px.n_samples == 0:
        raise ValueError("BookMeasurement has no valid body_cluster to invert")

    body = measurement.body_cluster
    pitch_px = body.char_pitch_px.median
    pitch_se_px = max(body.char_pitch_px.std_err, 0.0015 * pitch_px)

    page_w_px = measurement.page_width_px.median
    page_h_px = measurement.page_height_px.median

    # Estimate scale-invariant full-line character count n_chars from odd/even margins
    width_samples: list[float] = []
    if measurement.margins_odd is not None:
        width_samples.append(measurement.margins_odd.width_px.median)
    if measurement.margins_even is not None:
        width_samples.append(measurement.margins_even.width_px.median)

    implied_width_chars: float | None = None
    n_chars = 35
    if width_samples:
        avg_width_px = sum(width_samples) / len(width_samples)
        implied_width_chars = avg_width_px / pitch_px + CJK_SIDE_BEARING_EM
        n_chars = max(10, round(implied_width_chars))

    m_lines: int | None = None
    if measurement.lines_per_page is not None and measurement.lines_per_page.n_samples >= 3:
        m_lines = max(5, round(measurement.lines_per_page.median))

    # Leading observation in pixels
    has_leading = body.leading_px is not None and body.leading_px.n_samples >= 3
    leading_px = body.leading_px.median if (has_leading and body.leading_px) else None
    leading_se_px = (
        max(body.leading_px.std_err, 0.0015 * leading_px)
        if (has_leading and body.leading_px and leading_px)
        else 0.0
    )

    # Raw ink height / pitch ratio (scale invariant; tests tracking sanity!)
    ink_over_pitch = body.ink_height_px.median / pitch_px

    # Scale hint from PDF MediaBox (optional heavy-tailed soft prior)
    s_hint = measurement.pdf_scale_hint_pt_per_px if use_pdf_scale_hint else None

    scored: list[SpecHypothesis] = []

    for body_code in BODY_SIZE_CODES:
        for tracking_em, tracking_bits in TRACKING_GRID_EM:
            # 1. Exact global scale fixed by (body_size, tracking_em)
            implied_pitch_pt = body_code.size_pt * (1.0 + tracking_em)
            s = implied_pitch_pt / pitch_px
            est_dpi = 72.0 / s

            # Reject physically implausible scan resolutions (< 90 dpi or > 1200 dpi)
            if not (90.0 <= est_dpi <= 1200.0):
                continue

            # 2. Leading snapping cost
            leading_nll = 0.0
            implied_leading_pt: float | None = None
            if leading_px is not None:
                implied_leading_pt = leading_px * s
                # Uncertainty propagates from both leading_se and pitch_se
                rel_se = math.hypot(leading_se_px / leading_px, pitch_se_px / pitch_px)
                sigma_l = max(0.055, implied_leading_pt * max(rel_se * 2.5, 0.003))
                best_lead_rule, leading_nll = _best_leading_rule(
                    implied_leading_pt, sigma_l, body_code.size_pt
                )
            else:
                best_lead_rule = LeadingRule(
                    name=f"{round(body_code.size_pt * 1.5, 2):g}pt",
                    leading_pt=round(body_code.size_pt * 1.5, 2),
                    kind="ratio_eighth",
                    prior_bits=4.0,
                )

            # 3. Secondary styles snapping cost (strong multi-style scale disambiguator!)
            secondary_nll = 0.0
            secondary_matches: list[dict[str, Any]] = []
            styles: dict[str, StyleV2] = {
                "body": StyleV2(
                    role="body",
                    size=body_code,
                    tracking_em=tracking_em,
                    leading_rule=best_lead_rule,
                )
            }
            for sec in measurement.secondary_clusters:
                sec_pitch_px = sec.char_pitch_px.median
                sec_implied_pt = sec_pitch_px * s
                sec_rel_se = math.hypot(
                    max(sec.char_pitch_px.std_err, 0.003 * sec_pitch_px) / sec_pitch_px,
                    pitch_se_px / pitch_px,
                )
                sigma_sec = max(0.045, sec_implied_pt * max(sec_rel_se * 2.5, 0.004))
                sec_code, sec_cost = _best_secondary_size(
                    sec_implied_pt, sigma_sec, body_code
                )
                secondary_nll += sec_cost
                sec_lead_rule: LeadingRule | None = None
                if sec.leading_px is not None and sec.leading_px.n_samples >= 3:
                    sec_l_pt = sec.leading_px.median * s
                    sec_l_sig = max(0.09, sec_l_pt * 0.008)
                    sec_lead_rule, sec_l_cost = _best_leading_rule(
                        sec_l_pt, sec_l_sig, sec_code.size_pt
                    )
                    secondary_nll += 0.5 * sec_l_cost

                styles[sec.cluster_id] = StyleV2(
                    role=sec.role_hint,
                    size=sec_code,
                    tracking_em=0.0,
                    leading_rule=sec_lead_rule,
                )
                secondary_matches.append(
                    {
                        "cluster_id": sec.cluster_id,
                        "implied_pt": round(sec_implied_pt, 4),
                        "snapped_name": sec_code.name,
                        "snapped_pt": sec_code.size_pt,
                        "residual_pt": round(sec_implied_pt - sec_code.size_pt, 4),
                        "cost_nats": round(sec_cost, 3),
                    }
                )

            # 4. Grid width integer-character residual (weak sanity check)
            grid_width_nll = 0.0
            if implied_width_chars is not None:
                frac_err = abs(implied_width_chars - n_chars)
                # Expected measurement tolerance ~0.25 char due to side bearings & punctuation
                grid_width_nll = 0.5 * ((frac_err / 0.28) ** 2)

            # 5. Trim size consistency (weak prior)
            w_mm = page_w_px * s * MM_PER_PT
            h_mm = page_h_px * s * MM_PER_PT
            best_trim, trim_nll = _best_trim(w_mm, h_mm)

            # 6. Soft heavy-tailed PDF MediaBox scale prior
            # Scans typically match PDF MediaBox within +-1.5%..3%; Student-t(df=4)
            # breaks pure scale aliases (10.5pt vs 10pt vs 9pt) while remaining
            # overrideable if a scan is cropped/zoomed.
            scale_hint_nll = 0.0
            if s_hint is not None and s_hint > 0:
                rel_s = (s - s_hint) / s_hint
                scale_hint_nll = 3.0 * math.log1p((rel_s / 0.025) ** 2 / 4.0)

            # 7. Ink height / font size sanity check (penalizes spurious tracking)
            implied_ink_ratio = ink_over_pitch * (1.0 + tracking_em)
            # Normal CJK ink height is ~0.76..0.90 of em size
            if implied_ink_ratio < 0.72:
                ink_ratio_nll = 0.5 * (((0.72 - implied_ink_ratio) / 0.04) ** 2)
            elif implied_ink_ratio > 0.93:
                ink_ratio_nll = 0.5 * (((implied_ink_ratio - 0.93) / 0.04) ** 2)
            else:
                ink_ratio_nll = 0.0

            # 8. MDL bits for (body_size, tracking_em)
            mdl_bits = body_code.prior_bits + tracking_bits
            mdl_nats = mdl_bits * LN2

            total_cost = (
                leading_nll
                + secondary_nll
                + grid_width_nll
                + trim_nll
                + scale_hint_nll
                + ink_ratio_nll
                + mdl_nats
            )

            margins_odd_pt = (
                (
                    round(measurement.margins_odd.left_px.median * s, 3),
                    round(measurement.margins_odd.right_px.median * s, 3),
                )
                if measurement.margins_odd is not None
                else None
            )
            margins_even_pt = (
                (
                    round(measurement.margins_even.left_px.median * s, 3),
                    round(measurement.margins_even.right_px.median * s, 3),
                )
                if measurement.margins_even is not None
                else None
            )

            spec = BookSpecV2(
                scale_pt_per_px=round(s, 7),
                estimated_dpi=round(est_dpi, 3),
                trim=best_trim,
                grid=GridSpec(
                    body_style="body",
                    n_chars=n_chars,
                    m_lines=m_lines,
                    leading_rule=best_lead_rule,
                ),
                margins_odd_pt=margins_odd_pt,
                margins_even_pt=margins_even_pt,
                styles=styles,
            )

            scored.append(
                SpecHypothesis(
                    rank=1,
                    spec=spec,
                    breakdown=SpecScoreBreakdown(
                        leading_nll=round(leading_nll, 4),
                        secondary_nll=round(secondary_nll, 4),
                        grid_width_nll=round(grid_width_nll, 4),
                        trim_nll=round(trim_nll, 4),
                        scale_hint_nll=round(scale_hint_nll, 4),
                        ink_ratio_nll=round(ink_ratio_nll, 4),
                        mdl_bits=round(mdl_bits, 3),
                        total_cost=round(total_cost, 4),
                    ),
                    implied_pitch_pt=round(implied_pitch_pt, 4),
                    implied_leading_pt=(
                        round(implied_leading_pt, 4) if implied_leading_pt is not None else None
                    ),
                    implied_width_chars=(
                        round(implied_width_chars, 3) if implied_width_chars is not None else None
                    ),
                    implied_trim_mm=(round(w_mm, 2), round(h_mm, 2)),
                    secondary_matches=secondary_matches,
                )
            )

    if not scored:
        raise RuntimeError("No physically valid specification hypotheses found")

    scored.sort(key=lambda h: h.breakdown.total_cost)
    top = []
    for idx, hyp in enumerate(scored[: max(2, top_k)], start=1):
        top.append(hyp.model_copy(update={"rank": idx}))

    best = top[0]
    second = top[1] if len(top) > 1 else None
    log_bf = (
        round(second.breakdown.total_cost - best.breakdown.total_cost, 4)
        if second is not None
        else 99.0
    )
    identified = log_bf >= bf_threshold

    return SpecInversionResult(
        source_sha256=measurement.source_sha256,
        identified=identified,
        log_bayes_factor=log_bf,
        bf_threshold=bf_threshold,
        best=best,
        top_candidates=top,
        diagnostics={
            "body_pitch_px": body.char_pitch_px.median,
            "body_pitch_se_px": body.char_pitch_px.std_err,
            "body_leading_px": leading_px,
            "body_ink_over_pitch": round(ink_over_pitch, 4),
            "n_secondary_clusters": len(measurement.secondary_clusters),
            "pdf_scale_hint_pt_per_px": s_hint,
        },
    )
