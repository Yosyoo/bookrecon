"""Robust joint body-frame estimation & coordinate-hierarchy reprojection (V17.5).

Separates immutable absolute page coordinates (`Page` frame, bp/pt) from relative region/paragraph
offsets (`Frame -> Region -> Paragraph -> Line -> Glyph`). Whenever the active page frame changes
(from template reconciliation, robust multi-region consensus, solver margin adjustments, or book-wide
calibration), all dependent `TextRegion` offsets are recomputed cleanly from immutable `bbox_bp` so
stale offsets and double-compensation are structurally impossible.
"""

from __future__ import annotations

from statistics import median
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from ..harness.text_regions import TextRegion

_NON_BODY_STYLES = frozenset(
    {"header", "footer", "folio", "footnote", "caption", "code", "quote", "blockquote", "title", "heading"}
)
_NON_BODY_ROLES = frozenset(
    {
        "header",
        "footer",
        "folio",
        "footnote",
        "vision_footnote",
        "caption",
        "figure_title",
        "table",
        "display_formula",
        "formula_number",
        "doc_title",
        "paragraph_title",
        "aside_text",
        "stamp_or_seal",
    }
)


class RobustFrameEstimate(BaseModel):
    """Evidence-backed estimate of a page's shared body text frame in absolute page coordinates (pt/bp)."""

    frame_left_pt: float
    frame_right_pt: float
    margin_left_pt: float
    margin_right_pt: float
    body_width_pt: float
    source: Literal[
        "multi_region_consensus",
        "global_plus_region_blend",
        "template_prior",
        "global_prior",
    ] = "global_prior"
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    supporting_regions: list[str] = Field(default_factory=list)
    supporting_lines: int = 0
    left_mad_pt: float | None = None
    right_mad_pt: float | None = None
    template_conflict_pt: float = 0.0
    notes: str = ""


def _weighted_median(values: list[float], weights: list[float]) -> float:
    if not values:
        return 0.0
    pairs = sorted(zip(values, weights, strict=True), key=lambda kv: kv[0])
    total_w = sum(max(1e-6, w) for _, w in pairs)
    acc = 0.0
    half = 0.5 * total_w
    for val, w in pairs:
        acc += max(1e-6, w)
        if acc >= half:
            return float(val)
    return float(pairs[-1][0])


def _mad(values: list[float], center: float) -> float:
    if len(values) < 2:
        return 0.0
    return float(median(abs(v - center) for v in values))


def _is_candidate_body_region(reg: TextRegion, page_width_pt: float, prior_body_w: float) -> bool:
    """True when `reg` looks like part of the main prose body stream (not quote/side-wrap/caption/code)."""
    if reg.style_id in _NON_BODY_STYLES:
        return False
    if reg.layout_role in _NON_BODY_ROLES:
        return False
    if reg.line_count < 2:
        return False
    # Exclude narrow side-wraps, margin notes, or short centered captions (< 58% of prior body width)
    min_w = max(0.45 * page_width_pt, 0.62 * prior_body_w)
    return reg.width_bp >= min_w


def estimate_page_body_frame(
    *,
    page_width_pt: float,
    global_m_l: float,
    global_m_r: float,
    template_m_l: float | None = None,
    template_m_r: float | None = None,
    template_role: str = "body",
    template_locked: bool = False,
    regions: dict[str, TextRegion] | None = None,
    source_lines: list[dict[str, Any]] | None = None,
    body_size_pt: float = 10.5,
) -> RobustFrameEstimate:
    """Jointly estimate a page's shared body frame from whole-book prior, template prior, and page regions.

    Enforces the **Common-Frame-First Principle**:
      - When >= 2 prose body regions (or >= 4 full body lines) tightly agree on a shared physical
        left edge (`MAD <= 3.8pt`) that deviates systematically from a mismatched template margin,
        adopt the consensus shared frame rather than leaving the page on the wrong frame and patching
        individual paragraphs with negative offsets!
      - Never allow a single noisy or narrow region to break book-wide frame consistency.
    """
    pw = max(120.0, float(page_width_pt))
    g_ml = max(16.0, min(0.35 * pw, float(global_m_l)))
    g_mr = max(16.0, min(0.35 * pw, float(global_m_r)))

    # Select prior frame: use template override ONLY when semantically valid or explicitly locked
    prior_ml, prior_mr = g_ml, g_mr
    prior_src: Literal["template_prior", "global_prior"] = "global_prior"
    if (
        template_m_l is not None
        and template_m_r is not None
        and (template_locked or template_role in {"toc", "multi_column", "tabular"})
    ):
        prior_ml = max(16.0, min(0.35 * pw, float(template_m_l)))
        prior_mr = max(16.0, min(0.35 * pw, float(template_m_r)))
        prior_src = "template_prior"

    prior_body_w = max(80.0, pw - prior_ml - prior_mr)
    regs = regions or {}

    # Collect body-stream candidate regions with weights proportional to full-line evidence
    cand_x0: list[float] = []
    cand_x1: list[float] = []
    cand_w: list[float] = []
    cand_ids: list[str] = []
    total_lines = 0
    total_full_lines = 0

    for rid, reg in regs.items():
        if not _is_candidate_body_region(reg, pw, prior_body_w):
            continue
        x0, _y0, x1, _y1 = reg.bbox_bp
        weight = float(max(1, reg.full_line_count * 2 + reg.line_count)) * (1.25 if reg.reliable else 0.75)
        cand_x0.append(float(x0))
        cand_x1.append(float(x1))
        cand_w.append(weight)
        cand_ids.append(rid)
        total_lines += int(reg.line_count)
        total_full_lines += int(reg.full_line_count)

    # Supplement with clean full-width continuation lines from `source_lines` when region count is sparse
    if len(cand_x0) < 2 and source_lines:
        cont_x0s: list[float] = []
        cont_x1s: list[float] = []
        min_full_w = max(0.55 * prior_body_w, 120.0)
        for ln in source_lines:
            if ln.get("is_watermark_artifact") or ln.get("is_formula"):
                continue
            if str(ln.get("style_id") or "body") in _NON_BODY_STYLES:
                continue
            if str(ln.get("layout_label") or "") in _NON_BODY_ROLES:
                continue
            bb = ln.get("source_bbox_bp")
            if not bb or len(bb) != 4:
                continue
            lx0, ly0, lx1, ly1 = (float(v) for v in bb)
            lw = lx1 - lx0
            lh = ly1 - ly0
            if lw >= min_full_w and 0.45 * body_size_pt <= lh <= 2.4 * body_size_pt:
                cont_x0s.append(lx0)
                cont_x1s.append(lx1)
        if len(cont_x0s) >= 4:
            # 20th-percentile x0 guards against 2em-indented paragraph-first lines pulling left edge right
            s_x0 = sorted(cont_x0s)
            q20 = s_x0[max(0, int(0.20 * (len(s_x0) - 1)))]
            inliers_l = [x for x in s_x0 if abs(x - q20) <= max(4.5, 0.55 * body_size_pt)]
            if len(inliers_l) >= 3:
                cand_x0.append(float(median(inliers_l)))
                cand_x1.append(float(median(sorted(cont_x1s)[len(cont_x1s) // 4 :])))
                cand_w.append(float(len(inliers_l)))
                cand_ids.append("lines_consensus")
                total_full_lines += len(inliers_l)

    if not cand_x0:
        return RobustFrameEstimate(
            frame_left_pt=round(prior_ml, 2),
            frame_right_pt=round(pw - prior_mr, 2),
            margin_left_pt=round(prior_ml, 2),
            margin_right_pt=round(prior_mr, 2),
            body_width_pt=round(prior_body_w, 2),
            source=prior_src,
            confidence=0.65,
            notes="no_body_region_evidence_used_prior",
        )

    est_x0 = _weighted_median(cand_x0, cand_w)
    est_x1 = _weighted_median(cand_x1, cand_w)
    mad_l = _mad(cand_x0, est_x0)
    mad_r = _mad(cand_x1, est_x1)

    # Filter inlier regions agreeing with the robust consensus left edge
    tol_l = max(4.5, 0.5 * body_size_pt)
    inlier_idx = [i for i, x in enumerate(cand_x0) if abs(x - est_x0) <= tol_l]
    if len(inlier_idx) >= 2:
        est_x0 = _weighted_median([cand_x0[i] for i in inlier_idx], [cand_w[i] for i in inlier_idx])
        est_x1 = _weighted_median([cand_x1[i] for i in inlier_idx], [cand_w[i] for i in inlier_idx])
        mad_l = _mad([cand_x0[i] for i in inlier_idx], est_x0)
        mad_r = _mad([cand_x1[i] for i in inlier_idx], est_x1)
        sup_ids = [cand_ids[i] for i in inlier_idx]
    else:
        sup_ids = list(cand_ids)

    est_ml = max(16.0, min(0.35 * pw, est_x0))
    est_mr = max(16.0, min(0.35 * pw, pw - est_x1))
    est_bw = pw - est_ml - est_mr
    conflict_l = abs(est_ml - prior_ml)
    conflict_r = abs(est_mr - prior_mr)
    conflict = max(conflict_l, conflict_r)

    strong_consensus = (
        (len(inlier_idx) >= 2 or total_full_lines >= 4)
        and mad_l <= max(4.0, 0.42 * body_size_pt)
        and 0.52 * pw <= est_bw <= 0.90 * pw
    )

    if strong_consensus and not template_locked and conflict >= 3.0:
        # Strong multi-region physical agreement overrides drifted template/prior margin cleanly!
        # Also cross-check against global whole-book prior: if global prior already matches consensus
        # within 3pt, snap cleanly to consensus (or blend lightly with global prior for cross-page unity).
        if abs(est_ml - g_ml) <= 3.0 and abs(est_mr - g_mr) <= 3.5:
            final_ml = round(0.60 * est_ml + 0.40 * g_ml, 2)
            final_mr = round(0.60 * est_mr + 0.40 * g_mr, 2)
            src_kind: Literal["multi_region_consensus", "global_plus_region_blend"] = "global_plus_region_blend"
            note = f"consensus_confirmed_global_overrode_template(conflict={conflict:.1f}pt)"
        else:
            final_ml = round(est_ml, 2)
            final_mr = round(est_mr, 2)
            src_kind = "multi_region_consensus"
            note = f"multi_region_consensus_overrode_prior(conflict={conflict:.1f}pt,mad_l={mad_l:.2f}pt)"
        conf = round(min(0.96, 0.72 + 0.05 * len(sup_ids) - 0.03 * mad_l), 3)
        return RobustFrameEstimate(
            frame_left_pt=final_ml,
            frame_right_pt=round(pw - final_mr, 2),
            margin_left_pt=final_ml,
            margin_right_pt=final_mr,
            body_width_pt=round(pw - final_ml - final_mr, 2),
            source=src_kind,
            confidence=max(0.5, conf),
            supporting_regions=sup_ids,
            supporting_lines=max(total_lines, total_full_lines),
            left_mad_pt=round(mad_l, 2),
            right_mad_pt=round(mad_r, 2),
            template_conflict_pt=round(conflict, 2),
            notes=note,
        )

    # Prior and regions agree (or single-region evidence is weak): keep prior frame cleanly
    return RobustFrameEstimate(
        frame_left_pt=round(prior_ml, 2),
        frame_right_pt=round(pw - prior_mr, 2),
        margin_left_pt=round(prior_ml, 2),
        margin_right_pt=round(prior_mr, 2),
        body_width_pt=round(prior_body_w, 2),
        source=prior_src,
        confidence=0.82 if conflict < 3.0 else 0.65,
        supporting_regions=sup_ids,
        supporting_lines=max(total_lines, total_full_lines),
        left_mad_pt=round(mad_l, 2),
        right_mad_pt=round(mad_r, 2),
        template_conflict_pt=round(conflict, 2),
        notes="prior_consistent_or_locked",
    )


def reproject_text_regions_to_frame(
    regions: dict[str, TextRegion] | None,
    *,
    page_width_pt: float,
    frame_left_pt: float,
    frame_right_pt: float,
    body_size_pt: float = 10.5,
    body_pitch_pt: float | None = None,
    snap_body_tol_pt: float = 4.0,
) -> dict[str, TextRegion]:
    """Recompute every region's relative `left_offset_bp` & `max_width_bp` from immutable `bbox_bp`.

    Guarantees coordinate-hierarchy consistency (`Page -> Frame -> Region`):
      - Whenever the active page frame changes (template resolution, solver margin probe, or book-wide
        margin calibration), stale offsets from the old frame are NEVER reused.
      - Ordinary body regions aligned within `snap_body_tol_pt` of `frame_left_pt` snap to
        `left_offset_bp = 0.0` so all paragraphs in the same body stream share ONE exact left edge!
    """
    if not regions:
        return {}
    pw = max(120.0, float(page_width_pt))
    fl = float(frame_left_pt)
    fr = float(frame_right_pt)
    body_w = max(60.0, fr - fl)
    safe_edge_bp = 12.0
    min_left_offset = round(-max(0.0, fl - safe_edge_bp), 2)

    out: dict[str, TextRegion] = {}
    for rid, reg in regions.items():
        x0, _y0, x1, _y1 = reg.bbox_bp
        raw_left_off = round(float(x0) - fl, 2)
        width_bp = round(max(40.0, float(x1) - float(x0)), 2)

        # Snap body-aligned prose regions to 0.0pt relative offset so every normal paragraph shares the exact frame!
        is_body_style = reg.style_id in ("body", "text") and reg.layout_role not in _NON_BODY_ROLES
        if is_body_style and abs(raw_left_off) <= snap_body_tol_pt:
            eff_left_off = 0.0
        else:
            eff_left_off = raw_left_off

        bounded_left = max(min_left_offset, eff_left_off) if eff_left_off < 0.0 else eff_left_off
        max_w = round(max(48.0, pw - safe_edge_bp - (fl + bounded_left)), 2)

        differs = bool(
            abs(eff_left_off) >= max(4.0, snap_body_tol_pt)
            or abs(width_bp - body_w) >= 12.0
            or (reg.font_size_pt is not None and abs(reg.font_size_pt - body_size_pt) >= 0.65)
            or (
                reg.baseline_pitch_pt is not None
                and body_pitch_pt is not None
                and abs(reg.baseline_pitch_pt - body_pitch_pt) >= 0.85
            )
            or not is_body_style
        )
        out[rid] = reg.model_copy(
            update={
                "left_offset_bp": eff_left_off,
                "width_bp": width_bp,
                "min_left_offset_bp": min_left_offset,
                "max_width_bp": max_w,
                "differs_from_body": differs,
            }
        )
    return out
