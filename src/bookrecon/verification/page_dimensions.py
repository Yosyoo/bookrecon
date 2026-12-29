"""Structured 5-dimension page verification & page-type grouped diagnostics (V18.0).

Separates content, geometry, typography, graphics, and visual verdicts so that:
  1. Visual `NO DEFECTS` is strictly visual opinion on one render revision and NEVER hides
     failing geometry/typography/graphics/content evidence.
  2. Any post-QA render mutation invalidates prior visual approval via `render_revision`.
  3. Reports explicitly expose evidence, unknown items, blockers, rollback rates, and
     unmatched char rates grouped by page semantic role / layout mode.
"""

from __future__ import annotations

import hashlib
from statistics import median
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

DimensionStatus = Literal["pass", "fail", "review", "unknown"]


class DimensionVerdict(BaseModel):
    """Auditable verdict for a single verification dimension."""

    status: DimensionStatus = "unknown"
    evidence: dict[str, Any] = Field(default_factory=dict)
    unknown: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)


class PageVerificationDimensions(BaseModel):
    """Five orthogonal verification dimensions; `overall_passed` never masks a failing dimension."""

    page_number: int
    semantic_role: str = "body"
    layout_mode: str = "flow"
    render_revision: int = 0
    verified_render_sha256: str = ""
    content: DimensionVerdict = Field(default_factory=DimensionVerdict)
    geometry: DimensionVerdict = Field(default_factory=DimensionVerdict)
    typography: DimensionVerdict = Field(default_factory=DimensionVerdict)
    graphics: DimensionVerdict = Field(default_factory=DimensionVerdict)
    visual: DimensionVerdict = Field(default_factory=DimensionVerdict)
    overall_passed: bool = False
    unmet_dimensions: list[str] = Field(default_factory=list)


def compute_render_artifact_sha256(
    body: str | None,
    setup: str | None,
    theme_typ: str | None = None,
    figure_paths: list[str] | None = None,
) -> str:
    """Stable digest binding visual verification strictly to the exact rendered Typst inputs."""
    h = hashlib.sha256()
    h.update((theme_typ or "").encode("utf-8", errors="ignore"))
    h.update(b"\x00")
    h.update((setup or "").encode("utf-8", errors="ignore"))
    h.update(b"\x00")
    h.update((body or "").encode("utf-8", errors="ignore"))
    h.update(b"\x00")
    for fp in sorted(figure_paths or []):
        h.update(fp.encode("utf-8", errors="ignore"))
        h.update(b"|")
    return h.hexdigest()[:16]


def has_reliable_geometry_trigger(tel: Any) -> tuple[bool, list[str]]:
    """Return `(triggered, reasons)` when reliable physical geometry evidence requires optimization.

    Ensures a visual `NO DEFECTS` reply NEVER suppresses or bypasses reliable geometric solving.
    """
    reasons: list[str] = []
    if tel is None:
        return False, reasons
    if getattr(tel, "layout_mode", "") == "blank":
        return False, reasons
    if getattr(tel, "page_count", 1) > 1 or float(getattr(tel, "overflow_pt", 0.0) or 0.0) > 0.5:
        reasons.append(f"overflow(pages={getattr(tel, 'page_count', 1)},pt={getattr(tel, 'overflow_pt', 0.0)})")
    lay = getattr(tel, "layout", None)
    if lay is not None:
        cp = getattr(lay, "char_pos", None)
        if cp is not None:
            matched = int(getattr(cp, "matched_chars", 0) or 0)
            meas_ratio = float(getattr(cp, "measured_char_ratio", 0.0) or 0.0)
            cov = float(getattr(cp, "match_coverage", 0.0) or 0.0)
            p50 = getattr(cp, "p50_pt", None)
            if matched >= 12 and cov >= 0.40 and meas_ratio >= 0.20 and p50 is not None and float(p50) >= 12.0:
                reasons.append(f"char_p50_high({float(p50):.2f}pt,meas_ratio={meas_ratio:.2f})")
            sig = getattr(cp, "error_signature", None)
            if sig is not None and int(getattr(sig, "sample_count", 0) or 0) >= 15:
                udx = abs(float(getattr(sig, "uniform_dx_pt", 0.0) or 0.0))
                if udx >= 6.0:
                    reasons.append(f"uniform_dx_shift({udx:.2f}pt)")
        brk = getattr(lay, "line_break_error_rate", None)
        elig = int(getattr(lay, "eligible_breaks", 0) or 0)
        if elig >= 4 and brk is not None and float(brk) >= 0.25:
            reasons.append(f"line_break_error({float(brk):.2f},n={elig})")
        pitch = getattr(lay, "pitch_delta_pt", None)
        if pitch is not None and abs(float(pitch)) >= 0.8:
            reasons.append(f"pitch_drift({float(pitch):+.2f}pt)")
    return bool(reasons), reasons


def lost_dominant_dark_region(scan: np.ndarray, render: np.ndarray) -> bool:
    """Flag wholesale loss of a dark page field even if OCR saw no glyphs in it.

    Only a review signal. This neither labels artwork nor optimizes pixel differences.
    """
    if not scan.size or not render.size:
        return False
    return bool(np.mean(scan < 128) > 0.5 and np.mean(render < 128) < 0.1)


def build_page_verification_dimensions(
    tel: Any,
    *,
    semantic_role: str | None = None,
    figure_policy: str = "strict-vector",
    embedded_font_audit: dict[str, Any] | None = None,
    style_ids_on_page: list[str] | None = None,
    effective_style_ids: set[str] | None = None,
    style_run_audits: list[dict[str, Any]] | None = None,
    lost_dark_region: bool = False,
    render_revision: int = 0,
    current_render_sha256: str = "",
    verified_render_sha256: str = "",
) -> PageVerificationDimensions:
    """Build a transparent 5-dimension verification verdict for one reconstructed page."""
    d = tel.model_dump() if hasattr(tel, "model_dump") else dict(tel)
    pnum = int(d.get("page_number", 0))
    sem_role = str(semantic_role or d.get("semantic_role") or ("blank" if d.get("layout_mode") == "blank" else "body"))
    layout_mode = str(d.get("layout_mode") or "flow")
    is_blank = layout_mode == "blank" or d.get("page_status") == "blank"

    # 1. Content dimension
    c_blockers: list[str] = []
    c_unknown: list[str] = []
    if d.get("compiled_via_fallback") or not d.get("compiled"):
        c_blockers.append("compiled_via_ocr_fallback")
    if not is_blank:
        if d.get("missing_lines"):
            c_blockers.append(f"missing_lines:{len(d['missing_lines'])}")
        if float(d.get("cjk_recall", 1.0) or 0.0) < 0.96:
            c_blockers.append(f"cjk_recall_low:{d.get('cjk_recall')}")
        if float(d.get("bigram_recall", 1.0) or 0.0) < 0.93:
            c_blockers.append(f"bigram_recall_low:{d.get('bigram_recall')}")
        if float(d.get("num_token_recall", 1.0) or 0.0) < 1.0:
            c_blockers.append(f"num_token_recall_low:{d.get('num_token_recall')}")
        if d.get("missing_tables"):
            c_blockers.append(f"missing_tables:{d['missing_tables']}")
        if float(d.get("formula_recall", 1.0) or 0.0) < 1.0 or d.get("missing_formulas"):
            c_blockers.append(f"formula_recall:{d.get('formula_recall')}")
        if d.get("bare_math_leaks") or d.get("literal_dollar_leaks"):
            c_blockers.append("math_markup_leak")
    if d.get("fragment_issues"):
        c_blockers.append(f"source_fragment_issues:{len(d['fragment_issues'])}")
    if lost_dark_region:
        c_unknown.append("unaccounted_dark_region")
    content_v = DimensionVerdict(
        status="fail" if c_blockers else ("unknown" if c_unknown else "pass"),
        evidence={
            "compiled": bool(d.get("compiled")),
            "compiled_via_fallback": bool(d.get("compiled_via_fallback")),
            "cjk_recall": d.get("cjk_recall"),
            "bigram_recall": d.get("bigram_recall"),
            "num_token_recall": d.get("num_token_recall"),
            "formula_recall": d.get("formula_recall"),
            "missing_lines_count": len(d.get("missing_lines") or []),
            "fragment_issues": d.get("fragment_issues", []),
        },
        unknown=c_unknown,
        blockers=c_blockers,
    )

    # 2. Geometry dimension
    g_blockers: list[str] = []
    g_unknown: list[str] = []
    lay = d.get("layout") if isinstance(d.get("layout"), dict) else {}
    cp = lay.get("char_pos") if isinstance(lay.get("char_pos"), dict) else {}
    if int(d.get("page_count", 1) or 1) != 1:
        g_blockers.append(f"page_overflow:{d.get('page_count')}_pages")
    if int(d.get("char_overlap_collisions", 0) or 0) > 0:
        g_blockers.append(f"char_collisions:{d.get('char_overlap_collisions')}")
    unmatched_rate = None
    if not is_blank:
        if not cp:
            g_unknown.append("char_pos_unavailable")
        else:
            cov = float(cp.get("match_coverage", 0.0) or 0.0)
            unmatched_rate = round(max(0.0, 1.0 - cov), 4)
            src_n = int(cp.get("source_chars", 0) or 0)
            matched = int(cp.get("matched_chars", 0) or 0)
            meas_ratio = float(cp.get("measured_char_ratio", 0.0) or 0.0)
            p50 = cp.get("p50_pt")
            p95 = cp.get("p95_pt")
            if meas_ratio < 0.5:
                g_unknown.append(f"partial_estimated_char_centers(measured_ratio={meas_ratio:.2f})")
            if src_n >= 20 and cov < 0.5:
                g_blockers.append(f"low_char_match_coverage:{cov:.2f}")
            if matched >= 12 and cov >= 0.4 and ((p50 is not None and float(p50) >= 12.0) or (p95 is not None and float(p95) >= 28.0)):
                g_blockers.append(f"char_pos_deviation(p50={p50},p95={p95})")
        brk = lay.get("line_break_error_rate")
        elig = int(lay.get("eligible_breaks", 0) or 0)
        if elig == 0:
            g_unknown.append("no_eligible_line_breaks")
        elif brk is not None and float(brk) >= 0.25:
            g_blockers.append(f"line_break_error:{brk:.2f}({elig}_breaks)")
        pitch = lay.get("pitch_delta_pt")
        if pitch is not None and abs(float(pitch)) >= 0.8:
            g_blockers.append(f"pitch_delta:{pitch:+.2f}pt")
    geom_status: DimensionStatus = (
        "pass" if (is_blank and not g_blockers) else ("fail" if g_blockers else ("unknown" if g_unknown else "pass"))
    )
    geometry_v = DimensionVerdict(
        status=geom_status,
        evidence={
            "page_count": d.get("page_count", 1),
            "overflow_pt": d.get("overflow_pt", 0.0),
            "char_p50_pt": cp.get("p50_pt"),
            "char_p90_pt": cp.get("p90_pt"),
            "char_p95_pt": cp.get("p95_pt"),
            "measured_char_ratio": cp.get("measured_char_ratio"),
            "match_coverage": cp.get("match_coverage"),
            "unmatched_char_rate": unmatched_rate,
            "line_break_error_rate": lay.get("line_break_error_rate"),
            "eligible_breaks": lay.get("eligible_breaks", 0),
            "pitch_delta_pt": lay.get("pitch_delta_pt"),
            "char_overlap_collisions": d.get("char_overlap_collisions", 0),
        },
        unknown=g_unknown,
        blockers=g_blockers,
    )

    # 3. Typography dimension
    t_blockers: list[str] = []
    t_unknown: list[str] = []
    sids = list(style_ids_on_page or [])
    eff_set = effective_style_ids or set()
    ineff_styles = [sid for sid in sids if effective_style_ids is not None and sid not in eff_set]
    if style_run_audits is not None:
        # Node-local checks supersede book inventory (including measured per-block overrides).
        ineff_styles = sorted({r["style_id"] for r in style_run_audits if r["status"] == "fail"})
        for r in style_run_audits:
            if r["status"] == "unknown":
                t_unknown.append(f"unverified_run:{r['node_id']}")
        if set(sids) - {r["style_id"] for r in style_run_audits}:
            t_unknown.append("unverified_style_references")
    elif sids and effective_style_ids is None:
        t_unknown.append("style_audit_unavailable")
    if ineff_styles:
        t_blockers.append(f"ineffective_style_ids:{ineff_styles}")
    fallback_roles: list[str] = []
    if embedded_font_audit:
        for ra in embedded_font_audit.get("role_audits") or []:
            if isinstance(ra, dict) and ra.get("selection_reason") == "unexpected_fallback":
                fallback_roles.append(f"{ra.get('role')}:{ra.get('requested_family')}")
        if embedded_font_audit.get("missing_glyph_count", 0) > 0:
            t_blockers.append(f"missing_glyphs:{embedded_font_audit['missing_glyph_count']}")
    elif not is_blank:
        t_unknown.append("embedded_font_audit_unavailable")
    if fallback_roles:
        t_blockers.append(f"unexpected_font_fallback:{fallback_roles}")
    if d.get("missing_blockquote"):
        t_blockers.append("missing_blockquote_style")
    typo_status: DimensionStatus = "fail" if t_blockers else ("unknown" if (t_unknown and not is_blank) else "pass")
    typography_v = DimensionVerdict(
        status=typo_status,
        evidence={
            "style_ids_on_page": sids,
            "style_runs": style_run_audits,
            "ineffective_style_ids": ineff_styles,
            "unexpected_fallback_roles": fallback_roles,
            "style_violations_stripped": d.get("style_violations_stripped", 0),
        },
        unknown=t_unknown,
        blockers=t_blockers,
    )

    # 4. Graphics dimension
    gr_blockers: list[str] = []
    gr_unknown: list[str] = []
    if d.get("missing_figures") or float(d.get("figure_recall", 1.0) or 0.0) < 1.0:
        gr_blockers.append(f"missing_figures:{d.get('missing_figures') or []}")
    if d.get("unverified_figures"):
        gr_blockers.append(f"unverified_figures:{len(d['unverified_figures'])}")
    fig_audits = [fa for fa in (d.get("figure_fidelity_verdicts") or []) if isinstance(fa, dict)]
    n_xobj = int(d.get("image_xobjects", 0) or 0)
    vec_ok = sum(1 for fa in fig_audits if fa.get("status") == "vectorized_verified")
    ret_clean = sum(
        1 for fa in fig_audits if fa.get("status") in {"unvectorizable_raster_retained", "verified_raster_asset"}
    )
    rej_rb = sum(1 for fa in fig_audits if fa.get("status") == "revectorize_rejected_rolled_back")
    if n_xobj > 0:
        all_audited = bool(fig_audits) and all(
            fa.get("status") in {"verified_raster_asset", "unvectorizable_raster_retained", "revectorize_rejected_rolled_back"}
            for fa in fig_audits
        )
        if figure_policy == "strict-vector":
            gr_blockers.append(
                "strict_vector_retained_unvectorizable_raster" if all_audited else f"unexplained_raster_xobjects:{n_xobj}"
            )
        elif not all_audited:
            gr_blockers.append(f"unaudited_raster_xobjects:{n_xobj}")
    if lost_dark_region:
        gr_unknown.append("unaccounted_dark_region")
    graphics_v = DimensionVerdict(
        status="fail" if gr_blockers else ("unknown" if gr_unknown else "pass"),
        evidence={
            "figure_policy": figure_policy,
            "figure_recall": d.get("figure_recall", 1.0),
            "image_xobjects": n_xobj,
            "vectorized_verified": vec_ok,
            "retained_raster_clean": ret_clean,
            "revectorize_rejected_rolled_back": rej_rb,
        },
        unknown=gr_unknown,
        blockers=gr_blockers,
    )

    # 5. Visual dimension (strictly bound to current render_revision & sha256!)
    v_blockers: list[str] = []
    v_unknown: list[str] = []
    vis_ok = bool(d.get("visual_verified"))
    vis_blk = str(d.get("visual_verify_blocker") or "")
    if vis_ok and not (current_render_sha256 and verified_render_sha256):
        vis_ok = False
        v_unknown.append("unbound_visual_approval")
    elif vis_ok and current_render_sha256 != verified_render_sha256:
        vis_ok = False
        v_blockers.append("stale_visual_approval_sha_mismatch")
    if not vis_ok:
        if vis_blk and vis_blk not in v_blockers:
            v_blockers.append(vis_blk)
        elif not v_blockers and not is_blank:
            v_unknown.append("visual_qa_not_completed_on_final_render")
    vis_status: DimensionStatus = "pass" if vis_ok else ("fail" if v_blockers else "unknown")
    visual_v = DimensionVerdict(
        status=vis_status,
        evidence={
            "visual_verified": vis_ok,
            "render_revision": render_revision,
            "current_render_sha256": current_render_sha256,
            "verified_render_sha256": verified_render_sha256,
            "blocker": vis_blk,
        },
        unknown=v_unknown,
        blockers=v_blockers,
    )

    dim_map = {
        "content": content_v,
        "geometry": geometry_v,
        "typography": typography_v,
        "graphics": graphics_v,
        "visual": visual_v,
    }
    unmet = [k for k, v in dim_map.items() if v.status != "pass" or v.blockers or v.unknown]
    return PageVerificationDimensions(
        page_number=pnum,
        semantic_role=sem_role,
        layout_mode=layout_mode,
        render_revision=render_revision,
        verified_render_sha256=verified_render_sha256,
        content=content_v,
        geometry=geometry_v,
        typography=typography_v,
        graphics=graphics_v,
        visual=visual_v,
        overall_passed=len(unmet) == 0,
        unmet_dimensions=unmet,
    )


def summarize_verification_by_page_type(
    page_dimensions: list[PageVerificationDimensions],
    page_tels: list[Any],
    feedback_history: list[Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate pass/fail/fallback/rollback/unmatched metrics grouped by page semantic role."""
    tel_by_p = {
        int(t.page_number if hasattr(t, "page_number") else t["page_number"]): (
            t.model_dump() if hasattr(t, "model_dump") else dict(t)
        )
        for t in page_tels
    }
    rb_by_p: dict[int, int] = {}
    act_by_p: dict[int, int] = {}
    for rec in feedback_history or []:
        rd = rec.model_dump() if hasattr(rec, "model_dump") else dict(rec)
        tgt = str(rd.get("target") or "")
        if tgt.startswith("page:"):
            parts = tgt.split(":")
            if len(parts) >= 2 and parts[1].isdigit():
                pn = int(parts[1])
                act_by_p[pn] = act_by_p.get(pn, 0) + 1
                if rd.get("rolled_back"):
                    rb_by_p[pn] = rb_by_p.get(pn, 0) + 1

    groups: dict[str, list[PageVerificationDimensions]] = {}
    for pd in page_dimensions:
        key = f"{pd.semantic_role}/{pd.layout_mode}"
        groups.setdefault(key, []).append(pd)

    out: dict[str, dict[str, Any]] = {}
    for key, items in sorted(groups.items()):
        pnums = [it.page_number for it in items]
        p50s = [
            float(it.geometry.evidence["char_p50_pt"])
            for it in items
            if it.geometry.evidence.get("char_p50_pt") is not None
        ]
        p95s = [
            float(it.geometry.evidence["char_p95_pt"])
            for it in items
            if it.geometry.evidence.get("char_p95_pt") is not None
        ]
        unmatched = [
            float(it.geometry.evidence["unmatched_char_rate"])
            for it in items
            if it.geometry.evidence.get("unmatched_char_rate") is not None
        ]
        fallbacks = sum(1 for pn in pnums if tel_by_p.get(pn, {}).get("compiled_via_fallback"))
        tot_acts = sum(act_by_p.get(pn, 0) for pn in pnums)
        tot_rbs = sum(rb_by_p.get(pn, 0) for pn in pnums)
        out[key] = {
            "pages": pnums,
            "page_count": len(items),
            "overall_passed": sum(1 for it in items if it.overall_passed),
            "visual_passed": sum(1 for it in items if it.visual.status == "pass"),
            "geometry_passed": sum(1 for it in items if it.geometry.status == "pass"),
            "content_passed": sum(1 for it in items if it.content.status == "pass"),
            "graphics_passed": sum(1 for it in items if it.graphics.status == "pass"),
            "typography_passed": sum(1 for it in items if it.typography.status == "pass"),
            "fallback_pages": fallbacks,
            "feedback_actions": tot_acts,
            "feedback_rollbacks": tot_rbs,
            "rollback_rate": round(tot_rbs / tot_acts, 4) if tot_acts > 0 else 0.0,
            "median_char_p50_pt": round(float(median(p50s)), 3) if p50s else None,
            "median_char_p95_pt": round(float(median(p95s)), 3) if p95s else None,
            "mean_unmatched_char_rate": round(sum(unmatched) / len(unmatched), 4) if unmatched else None,
        }
    return out
