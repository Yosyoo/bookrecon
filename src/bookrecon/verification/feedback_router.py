"""Executable multi-scale FeedbackRouter translating AttributedErrors into rollback-safe repairs (V17.4)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..design.specs import BookDesignSpec, PageTemplate, match_or_register_page_template
from ..discovery.clustering import BookDiscoveryResult
from ..discovery.features import extract_page_layout_features
from ..ir.nodes import FigureGroupNode, PageIR
from ..nontext.detect import NonTextRegion
from ..nontext.reconstruct import reconstruct_vector_diagram
from ..solver.constraints import SolverParameterBounds
from .error_attribution import AttributedError, BookAttributionReport
from .figure_fidelity import (
    FigurePolicy,
    build_retained_raster_verdict,
    classify_figure_asset,
    is_figure_class_vectorizable,
    verify_revectorized_figure,
)

if TYPE_CHECKING:
    from ..harness.page_plan import Figure
    from ..solver.typst_loop import TypstSolveOutcome


class FeedbackActionRecord(BaseModel):
    """Complete auditable record of one routed repair attempt and its accept/rollback verdict."""

    attempt: int = 1
    scope: str
    target: str
    trigger_error_type: str
    route: str
    proposed_change: dict[str, Any] = Field(default_factory=dict)
    before_metrics: dict[str, Any] = Field(default_factory=dict)
    after_metrics: dict[str, Any] = Field(default_factory=dict)
    accepted: bool = False
    rolled_back: bool = False
    reason: str = ""


def _extract_metrics_snapshot(tel: Any) -> dict[str, Any]:
    if tel is None:
        return {}
    d = tel.model_dump() if hasattr(tel, "model_dump") else dict(tel)
    lay = d.get("layout") if isinstance(d.get("layout"), dict) else {}
    cpos = lay.get("char_pos") if isinstance(lay.get("char_pos"), dict) else {}
    return {
        "page_count": d.get("page_count"),
        "overflow_pt": d.get("overflow_pt"),
        "cjk_recall": d.get("cjk_recall"),
        "figure_recall": d.get("figure_recall"),
        "image_xobjects": d.get("image_xobjects"),
        "pitch_delta_pt": lay.get("pitch_delta_pt"),
        "line_break_error_rate": lay.get("line_break_error_rate"),
        "char_p50_pt": cpos.get("p50_pt"),
        "dx_p50_pt": cpos.get("dx_p50_pt"),
        "template_id": d.get("template_id"),
    }


def _is_line_art_vectorizable(img_path: Path) -> bool:
    """Objective physics check: True only for clean bimodal diagrams, False for shaded illustrations/photos/UI."""
    fig_class, _ = classify_figure_asset(img_path, run_ocr=False)
    return is_figure_class_vectorizable(fig_class)


def attempt_revectorize_page_rasters(
    figures: dict[str, Figure],
    *,
    asset_dir: Path,
    page_work_dir: Path,
    scan_gray: np.ndarray | None = None,
    page_width_bp: float = 500.0,
    page_height_bp: float = 700.0,
    cjk_font_path: str | None = None,
    cjk_font_face_index: int = 0,
    figure_policy: FigurePolicy = "strict-vector",
) -> tuple[dict[str, Figure], list[dict[str, Any]]]:
    """Inspect raster `photo-*.png` assets, classify, safely revectorize diagrams, and audit fidelity.

    V17.6 guarantees:
      1. Shaded grayscale illustrations, screenshots, and photographs are NEVER forced through
         destructive binary contour tracing.
      2. Vectorizable diagrams with text use `separate_text=True` when a CJK font path is available,
         preserving crisp selectable OpenType labels instead of jagged polygons.
      3. Every reconstructed vector PDF MUST pass `verify_revectorized_figure()` (embedded OCR
         legibility, stroke-inflation bound, tonal preservation, structural fidelity); any
         degradation is rejected & rolled back to the clean original raster asset.
    """
    updated = dict(figures)
    notes: list[dict[str, Any]] = []
    if not figures:
        return updated, notes

    work_assets = page_work_dir / "assets"
    work_assets.mkdir(parents=True, exist_ok=True)

    for fid, fig in figures.items():
        if not fig.path.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        asset_name = Path(fig.path).name
        disk_path = asset_dir / asset_name
        if not disk_path.is_file():
            disk_path = work_assets / asset_name
        if not disk_path.is_file():
            notes.append({"figure_id": fid, "asset": fig.path, "status": "missing_on_disk"})
            continue

        crop_gray_probe = cv2.imread(str(disk_path), cv2.IMREAD_GRAYSCALE)
        bw_pt_probe = max(20.0, float(fig.box[2] - fig.box[0]))
        fig_px_per_pt = (
            float(crop_gray_probe.shape[1]) / bw_pt_probe
            if (crop_gray_probe is not None and crop_gray_probe.size > 0)
            else None
        )
        fig_class, cls_metrics = classify_figure_asset(disk_path, run_ocr=True, px_per_pt=fig_px_per_pt)
        if not is_figure_class_vectorizable(fig_class):
            verdict = build_retained_raster_verdict(
                disk_path,
                figure_id=fid,
                figure_class=fig_class,
                figure_policy=figure_policy,
                metrics=cls_metrics,
                reason=f"non_vectorizable_{fig_class}_retained_clean",
            )
            notes.append(
                {
                    "figure_id": fid,
                    "asset": fig.path,
                    "figure_class": fig_class,
                    "status": verdict.status,
                    "reason": verdict.reason,
                    "verdict": verdict.model_dump(),
                }
            )
            continue

        # Attempt pure-vector diagram reconstruction with text separation when font available
        try:
            crop_gray = cv2.imread(str(disk_path), cv2.IMREAD_GRAYSCALE)
            if crop_gray is None or crop_gray.size == 0:
                continue
            ch, cw = crop_gray.shape[:2]
            bw_pt = max(20.0, float(fig.box[2] - fig.box[0]))
            scale_pt_per_px = bw_pt / max(1.0, float(cw))
            region = NonTextRegion(
                region_index=0,
                kind="vector_diagram",
                bbox_px=(0.0, 0.0, float(cw), float(ch)),
            )
            vec_stem = f"revec-{Path(asset_name).stem}"
            vec_pdf = asset_dir / f"{vec_stem}.pdf"
            use_sep_text = bool(cjk_font_path and Path(cjk_font_path).is_file())
            reconstruct_vector_diagram(
                crop_gray,
                region,
                scale_pt_per_px,
                vec_pdf,
                caption=fig.caption,
                cjk_font_path=cjk_font_path if use_sep_text else None,
                cjk_font_face_index=cjk_font_face_index,
                separate_text=use_sep_text,
            )
            if vec_pdf.is_file() and vec_pdf.stat().st_size > 200:
                verdict = verify_revectorized_figure(
                    disk_path,
                    vec_pdf,
                    figure_id=fid,
                    figure_class=fig_class,
                    figure_policy=figure_policy,
                    check_ocr=(fig_class == "diagram_with_text"),
                    px_per_pt=fig_px_per_pt,
                )
                if verdict.accepted:
                    import shutil

                    shutil.copy2(vec_pdf, work_assets / vec_pdf.name)
                    new_rel = f"assets/{vec_pdf.name}"
                    updated[fid] = fig.model_copy(update={"path": new_rel})
                    notes.append(
                        {
                            "figure_id": fid,
                            "old_asset": fig.path,
                            "new_asset": new_rel,
                            "figure_class": fig_class,
                            "separate_text": use_sep_text,
                            "status": "revectorized_to_pdf",
                            "verdict": verdict.model_dump(),
                        }
                    )
                else:
                    # Reject & roll back visually degraded vectorization — NEVER destroy original image!
                    try:
                        vec_pdf.unlink(missing_ok=True)
                    except OSError:
                        pass
                    ret_verdict = build_retained_raster_verdict(
                        disk_path,
                        figure_id=fid,
                        figure_class=fig_class,
                        figure_policy=figure_policy,
                        reason=f"revectorize_rejected:{verdict.reason}",
                    )
                    notes.append(
                        {
                            "figure_id": fid,
                            "asset": fig.path,
                            "figure_class": fig_class,
                            "separate_text": use_sep_text,
                            "status": "revectorize_rejected_rolled_back",
                            "reason": verdict.reason,
                            "verdict": verdict.model_dump(),
                            "retained_verdict": ret_verdict.model_dump(),
                        }
                    )
            else:
                notes.append(
                    {
                        "figure_id": fid,
                        "asset": fig.path,
                        "figure_class": fig_class,
                        "status": "revectorize_empty",
                    }
                )
        except Exception as exc:  # noqa: BLE001
            notes.append(
                {
                    "figure_id": fid,
                    "asset": fig.path,
                    "figure_class": fig_class,
                    "status": f"revectorize_failed:{type(exc).__name__}",
                }
            )

    return updated, notes


def inject_missing_figures_into_ir(
    page_ir: PageIR,
    figures: dict[str, Figure],
) -> tuple[PageIR, list[str]]:
    """Deterministically bind unreferenced page figure assets into `PageIR` without losing any text blocks.

    Groups horizontally side-by-side missing figures (overlapping vertical bands) into a single
    `arrangement="row"` node, and replaces any bare figure-ID placeholder paragraph (`"F1 F2"`) in place
    so figures never vanish or stack unnecessarily into overflow due to VLM formatting slips.
    """
    from ..ir.nodes import ParagraphNode

    referenced: set[str] = set()
    for node in page_ir.iter_nodes():
        if isinstance(node, FigureGroupNode):
            referenced.update(node.asset_refs)

    missing_ids = [
        fid
        for fid in sorted(
            figures.keys(),
            key=lambda k: (figures[k].box[1], figures[k].box[0]),
        )
        if fid not in referenced
    ]
    if not missing_ids:
        return page_ir, []

    # Group missing figures that share a horizontal row (vertical bbox overlap)
    row_groups: list[list[str]] = []
    for fid in missing_ids:
        placed = False
        for grp in row_groups:
            y0_max = max(figures[k].box[1] for k in grp + [fid])
            y1_min = min(figures[k].box[3] for k in grp + [fid])
            if y1_min > y0_max:
                grp.append(fid)
                grp.sort(key=lambda k: figures[k].box[0])
                placed = True
                break
        if not placed:
            row_groups.append([fid])

    new_roots = list(page_ir.root_nodes)
    next_idx = len(new_roots) + 1
    added: list[str] = []

    for grp in row_groups:
        grp_set = set(grp)
        new_node = FigureGroupNode(
            id=f"B_rec_{next_idx}",
            semantic_role="figure_group",
            asset_refs=list(grp),
            caption=figures[grp[0]].caption if len(grp) == 1 else "",
            arrangement="row" if len(grp) >= 2 else "block",
            evidence_refs=list(grp),
        )
        next_idx += 1

        # Check if a bare placeholder paragraph (e.g., `"F2 F1"`) marks the exact slot in `new_roots`
        replaced = False
        for idx, nd in enumerate(new_roots):
            if isinstance(nd, ParagraphNode):
                toks = [t.strip() for t in nd.text.replace(",", " ").split() if t.strip()]
                if toks and set(toks).issubset(grp_set):
                    new_roots[idx] = new_node
                    replaced = True
                    break
        if not replaced:
            top_y = min(figures[k].box[1] for k in grp)
            if top_y < 200.0 and len(new_roots) > 1:
                new_roots.insert(0, new_node)
            else:
                new_roots.append(new_node)
        added.extend(grp)

    return page_ir.model_copy(update={"root_nodes": new_roots}), added


class FeedbackRouter:
    """Routes multi-scale `AttributedError` diagnoses to real repair handlers with bounded retries & rollback."""

    def __init__(self, *, max_attempts_per_key: int = 2) -> None:
        self.max_attempts_per_key = max(1, int(max_attempts_per_key))
        self.attempt_counts: dict[str, int] = {}
        self.history: list[FeedbackActionRecord] = []

    def _can_attempt(self, key: str) -> int | None:
        cur = self.attempt_counts.get(key, 0)
        if cur >= self.max_attempts_per_key:
            return None
        self.attempt_counts[key] = cur + 1
        return cur + 1

    def route_page_errors(
        self,
        errors: list[AttributedError],
        *,
        page_state: dict[str, Any],
        design_spec: BookDesignSpec | None = None,
        discovery: BookDiscoveryResult | None = None,
        run_solver_fn: Callable[[dict[str, Any], SolverParameterBounds | None], TypstSolveOutcome | None] | None = None,
        recompile_ir_fn: Callable[[dict[str, Any], PageIR], tuple[bool, Any]] | None = None,
        vlm_repair_fn: Callable[[dict[str, Any], list[AttributedError]], tuple[bool, Any]] | None = None,
        asset_dir: Path | None = None,
        cjk_font_path: str | None = None,
        cjk_font_face_index: int = 0,
        figure_policy: FigurePolicy = "strict-vector",
    ) -> list[FeedbackActionRecord]:
        """Execute actionable per-page repairs for attributed errors with strict rollback protection."""
        records: list[FeedbackActionRecord] = []
        pnum = int(page_state["pnum"])
        handled_routes_this_pass: set[str] = set()

        def _store_fidelity_notes(r_notes: list[dict[str, Any]]) -> None:
            verdicts = [
                (n.get("retained_verdict") or n.get("verdict"))
                for n in r_notes
                if isinstance(n.get("retained_verdict") or n.get("verdict"), dict)
            ]
            if verdicts:
                page_state["figure_fidelity_verdicts"] = verdicts
                bt = page_state.get("best_tel")
                if bt is not None and hasattr(bt, "figure_fidelity_verdicts"):
                    bt.figure_fidelity_verdicts = verdicts

        def _run_raster_audit_and_revectorize(trigger_attempt: int, trigger_scope: str, trigger_target: str) -> FeedbackActionRecord | None:
            if asset_dir is None or recompile_ir_fn is None or page_state.get("page_ir") is None:
                return None
            if "asset_reextraction" in handled_routes_this_pass:
                return None
            handled_routes_this_pass.add("asset_reextraction")
            b_snap = _extract_metrics_snapshot(page_state.get("best_tel"))
            old_figs = dict(page_state.get("figures") or {})
            old_exp = list(page_state.get("expected_figs") or [])
            new_figs, r_notes = attempt_revectorize_page_rasters(
                old_figs,
                asset_dir=asset_dir,
                page_work_dir=page_state["p_work"],
                scan_gray=page_state.get("scan_g"),
                page_width_bp=float(page_state.get("pw", 500.0)),
                page_height_bp=float(page_state.get("ph", 700.0)),
                cjk_font_path=cjk_font_path,
                cjk_font_face_index=cjk_font_face_index,
                figure_policy=figure_policy,
            )
            _store_fidelity_notes(r_notes)
            changed = any(n.get("status") == "revectorized_to_pdf" for n in r_notes)
            rejected_fidelity = any(n.get("status") == "revectorize_rejected_rolled_back" for n in r_notes)
            accepted = False
            if changed:
                page_state["figures"] = new_figs
                page_state["expected_figs"] = [f.path for f in new_figs.values()]
                accepted, _ = recompile_ir_fn(page_state, page_state["page_ir"])
                if not accepted:
                    page_state["figures"] = old_figs
                    page_state["expected_figs"] = old_exp
                else:
                    _store_fidelity_notes(r_notes)
            after = _extract_metrics_snapshot(page_state.get("best_tel"))
            if accepted:
                reason = "raster_revectorized_fidelity_verified"
            elif rejected_fidelity and not changed:
                reason = "revectorize_rejected_by_fidelity_gate"
            elif not changed:
                reason = "non_vectorizable_raster_retained_clean"
            else:
                reason = "revectorize_regressed_rolled_back"
            rec = FeedbackActionRecord(
                attempt=trigger_attempt,
                scope=trigger_scope,
                target=trigger_target,
                trigger_error_type="raster_xobject_leak",
                route="asset_reextraction",
                proposed_change={"reextraction_notes": r_notes, "figure_policy": figure_policy},
                before_metrics=b_snap,
                after_metrics=after,
                accepted=accepted,
                rolled_back=(changed and not accepted) or rejected_fidelity,
                reason=reason,
            )
            records.append(rec)
            self.history.append(rec)
            return rec

        for err in errors:
            key = f"page:{pnum}:{err.route}:{err.error_type}"
            attempt = self._can_attempt(key)
            if attempt is None:
                continue

            before = _extract_metrics_snapshot(page_state.get("best_tel"))

            # 1. Constraint solver route (overflow / pitch drift / line break / tracking)
            if err.route == "constraint_solver" and "constraint_solver" not in handled_routes_this_pass:
                if run_solver_fn is None or page_state.get("page_ir") is None:
                    continue
                handled_routes_this_pass.add("constraint_solver")
                # Expand bounds cleanly within verified physical tolerances according to error type
                bounds = SolverParameterBounds(
                    leading_scale=(0.86, 1.10),
                    tracking_em=(-0.03, 0.035),
                    block_gap_scale=(0.72, 1.25),
                    margin_width_delta_pt=(-12.0, 12.0)
                    if err.error_type in {"body_width_or_linebreak", "tracking_or_font_width_drift"}
                    else (0.0, 0.0),
                )
                outcome = run_solver_fn(page_state, bounds)
                after = _extract_metrics_snapshot(page_state.get("best_tel"))
                rec = FeedbackActionRecord(
                    attempt=attempt,
                    scope=err.scope,
                    target=err.target,
                    trigger_error_type=err.error_type,
                    route=err.route,
                    proposed_change={
                        "bounds": bounds.model_dump(),
                        "winning_params": outcome.winning_params.model_dump() if outcome else None,
                        "evaluations": outcome.evaluations if outcome else 0,
                    },
                    before_metrics=before,
                    after_metrics=after,
                    accepted=bool(outcome and outcome.improved),
                    rolled_back=not bool(outcome and outcome.improved),
                    reason="solver_improved_real_typst" if (outcome and outcome.improved) else "solver_no_gain_kept_incumbent",
                )
                records.append(rec)
                self.history.append(rec)
                continue

            # 2. Missing figure recovery route (deterministic IR asset binding + chained fidelity audit)
            if err.error_type == "figure_missing" and page_state.get("figures") and page_state.get("page_ir") is not None:
                if recompile_ir_fn is None:
                    continue
                old_ir: PageIR = page_state["page_ir"]
                patched_ir, added_ids = inject_missing_figures_into_ir(old_ir, page_state["figures"])
                if added_ids:
                    accepted, _new_tel = recompile_ir_fn(page_state, patched_ir)
                    after = _extract_metrics_snapshot(page_state.get("best_tel"))
                    rec = FeedbackActionRecord(
                        attempt=attempt,
                        scope=err.scope,
                        target=err.target,
                        trigger_error_type=err.error_type,
                        route="figure_asset_recovery",
                        proposed_change={"injected_figure_ids": added_ids},
                        before_metrics=before,
                        after_metrics=after,
                        accepted=accepted,
                        rolled_back=not accepted,
                        reason="injected_missing_figures_compiled" if accepted else "figure_injection_rolled_back",
                    )
                    records.append(rec)
                    self.history.append(rec)
                    # V17.6: Immediately chain classification + fidelity-gated vectorization on recovered assets!
                    if accepted and (page_state.get("best_tel") and getattr(page_state["best_tel"], "image_xobjects", 0) > 0):
                        _run_raster_audit_and_revectorize(attempt, err.scope, err.target)
                    continue

            # 3. Raster XObject leak route -> classify, safely revectorize & audit region fidelity
            if err.route == "asset_reextraction" and err.error_type == "raster_xobject_leak":
                _run_raster_audit_and_revectorize(attempt, err.scope, err.target)
                continue

            # 4. Template mismatch re-matching route
            if (
                err.route == "template_calibration"
                and err.error_type == "template_mismatch"
                and design_spec is not None
                and discovery is not None
                and page_state.get("scan_g") is not None
            ):
                feat = extract_page_layout_features(
                    page_state["scan_g"],
                    page_number=pnum,
                    width_bp=float(page_state.get("pw", 500.0)),
                    height_bp=float(page_state.get("ph", 700.0)),
                )
                vlm_ptype = page_state["plan"].page_type if page_state.get("plan") is not None else None
                new_tmpl, new_match = match_or_register_page_template(
                    feat, discovery, design_spec, vlm_page_type=vlm_ptype
                )
                old_tid = page_state.get("template_id")
                page_state["template"] = new_tmpl
                page_state["template_id"] = new_tmpl.template_id
                page_state["template_match"] = new_match
                accepted = False
                if recompile_ir_fn is not None and page_state.get("page_ir") is not None:
                    updated_ir = page_state["page_ir"].model_copy(update={"template_id": new_tmpl.template_id})
                    accepted, _ = recompile_ir_fn(page_state, updated_ir)
                after = _extract_metrics_snapshot(page_state.get("best_tel"))
                rec = FeedbackActionRecord(
                    attempt=attempt,
                    scope=err.scope,
                    target=err.target,
                    trigger_error_type=err.error_type,
                    route=err.route,
                    proposed_change={
                        "old_template_id": old_tid,
                        "new_template_id": new_tmpl.template_id,
                        "confidence": new_match.confidence,
                    },
                    before_metrics=before,
                    after_metrics=after,
                    accepted=accepted or (new_tmpl.template_id != old_tid),
                    rolled_back=False,
                    reason="template_rematched_and_registered",
                )
                records.append(rec)
                self.history.append(rec)
                continue

            # 5. VLM semantic repair route
            if err.route == "vlm_semantic_repair" and vlm_repair_fn is not None and "vlm_semantic_repair" not in handled_routes_this_pass:
                handled_routes_this_pass.add("vlm_semantic_repair")
                vlm_errs = [e for e in errors if e.route == "vlm_semantic_repair"]
                accepted, _ = vlm_repair_fn(page_state, vlm_errs)
                after = _extract_metrics_snapshot(page_state.get("best_tel"))
                rec = FeedbackActionRecord(
                    attempt=attempt,
                    scope=err.scope,
                    target=err.target,
                    trigger_error_type=err.error_type,
                    route=err.route,
                    proposed_change={"vlm_defect_types": [e.error_type for e in vlm_errs]},
                    before_metrics=before,
                    after_metrics=after,
                    accepted=accepted,
                    rolled_back=not accepted,
                    reason="vlm_repair_accepted" if accepted else "vlm_repair_rejected_or_unchanged",
                )
                records.append(rec)
                self.history.append(rec)

        return records

    def route_book_and_template_errors(
        self,
        report: BookAttributionReport,
        *,
        design_spec: BookDesignSpec,
        apply_template_update_fn: Callable[[str, PageTemplate], tuple[bool, dict[str, Any], dict[str, Any]]] | None = None,
        apply_book_update_fn: Callable[[AttributedError], tuple[bool, dict[str, Any], dict[str, Any]]] | None = None,
        base_leading_pt: float = 6.0,
    ) -> list[FeedbackActionRecord]:
        """Execute book-level and template-level calibration actions from `attribute_book_errors()`."""
        records: list[FeedbackActionRecord] = []

        # Book-level systematic corrections (pitch drift, margin shift)
        for err in report.book_errors:
            key = f"book:{err.error_type}"
            attempt = self._can_attempt(key)
            if attempt is None or apply_book_update_fn is None:
                continue
            accepted, before_m, after_m = apply_book_update_fn(err)
            rec = FeedbackActionRecord(
                attempt=attempt,
                scope="book",
                target=err.target,
                trigger_error_type=err.error_type,
                route=err.route,
                proposed_change=dict(err.evidence),
                before_metrics=before_m,
                after_metrics=after_m,
                accepted=accepted,
                rolled_back=not accepted,
                reason="book_design_calibrated" if accepted else "book_design_rolled_back",
            )
            records.append(rec)
            self.history.append(rec)

        # Template-level shared corrections (shared overflow or shared pitch drift across template pages)
        for tid, t_errs in report.template_errors.items():
            tmpl = design_spec.templates.get(tid)
            if tmpl is None or apply_template_update_fn is None:
                continue
            for err in t_errs:
                key = f"template:{tid}:{err.error_type}"
                attempt = self._can_attempt(key)
                if attempt is None:
                    continue
                proposal = tmpl.model_copy(deep=True)
                change_desc: dict[str, Any] = {}
                if err.error_type == "template_pitch_drift":
                    med_p = float(err.evidence.get("median_pitch_delta_pt", 0.0) or 0.0)
                    if abs(med_p) < 0.25 or base_leading_pt <= 0.5:
                        continue
                    new_scale = round(
                        max(0.86, min(1.12, tmpl.leading_scale * (1.0 - med_p / base_leading_pt))),
                        4,
                    )
                    proposal.leading_scale = new_scale
                    change_desc = {"leading_scale": new_scale, "median_pitch_delta_pt": med_p}
                elif err.error_type == "template_systematic_overflow":
                    new_scale = round(max(0.88, tmpl.leading_scale * 0.94), 4)
                    new_gap = round(max(0.75, tmpl.block_gap_scale * 0.88), 4)
                    proposal.leading_scale = new_scale
                    proposal.block_gap_scale = new_gap
                    if proposal.toc_row_gap_pt is not None:
                        proposal.toc_row_gap_pt = round(max(0.5, proposal.toc_row_gap_pt * 0.85), 2)
                    change_desc = {
                        "leading_scale": new_scale,
                        "block_gap_scale": new_gap,
                        "toc_row_gap_pt": proposal.toc_row_gap_pt,
                    }
                else:
                    continue

                accepted, before_m, after_m = apply_template_update_fn(tid, proposal)
                if accepted:
                    design_spec.templates[tid] = proposal
                    tmpl = proposal
                rec = FeedbackActionRecord(
                    attempt=attempt,
                    scope="template",
                    target=tid,
                    trigger_error_type=err.error_type,
                    route=err.route,
                    proposed_change=change_desc,
                    before_metrics=before_m,
                    after_metrics=after_m,
                    accepted=accepted,
                    rolled_back=not accepted,
                    reason="template_calibrated" if accepted else "template_calibration_rolled_back",
                )
                records.append(rec)
                self.history.append(rec)

        return records
