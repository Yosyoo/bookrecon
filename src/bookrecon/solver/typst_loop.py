"""Real Typst-in-the-loop layout constraint solver connecting PageIR, LP budget, TOC grid, and PDF metrology."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pdfplumber
from pydantic import BaseModel, Field

from ..design.frame_estimator import reproject_text_regions_to_frame
from ..design.specs import PageTemplate
from ..ir.nodes import PageIR, TOCEntryNode
from ..typst_engine.compiler import TypstCompileResult, compile_book_typst
from ..typst_engine.ir_compiler import compile_page_ir
from ..typst_engine.palette import BookTypstPalette
from .constraints import SolverParameterBounds, check_hard_constraints
from .grid_solver import GridFitSolution, solve_toc_or_grid_layout
from .typography_fit import (
    TypesetCandidateEval,
    TypographyParams,
    TypographySolveResult,
    solve_page_typography_fit,
)
from .vertical_budget import (
    OverflowMeasurement,
    VerticalBudgetSolution,
    measure_pdf_overflow_pt,
    solve_vertical_budget,
)

if TYPE_CHECKING:
    from ..bench.layout import LayoutIR
    from ..harness.page_plan import Figure
    from ..harness.text_regions import TextRegion


class TypstSolveOutcome(BaseModel):
    """Auditable outcome of a real Typst-in-the-loop layout optimization pass."""

    model_config = {"arbitrary_types_allowed": True}

    page_number: int
    template_id: str | None = None
    initial_params: TypographyParams
    winning_params: TypographyParams
    improved: bool = False
    evaluations: int = 0
    winning_body: str = ""
    winning_setup: str = ""
    winning_compile_res: Any = None
    winning_layout: Any = None
    winning_overflow: OverflowMeasurement | None = None
    vertical_budget: VerticalBudgetSolution | None = None
    grid_solution: GridFitSolution | None = None
    solve_result: TypographySolveResult | None = None
    trace_records: list[dict[str, Any]] = Field(default_factory=list)


def _count_toc_entries(page_ir: PageIR) -> int:
    return sum(1 for n in page_ir.iter_nodes() if isinstance(n, TOCEntryNode))


def _default_setup_builder(
    pw: float,
    ph: float,
    m_l: float,
    m_r: float,
    m_top: float,
    m_bot: float,
    *,
    is_odd: bool,
    header_content: str | None,
    footer_content: str | None,
    header_ascent: float,
    footer_descent: float,
    params: TypographyParams,
) -> str:
    odd_s = "true" if is_odd else "false"
    hdr_arg = f"header: [{header_content}], " if header_content else "header: none, "
    ftr_arg = f"footer: [{footer_content}], " if footer_content else "footer: none, "
    eff_ml = max(18.0, m_l - 0.5 * params.margin_width_delta_pt + params.margin_left_delta_pt)
    eff_mr = max(18.0, m_r - 0.5 * params.margin_width_delta_pt + params.margin_right_delta_pt)
    fit_lines = ""
    if abs(params.leading_scale - 1.0) > 0.002 or abs(params.block_gap_scale - 1.0) > 0.002:
        eq_gap = round(max(0.16, 0.44 * params.leading_scale * params.block_gap_scale), 3)
        fit_lines += (
            f"#LEAD_SCALE_STATE.update({params.leading_scale:.3f})\n"
            f"#set par(leading: BODY_LEADING * {params.leading_scale:.3f}, "
            f"spacing: PAR_SPACING * {params.leading_scale * params.block_gap_scale:.3f})\n"
            f"#show math.equation.where(block: true): set block(above: {eq_gap:.3f}em, below: {eq_gap:.3f}em)\n"
        )
    else:
        fit_lines += "#LEAD_SCALE_STATE.update(1.000)\n"
    if abs(params.tracking_em) > 0.0004:
        fit_lines += f"#set text(tracking: BODY_TRACKING + ({params.tracking_em:+.4f}em))\n"
    if params.first_line_indent_em is not None:
        fit_lines += f"#set par(first-line-indent: (amount: {max(0.0, params.first_line_indent_em):.2f}em, all: true))\n"
    if params.font_family_override:
        fit_lines += f'#set text(font: "{params.font_family_override}")\n'
    if params.font_weight_override:
        fit_lines += f'#set text(weight: "{params.font_weight_override}")\n'
    return (
        f"#let IS_ODD_PAGE = {odd_s}\n"
        f"#FIG_SCALE_STATE.update(1.000)\n"
        f"#set page(width: {pw:.2f}pt, height: {ph:.2f}pt, "
        f"margin: (left: {eff_ml:.2f}pt, right: {eff_mr:.2f}pt, top: {m_top:.2f}pt, bottom: {m_bot:.2f}pt), "
        f"header-ascent: {header_ascent:.2f}pt, footer-descent: {footer_descent:.2f}pt, "
        f"{hdr_arg}{ftr_arg})\n"
        f"{fit_lines}"
    )


def solve_page_ir_with_real_typst(
    page_ir: PageIR,
    *,
    theme_typ: str,
    palette: BookTypstPalette,
    work_dir: Path,
    pw: float,
    ph: float,
    m_l: float,
    m_r: float,
    m_top: float,
    m_bot: float,
    hdr_asc: float = 12.0,
    ftr_desc: float = 12.0,
    is_odd: bool = True,
    header_content: str | None = None,
    footer_content: str | None = None,
    figures: dict[str, Figure] | None = None,
    regions: dict[str, TextRegion] | None = None,
    template: PageTemplate | None = None,
    source_page: dict[str, Any] | None = None,
    source_layout: LayoutIR | None = None,
    scan_gray: np.ndarray | None = None,
    bounds: SolverParameterBounds | None = None,
    initial_params: TypographyParams | None = None,
    base_leading_pt: float = 6.0,
    body_linebox_pt: float = 9.0,
    use_mitex: bool = True,
    ppi: float = 144.0,
    max_evals: int = 7,
    enforce_body_fn: Callable[[str], str] | None = None,
    split_slots_fn: Callable[[str], tuple[str | None, str | None, str]] | None = None,
    recall_eval_fn: Callable[[Path, str], tuple[float, float] | tuple[float, float, bool]] | None = None,
) -> TypstSolveOutcome:
    """Optimize `PageIR` continuous typesetting parameters using real Typst compilations.

    Every candidate is compiled through `compile_page_ir` -> `compile_book_typst` -> real PDF
    measurement (`measure_pdf_overflow_pt` + `compare_layout` with physical `char_metrology`).
    Fonts (`text_scale=1.0`) and figures (`fig_scale=1.0`) remain strictly locked.
    """
    b = bounds or SolverParameterBounds()
    work_dir.mkdir(parents=True, exist_ok=True)
    body_h = max(80.0, ph - m_top - m_bot)
    body_w = max(80.0, pw - m_l - m_r)

    p_init = (initial_params or TypographyParams()).clamped(b)
    toc_count = _count_toc_entries(page_ir)
    grid_sol: GridFitSolution | None = None
    vert_sol: VerticalBudgetSolution | None = None

    # Analytical LP warm-start candidate for TOC / grid pages — NEVER overwrite `p_init`
    # before evaluating real Typst at `p_init` (e.g., 1.0/1.0); only use LP seed if real
    # compilation actually overflows or if LP shows genuine residual overflow!
    if toc_count >= 4 or page_ir.layout_mode == "grid":
        clean_src_n = (
            len([ln for ln in (source_page.get("lines") or []) if not ln.get("is_watermark_artifact")])
            if source_page
            else 0
        )
        n_rows = toc_count if toc_count >= 4 else clean_src_n
        if n_rows >= 4:
            base_gap = float(
                page_ir.toc_row_gap_pt
                if page_ir.toc_row_gap_pt is not None
                else (template.toc_row_gap_pt if (template and template.toc_row_gap_pt is not None) else 2.5)
            )
            top_off = float(
                page_ir.top_offset_pt
                if page_ir.top_offset_pt is not None
                else (template.top_offset_pt if (template and template.top_offset_pt is not None) else 0.0)
            )
            grid_sol = solve_toc_or_grid_layout(
                available_width_pt=body_w,
                available_height_pt=max(80.0, body_h - max(0.0, top_off)),
                row_count=n_rows,
                linebox_pt=body_linebox_pt,
                base_leading_pt=max(1.5, base_leading_pt),
                base_row_gap_pt=max(0.5, base_gap),
                columns=template.frame.columns if template else 1,
                bounds=b,
                single_line_rows=(toc_count >= 4),
            )

    # Analytical vertical budget check when source line count is known
    src_line_count = len([ln for ln in (source_page.get("lines") or []) if not ln.get("is_watermark_artifact")]) if source_page else 0
    if src_line_count >= 5 and grid_sol is None:
        vert_sol = solve_vertical_budget(
            available_height_pt=body_h,
            line_count=src_line_count,
            linebox_pt=body_linebox_pt,
            base_leading_pt=max(1.5, base_leading_pt),
            base_block_gaps_pt=max(0.0, 0.12 * src_line_count * base_leading_pt),
            bounds=b,
        )

    artifacts: dict[tuple[object, ...], dict[str, Any]] = {}
    trace_records: list[dict[str, Any]] = []
    last_compiled_key: tuple[object, ...] | None = None

    def _param_key(p: TypographyParams) -> tuple[object, ...]:
        return p.key()

    def _real_evaluate(params: TypographyParams) -> TypesetCandidateEval:
        nonlocal last_compiled_key
        key = _param_key(params)
        eff_ml = max(18.0, m_l - 0.5 * params.margin_width_delta_pt + params.margin_left_delta_pt)
        eff_mr = max(18.0, m_r - 0.5 * params.margin_width_delta_pt + params.margin_right_delta_pt)
        # Reproject ALL regions against the candidate's active frame so margins & region offsets NEVER double-compensate!
        trial_regions = (
            reproject_text_regions_to_frame(
                regions,
                page_width_pt=pw,
                frame_left_pt=eff_ml,
                frame_right_pt=pw - eff_mr,
                body_size_pt=max(7.0, body_linebox_pt / 0.80),
                body_pitch_pt=body_linebox_pt + base_leading_pt,
            )
            if regions
            else regions
        )
        trial_ir = page_ir
        if abs(params.top_offset_delta_pt) > 0.25 or abs(params.toc_row_gap_delta_pt) > 0.1:
            ir_upd: dict[str, Any] = {}
            if page_ir.top_offset_pt is not None and abs(params.top_offset_delta_pt) > 0.25:
                ir_upd["top_offset_pt"] = max(0.0, round(page_ir.top_offset_pt + params.top_offset_delta_pt, 2))
            if page_ir.toc_row_gap_pt is not None and abs(params.toc_row_gap_delta_pt) > 0.1:
                ir_upd["toc_row_gap_pt"] = max(0.5, round(page_ir.toc_row_gap_pt + params.toc_row_gap_delta_pt, 2))
            if ir_upd:
                trial_ir = page_ir.model_copy(update=ir_upd)
        try:
            raw_body = compile_page_ir(
                trial_ir,
                figures=figures,
                regions=trial_regions,
                use_mitex=use_mitex,
                template=template,
                solver_params=params,
            )
            body = enforce_body_fn(raw_body) if enforce_body_fn is not None else raw_body
            if split_slots_fn is not None:
                hdr_c, ftr_c, clean_body = split_slots_fn(body)
                eff_hdr = hdr_c if hdr_c is not None else header_content
                eff_ftr = ftr_c if ftr_c is not None else footer_content
            else:
                eff_hdr, eff_ftr, clean_body = header_content, footer_content, body
            setup = _default_setup_builder(
                pw,
                ph,
                m_l,
                m_r,
                m_top,
                m_bot,
                is_odd=is_odd,
                header_content=eff_hdr,
                footer_content=eff_ftr,
                header_ascent=hdr_asc,
                footer_descent=ftr_desc,
                params=params,
            )
            full_doc = theme_typ + "\n" + setup + "\n" + clean_body + "\n"
            comp_res: TypstCompileResult = compile_book_typst(full_doc, palette, work_dir, ppi=ppi)
            last_compiled_key = key
        except Exception as exc:  # noqa: BLE001
            ev_fail = TypesetCandidateEval(params=params, compiled=False, page_count=99)
            trace_records.append(
                {
                    "page": page_ir.page_number,
                    "params": params.model_dump(),
                    "compiled": False,
                    "error": type(exc).__name__,
                }
            )
            return ev_fail

        pdf_p = Path(comp_res.pdf_path)
        ov_meas = measure_pdf_overflow_pt(pdf_p, margin_top_pt=m_top, margin_bottom_pt=m_bot)

        delta: Any = None
        if source_page is not None and source_layout is not None and comp_res.page_images:
            from ..bench.layout import compare_layout, measure_layout

            ren_g = cv2.imread(comp_res.page_images[0], cv2.IMREAD_GRAYSCALE)
            if ren_g is not None:
                with pdfplumber.open(str(pdf_p)) as pdf:
                    if pdf.pages:
                        delta = compare_layout(
                            source_layout,
                            measure_layout(ren_g),
                            source_page,
                            pdf.pages[0].extract_text_lines(return_chars=True),
                            pdf.pages[0].chars,
                            page_count=comp_res.page_count,
                            regions=regions,
                            scan_gray=scan_gray,
                        )

        cjk_rec, fig_rec = (1.0, 1.0)
        preserved = True
        if recall_eval_fn is not None:
            measured = recall_eval_fn(pdf_p, body)
            cjk_rec, fig_rec = measured[:2]
            if len(measured) == 3:
                preserved = measured[2]

        geom_err_pp = 0.0
        brk_err = 0.0
        pitch_d = 0.0
        char_p50: float | None = None
        char_p90: float | None = None
        char_p95: float | None = None
        uniform_dx: float | None = None
        first_extra_dx: float | None = None
        max_reg_err: float | None = None
        match_cov: float | None = None
        meas_ratio: float | None = None
        if delta is not None:
            geom_err_pp = sum(abs(x or 0.0) for x in (delta.top_pp, delta.bottom_pp, delta.width_pp))
            if delta.line_break_error_rate is not None:
                brk_err = float(delta.line_break_error_rate)
            if delta.pitch_delta_pt is not None:
                pitch_d = float(delta.pitch_delta_pt)
            if (
                delta.char_pos is not None
                and delta.char_pos.p50_pt is not None
                and delta.char_pos.matched_chars >= 6
            ):
                char_p50 = float(delta.char_pos.p50_pt)
                char_p90 = float(delta.char_pos.p90_pt) if delta.char_pos.p90_pt is not None else None
                char_p95 = float(delta.char_pos.p95_pt) if delta.char_pos.p95_pt is not None else None
                match_cov = float(delta.char_pos.match_coverage)
                meas_ratio = float(delta.char_pos.measured_char_ratio)
                sig = delta.char_pos.error_signature
                if sig is not None:
                    uniform_dx = sig.uniform_dx_pt
                    first_extra_dx = sig.first_line_extra_dx_pt
            if delta.local_regions:
                reg_errs = [
                    max(abs(lr.dx_pt or 0.0), abs(lr.dy_pt or 0.0))
                    for lr in delta.local_regions
                    if lr.displacement_reliable and (lr.dx_pt is not None or lr.dy_pt is not None)
                ]
                if reg_errs:
                    max_reg_err = round(max(reg_errs), 2)

        ev = TypesetCandidateEval(
            params=params,
            compiled=True,
            page_count=comp_res.page_count,
            overflow_pt=ov_meas.overflow_pt,
            line_break_error_rate=brk_err,
            pitch_delta_pt=pitch_d,
            geometry_error_pp=round(geom_err_pp, 3),
            char_p50_pt=char_p50,
            char_p90_pt=char_p90,
            char_p95_pt=char_p95,
            uniform_dx_pt=uniform_dx,
            first_line_extra_dx_pt=first_extra_dx,
            max_region_err_pt=max_reg_err,
            match_coverage=match_cov,
            measured_char_ratio=meas_ratio,
            body_size_pt=max(7.0, body_linebox_pt / 0.80),
            base_pitch_pt=max(9.0, body_linebox_pt + base_leading_pt),
            content_preserved=preserved,
            cjk_recall=cjk_rec,
            figure_recall=fig_rec,
            image_xobjects=comp_res.total_image_xobjects,
        )
        artifacts[key] = {
            "body": body,
            "setup": setup,
            "clean_body": clean_body,
            "full_doc": full_doc,
            "compile_res": comp_res,
            "layout": delta,
            "overflow": ov_meas,
        }
        trace_records.append(
            {
                "page": page_ir.page_number,
                "template_id": page_ir.template_id,
                "params": params.model_dump(),
                "compiled": True,
                "page_count": ev.page_count,
                "content_preserved": ev.content_preserved,
                "cjk_recall": ev.cjk_recall,
                "figure_recall": ev.figure_recall,
                "overflow_pt": ev.overflow_pt,
                "pitch_delta_pt": ev.pitch_delta_pt,
                "line_break_error_rate": ev.line_break_error_rate,
                "geometry_error_pp": ev.geometry_error_pp,
                "char_p50_pt": ev.char_p50_pt,
                "loss": ev.loss(),
            }
        )
        return ev

    # Run bounded Typst-in-the-loop optimization
    solve_res = solve_page_typography_fit(
        _real_evaluate,
        initial=p_init,
        bounds=b,
        base_leading_pt=max(1.5, base_leading_pt),
        page_body_height_pt=body_h,
        max_evals=max(1, max_evals),
    )

    # Extra hard-constraint safety check on winner vs baseline
    win_ev = solve_res.best
    guard = check_hard_constraints(
        cjk_recall=win_ev.cjk_recall,
        baseline_cjk_recall=solve_res.baseline.cjk_recall,
        figure_recall=win_ev.figure_recall,
        baseline_figure_recall=solve_res.baseline.figure_recall,
        image_xobjects=win_ev.image_xobjects,
        baseline_image_xobjects=solve_res.baseline.image_xobjects,
        bounds=b,
    )
    if not guard.allowed and solve_res.baseline.compiled:
        win_ev = solve_res.baseline

    win_key = _param_key(win_ev.params)
    win_art = artifacts.get(win_key)
    if win_art is None and artifacts:
        win_key = _param_key(solve_res.baseline.params)
        win_art = artifacts.get(win_key)

    if win_art is not None:
        # Ensure `work_dir` disk artifacts match the winning candidate (last probe may have been rejected!)
        if last_compiled_key != win_key:
            win_art["compile_res"] = compile_book_typst(win_art["full_doc"], palette, work_dir, ppi=ppi)

        return TypstSolveOutcome(
            page_number=page_ir.page_number,
            template_id=page_ir.template_id,
            initial_params=p_init,
            winning_params=win_ev.params,
            improved=solve_res.improved and win_key == _param_key(solve_res.best.params),
            evaluations=solve_res.evaluations,
            winning_body=win_art["body"],
            winning_setup=win_art["setup"],
            winning_compile_res=win_art["compile_res"],
            winning_layout=win_art["layout"],
            winning_overflow=win_art["overflow"],
            vertical_budget=vert_sol,
            grid_solution=grid_sol,
            solve_result=solve_res,
            trace_records=trace_records,
        )

    return TypstSolveOutcome(
        page_number=page_ir.page_number,
        template_id=page_ir.template_id,
        initial_params=p_init,
        winning_params=p_init,
        improved=False,
        evaluations=solve_res.evaluations,
        vertical_budget=vert_sol,
        grid_solution=grid_sol,
        solve_result=solve_res,
        trace_records=trace_records,
    )
