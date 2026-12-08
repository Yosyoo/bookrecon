"""BookRecon v2 unified end-to-end inverse typesetting pipeline (S0 -> S9)."""

from __future__ import annotations

import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import VLMConfig
from .content import decode_book_to_program
from .facsimile import run_facsimile_reconstruction
from .forward import estimate_degradation, render_pdf_page_gray
from .glyphs import (
    CandidateFont,
    build_glyph_atlas,
    reconstruct_font_from_atlas,
    retrieve_font_from_atlas,
)
from .harness import run_harness_reconstruction_loop, run_open_ai_typst_harness
from .loop import refine_page_closed_loop
from .measure import iter_native_pages, measure_book
from .program import GeometryField, SimilarityTransform
from .spec import invert_book_hierarchy, invert_book_spec
from .tex import (
    extract_semantic_book,
    infer_book_template_from_program,
    run_tex_visual_feedback_loop,
)
from .typeset import compile_and_render_book_program
from .typst_engine import build_rich_book_ir
from .util import file_hash, write_json


def run_v2_book_pipeline(
    pdf_path: str | Path,
    output_dir: str | Path,
    *,
    measure_excluded: Sequence[int] = (),
    measure_max_pages: int | None = None,
    atlas_pages: Sequence[int] | None = None,
    atlas_max_pages: int = 8,
    hierarchy_pages: Sequence[int] | None = None,
    hierarchy_max_pages: int = 8,
    decode_pages: list[int] | None = None,
    decode_max_pages: int | None = None,
    refine_pages: Sequence[int] | None = None,
    refine_max_rounds: int = 3,
    force_reconstruct_font: bool = False,
    use_pdf_scale_hint: bool = True,
    use_paddle_vl: bool = True,
    vl_model_dir: str | Path = "models/PaddleOCR-VL-1.6",
    vlm_config: VLMConfig | None = None,
    engine: str = "typst",
    emit_tex: bool = False,
    emit_legacy_native: bool | None = None,
    dpi: int = 144,
) -> dict[str, Any]:
    """Run the complete S0 -> S9 BookRecon v2 pipeline and write the L4 deliverable bundle.

    Deliverables written to `output_dir`:
      - `book.pdf`: verified zero-raster full-vector searchable PDF
      - `book.program.json`: recompilable L4 publisher specification + content + layout + exceptions
      - `fonts/`: retrieved font metadata and/or reconstructed `.ttf`
      - `measure.json`, `spec.json`, `degradation.json`, `compile-verification.json`
      - `refine/page-NNNN/loop.jsonl` & `review.html` (with triptych comparisons)
      - `summary.json`
    """
    t0 = time.monotonic()
    src = Path(pdf_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # S0 + S2: Full-resolution subpixel measurement across the book
    meas = measure_book(src, excluded=measure_excluded, max_pages=measure_max_pages)
    write_json(out / "measure.json", meas.model_dump())
    if meas.body_cluster is None:
        raise RuntimeError("S2 failed to identify a body typography cluster")

    # S3 (M1): Discrete publisher specification inversion
    inv = invert_book_spec(meas, use_pdf_scale_hint=use_pdf_scale_hint)
    write_json(out / "spec.json", inv.model_dump())
    spec = inv.best.spec

    # S8 (M3): Scan degradation estimation from native pages
    excl_set = set(measure_excluded)
    deg_samples = [
        g for _, g, _, _ in iter_native_pages(src, excluded=excl_set, max_pages=8)
    ][:6]
    deg = estimate_degradation(deg_samples)

    # S4 (M2): Multi-instance 4x super-resolved glyph atlas + forward-domain font retrieval
    fonts_dir = out / "fonts"
    fonts_dir.mkdir(exist_ok=True)
    atlas = build_glyph_atlas(
        src,
        body_pitch_px=meas.body_cluster.char_pitch_px.median,
        degradation=deg,
        output_dir=fonts_dir / "atlas",
        page_numbers=atlas_pages,
        max_pages=atlas_max_pages,
        min_instances=3,
        max_chars=150,
    )
    ret = retrieve_font_from_atlas(
        atlas, max_eval_chars=28, output_path=fonts_dir / "retrieval.json"
    )
    # Anchor book-wide ink spread delta_px from S4
    deg = deg.model_copy(update={"delta_px": ret.estimated_delta_px})
    write_json(out / "degradation.json", deg.model_dump())

    # Optional / automatic out-of-library font reconstruction
    recon_info: dict[str, Any] | None = None
    active_font: CandidateFont = ret.best.font
    if force_reconstruct_font or not ret.library_hit:
        rec = reconstruct_font_from_atlas(
            atlas,
            fonts_dir / "reconstructed.ttf",
            delta_px=ret.estimated_delta_px,
            font_name=f"BookRecon_{src.stem[:16]}",
            meta_output=fonts_dir / "reconstructed.json",
        )
        recon_info = rec.model_dump()
        # Use library font for full GBK coverage during whole-page compile unless forced
        if force_reconstruct_font:
            active_font = CandidateFont(
                font_id=rec.font_name,
                family=rec.font_name,
                subfamily="Regular",
                postscript_name=f"{rec.font_name}-Regular",
                path=rec.font_path,
                face_index=0,
                sha256=rec.font_sha256,
            )

    # Stage A: Book-wide typographic hierarchy inversion (levels -> per-level size, leading, swatch, font)
    if hierarchy_pages is not None:
        hier_pages: Sequence[int] | None = hierarchy_pages
    elif atlas_pages is not None and decode_pages is not None:
        hier_pages = sorted(set(atlas_pages) | set(decode_pages))
    else:
        hier_pages = atlas_pages
    hierarchy = invert_book_hierarchy(
        src,
        spec=spec,
        body_font=active_font,
        degradation=deg,
        page_numbers=hier_pages,
        excluded=measure_excluded,
        max_pages=max(hierarchy_max_pages, len(hier_pages) if hier_pages else 0),
        vlm_config=vlm_config,
        swatch_output_path=out / "hierarchy-swatches.png",
        output_path=out / "hierarchy.json",
    )

    # S5 (M4): Physical line assembly, grid render-and-compare decoding, horizontal rules -> BookProgram
    decode_dir = out / "decode"
    program, decoded_pages = decode_book_to_program(
        src,
        spec=spec,
        cjk_font=active_font,
        degradation=deg,
        output_dir=decode_dir,
        atlas=atlas,
        page_numbers=decode_pages,
        max_pages=decode_max_pages,
        use_paddle_vl=use_paddle_vl,
        vl_model_dir=vl_model_dir,
        vl_cache_dir=out / "vl-cache",
    )
    write_json(out / "book.program.json", program.model_dump())

    # Stage B (Declarative Publisher Master + Closed-Loop Visual Feedback on book.tex)
    decoded_pnums = [int(p["page_number"]) for p in program.content["pages"]]
    target_refine = list(refine_pages) if refine_pages is not None else decoded_pnums[:2]
    needed_scans = set(decoded_pnums) | set(target_refine)
    scan_cache: dict[int, Any] = {}
    if needed_scans:
        for pnum, g, _pw, _ph in iter_native_pages(src):
            if pnum in needed_scans:
                scan_cache[pnum] = g
                if len(scan_cache) == len(needed_scans):
                    break

    tmpl = infer_book_template_from_program(
        program, active_font, hierarchy=hierarchy, vlm_config=vlm_config
    )

    typst_summary: dict[str, Any] | None = None
    eng = engine.lower()
    use_typst = eng in ("typst", "open", "facsimile")
    if eng == "facsimile":
        fac_dir = out / "facsimile"
        fac_dir.mkdir(exist_ok=True)
        write_json(fac_dir / "template.json", tmpl.model_dump())
        fac_res = run_facsimile_reconstruction(
            program,
            tmpl,
            scan_cache,
            fac_dir,
            vlm_config=vlm_config,
            ppi=float(dpi),
        )
        if fac_res.book_typ_path and Path(fac_res.book_typ_path).is_file():
            shutil.copy2(fac_res.book_typ_path, out / "book.typ")
        if fac_res.native_display_list_path and Path(fac_res.native_display_list_path).is_file():
            shutil.copy2(fac_res.native_display_list_path, out / "book.native.json")
        if fac_res.stylesheet_path and Path(fac_res.stylesheet_path).is_file():
            shutil.copy2(fac_res.stylesheet_path, out / "book.stylesheet.json")
        shutil.copy2(fac_res.book_pdf_path, out / "book-typst.pdf")
        if (fac_dir / "assets").is_dir() and any((fac_dir / "assets").iterdir()):
            shutil.copytree(fac_dir / "assets", out / "assets", dirs_exist_ok=True)
        typst_summary = {
            "mode": f"facsimile_v12_{fac_res.backend}",
            "backend": fac_res.backend,
            "book_typ": str(out / "book.typ") if (out / "book.typ").is_file() else "",
            "book_native_json": str(out / "book.native.json") if (out / "book.native.json").is_file() else "",
            "book_stylesheet_json": str(out / "book.stylesheet.json") if (out / "book.stylesheet.json").is_file() else "",
            "book_typst_pdf": str(out / "book-typst.pdf"),
            "pages": fac_res.pages,
            "chars_extracted": 0,
            "image_xobjects": fac_res.total_image_xobjects,
            "final_mean_row_corr": fac_res.mean_row_corr,
            "final_mean_col_corr": fac_res.mean_col_corr,
            "final_mean_ink_iou": fac_res.mean_ink_iou,
            "mean_line_ncc": fac_res.mean_line_ncc,
            "final_overflow_pages": fac_res.overflow_pages,
            "trace_path": fac_res.trace_path,
            "report_path": fac_res.report_path,
            "compare_images": fac_res.compare_images,
            "diff_images": fac_res.diff_images,
        }
    elif eng == "open":
        if vlm_config is None:
            raise RuntimeError(
                "--engine open requires a configured multimodal VLM "
                "(pass --config configs/vision-probe.yaml and set BOOKRECON_VLM_API_KEY)."
            )
        open_dir = out / "open_typst"
        open_dir.mkdir(exist_ok=True)
        write_json(open_dir / "template.json", tmpl.model_dump())
        open_res = run_open_ai_typst_harness(
            program,
            tmpl,
            scan_cache,
            open_dir,
            vlm_config=vlm_config,
            max_rounds=max(1, refine_max_rounds),
            ppi=float(dpi),
        )
        shutil.copy2(open_res.book_typ_path, out / "book.typ")
        shutil.copy2(open_res.book_pdf_path, out / "book-typst.pdf")
        shutil.copy2(open_res.components_path, out / "components.typ")
        if (open_dir / "assets").is_dir() and any((open_dir / "assets").iterdir()):
            shutil.copytree(open_dir / "assets", out / "assets", dirs_exist_ok=True)
        typst_summary = {
            "mode": "open_ai_v7",
            "book_typ": str(out / "book.typ"),
            "book_typst_pdf": str(out / "book-typst.pdf"),
            "components_typ": str(out / "components.typ"),
            "pages": open_res.pages,
            "chars_extracted": 0,
            "image_xobjects": open_res.total_image_xobjects,
            "final_mean_row_corr": open_res.mean_row_corr,
            "final_mean_col_corr": open_res.mean_col_corr,
            "final_mean_ink_iou": open_res.mean_ink_iou,
            "mean_cjk_recall": open_res.mean_cjk_recall,
            "final_overflow_pages": open_res.overflow_pages,
            "total_glyph_collisions": open_res.total_glyph_collisions,
            "trace_path": open_res.trace_path,
            "report_path": open_res.report_path,
            "compare_images": open_res.compare_images,
            "diff_images": open_res.diff_images,
        }
    elif eng == "typst":
        typst_dir = out / "typst"
        typst_dir.mkdir(exist_ok=True)
        write_json(typst_dir / "template.json", tmpl.model_dump())
        rich_ir = build_rich_book_ir(
            program, tmpl, scan_cache, hierarchy=hierarchy, vlm_config=vlm_config
        )
        surg_res = run_harness_reconstruction_loop(
            rich_ir,
            scan_cache,
            typst_dir,
            vlm_config=vlm_config,
            max_rounds=max(1, refine_max_rounds),
            ppi=float(dpi),
        )
        t_res = surg_res.compile_result
        shutil.copy2(t_res.typ_path, out / "book.typ")
        shutil.copy2(t_res.pdf_path, out / "book-typst.pdf")
        if (typst_dir / "assets").is_dir() and any((typst_dir / "assets").iterdir()):
            shutil.copytree(typst_dir / "assets", out / "assets", dirs_exist_ok=True)
        typst_summary = {
            "mode": "anchored_v6",
            "book_typ": str(out / "book.typ"),
            "book_typst_pdf": str(out / "book-typst.pdf"),
            "pages": t_res.page_count,
            "chars_extracted": t_res.total_chars_extracted,
            "image_xobjects": t_res.total_image_xobjects,
            "initial_mean_row_corr": surg_res.initial_mean_row_corr,
            "final_mean_row_corr": surg_res.final_mean_row_corr,
            "initial_mean_ink_iou": surg_res.initial_mean_ink_iou,
            "final_mean_ink_iou": surg_res.final_mean_ink_iou,
            "final_overflow_pages": surg_res.final_overflow_pages,
            "total_lint_p0_before": surg_res.total_lint_p0_before,
            "total_lint_p0_after": surg_res.total_lint_p0_after,
            "total_critic_p0_before": surg_res.total_critic_p0_before,
            "total_critic_p0_after": surg_res.total_critic_p0_after,
            "trace_path": surg_res.trace_path,
            "report_path": surg_res.report_path,
            "actions": surg_res.actions,
            "compare_images": surg_res.compare_images,
            "diff_images": surg_res.diff_images,
        }

    tex_summary: dict[str, Any] | None = None
    if emit_tex or engine.lower() == "tex":
        tex_dir = out / "tex"
        tex_dir.mkdir(exist_ok=True)
        write_json(tex_dir / "template.json", tmpl.model_dump())
        sem = extract_semantic_book(program, tmpl)
        write_json(tex_dir / "semantic.json", sem.model_dump())
        fb_res = run_tex_visual_feedback_loop(
            sem,
            tmpl,
            program,
            scan_cache,
            tex_dir,
            max_rounds=max(1, refine_max_rounds),
            dpi=dpi,
            vlm_config=vlm_config,
            page_sync=True,
        )
        tex_res = fb_res.compile_result
        shutil.copy2(tex_res.tex_path, out / "book.tex")
        shutil.copy2(tex_res.pdf_path, out / "book-tex.pdf")
        if (tex_dir / "assets").is_dir() and any((tex_dir / "assets").iterdir()):
            shutil.copytree(tex_dir / "assets", out / "assets", dirs_exist_ok=True)
        tex_summary = {
            "template_source": fb_res.final_template.template_source,
            "book_tex": str(out / "book.tex"),
            "book_tex_pdf": str(out / "book-tex.pdf"),
            "pages": tex_res.page_count,
            "chars_extracted": tex_res.total_chars_extracted,
            "image_xobjects": tex_res.total_image_xobjects,
            "feedback_rounds": fb_res.rounds_executed,
            "initial_visual_score": fb_res.initial_score,
            "final_visual_score": fb_res.final_score,
            "final_overflow_pages": fb_res.final_overflow_pages,
            "compare_images": fb_res.compare_images,
        }

    # Optional legacy S6 native PDF + S7/S9 local refinement (kept for backward compatibility)
    book_pdf = out / "book.pdf"
    refine_dir = out / "refine"
    ver: Any = None
    refine_summaries: list[dict[str, Any]] = []
    run_legacy = (refine_pages is not None) if emit_legacy_native is None else emit_legacy_native
    if run_legacy:
        compile_dir = out / "compiled"
        _render_res, ver = compile_and_render_book_program(
            program, active_font, compile_dir, dpi=dpi, doc_id=f"v2-{src.stem[:20]}"
        )
        shutil.copy2(ver.pdf_path, book_pdf)
        write_json(out / "compile-verification.json", ver.model_dump())

        refine_dir.mkdir(exist_ok=True)
        s_px = 1.0 / program.spec.scale_pt_per_px
        body_pitch_px = program.spec.styles["body"].size.size_pt * s_px
        for idx, p_info in enumerate(program.content["pages"]):
            pnum = int(p_info["page_number"])
            if pnum not in target_refine or pnum not in scan_cache:
                continue
            scan_g = scan_cache[pnum]
            ideal_g = render_pdf_page_gray(str(book_pdf), idx, dpi=program.spec.estimated_dpi)
            init_f = GeometryField(
                page_width_bp=float(p_info["width_bp"]),
                page_height_bp=float(p_info["height_bp"]),
                scan_width_px=scan_g.shape[1],
                scan_height_px=scan_g.shape[0],
                similarity=SimilarityTransform(scale_px_per_pt=s_px),
            )
            boxes_px = [
                tuple(float(v) * s_px for v in ln["source_bbox_bp"])
                for ln in p_info.get("lines", [])
                if ln.get("source_bbox_bp")
            ]
            lr = refine_page_closed_loop(
                ideal_gray=ideal_g,
                scan_gray=scan_g,
                init_field=init_f,
                init_degradation=deg,
                line_boxes_px=boxes_px,  # type: ignore[arg-type]
                pitch_px=body_pitch_px,
                output_dir=refine_dir / f"page-{pnum:04d}",
                page_number=pnum,
                max_rounds=refine_max_rounds,
            )
            refine_summaries.append(
                {
                    "page_number": pnum,
                    "initial_mdl": lr.initial_mdl,
                    "final_mdl": lr.final_mdl,
                    "mdl_reduction": lr.mdl_reduction,
                    "rounds": lr.rounds_executed,
                    "categories": [it.attribution.category for it in lr.iterations],
                    "review_html": lr.review_html_path,
                }
            )
    elif use_typst and (out / "book-typst.pdf").is_file():
        shutil.copy2(out / "book-typst.pdf", book_pdf)
    elif (emit_tex or engine.lower() == "tex") and (out / "book-tex.pdf").is_file():
        shutil.copy2(out / "book-tex.pdf", book_pdf)

    primary_stage = typst_summary or tex_summary
    summary: dict[str, Any] = {
        "schema_version": "5.0",
        "engine": engine.lower(),
        "source_pdf": str(src),
        "source_sha256": file_hash(src),
        "duration_seconds": round(time.monotonic() - t0, 2),
        "deliverables": {
            "book_pdf": str(book_pdf),
            "book_pdf_sha256": file_hash(book_pdf) if book_pdf.is_file() else None,
            "book_typ": str(out / "book.typ") if use_typst else None,
            "book_typst_pdf": str(out / "book-typst.pdf") if use_typst else None,
            "book_tex": str(out / "book.tex") if tex_summary is not None else None,
            "book_tex_pdf": str(out / "book-tex.pdf") if tex_summary is not None else None,
            "hierarchy": str(out / "hierarchy.json"),
            "hierarchy_swatches": hierarchy.swatch_sheet_path,
            "book_program": str(out / "book.program.json"),
            "fonts_dir": str(fonts_dir),
            "refine_dir": str(refine_dir),
        },
        "stage_a_hierarchy": {
            "pages_scanned": hierarchy.pages_scanned,
            "levels": {
                k: {
                    "size": lv.size.name,
                    "size_pt": lv.size.size_pt,
                    "leading_pt": lv.leading_pt,
                    "typeface_class": lv.typeface_class,
                    "typeface_source": lv.typeface_source,
                    "font": lv.font.family,
                    "alignment": lv.alignment,
                }
                for k, lv in hierarchy.levels.items()
            },
        },
        "stage_b_typst": typst_summary,
        "stage_b_tex": tex_summary,
        "s2_s3_spec": {
            "identified": inv.identified,
            "log_bayes_factor": inv.log_bayes_factor,
            "body_size": program.spec.styles["body"].size.model_dump(),
            "leading_rule": program.spec.grid.leading_rule.model_dump(),
            "n_chars": program.spec.grid.n_chars,
            "m_lines": program.spec.grid.m_lines,
            "estimated_dpi": program.spec.estimated_dpi,
            "punctuation_profile": program.spec.punctuation_profile,
        },
        "s4_font": {
            "library_hit": ret.library_hit,
            "selected_font": active_font.font_id,
            "margin": ret.margin_top1_top2,
            "estimated_delta_px": ret.estimated_delta_px,
            "atlas_chars": len(atlas.entries),
            "atlas_outliers": len(atlas.outliers),
            "reconstructed": recon_info is not None,
        },
        "s5_s6_compile": {
            "pages_compiled": ver.page_count if ver is not None else (primary_stage["pages"] if primary_stage else 0),
            "lines_compiled": ver.lines_compiled if ver is not None else sum(len(p.lines) for p in decoded_pages),
            "math_formula_lines": sum(
                1 for p in decoded_pages for ln in p.lines if "$" in ln.text
            ),
            "rules_detected": sum(len(p.rules) for p in decoded_pages),
            "chars_extracted": ver.total_chars_extracted if ver is not None else (primary_stage["chars_extracted"] if primary_stage else 0),
            "image_xobjects": ver.total_image_xobjects if ver is not None else (primary_stage["image_xobjects"] if primary_stage else 0),
            "raster_ratio": ver.text_area_raster_ratio if ver is not None else 0.0,
            "edits": sum(len(ln.edits) for p in decoded_pages for ln in p.lines),
            "review_items": sum(len(p.review_items) for p in decoded_pages),
        },
        "s7_s9_refine": refine_summaries,
    }
    write_json(out / "summary.json", summary)
    return summary
