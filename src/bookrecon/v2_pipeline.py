"""BookRecon unified end-to-end inverse typesetting & fidelity reconstruction pipeline.

Supported engines:
  - ``hierarchy`` (default): Global book-wide hierarchy inversion -> locked ``book_theme.typ``
    -> per-page constrained semantic composition -> clean relational visual QA (zero Red/Blue diff).
  - ``hierarchy_v16`` (comparison): Earlier VLM page-plan path without the IR solver.
  - ``facsimile`` (offline baseline, v12): Discrete ``BookStyleSheet`` + native pure-vector PDF facsimile.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pdfplumber

from .config import VLMConfig
from .content import decode_book_to_program
from .forward import estimate_degradation
from .glyphs import (
    CandidateFont,
    build_glyph_atlas,
    reconstruct_font_from_atlas,
    retrieve_font_from_atlas,
)
from .glyphs.retrieve import discover_cjk_fonts, has_font_evidence
from .harness import run_hierarchical_vlm_harness
from .measure import iter_native_pages, measure_book
from .quality import assess_report
from .spec import infer_book_template_from_program, invert_book_hierarchy, invert_book_spec
from .util import file_hash, write_json
from .vlm_client import vlm_is_configured


def _count_pdf_chars(pdf_path: Path) -> int:
    if not pdf_path.is_file():
        return 0
    with pdfplumber.open(str(pdf_path)) as pdf:
        return sum(len(p.chars) for p in pdf.pages)


def _check_decoded_pages(
    decoded: list[int], requested: list[int] | None, limit: int | None
) -> None:
    if not decoded or len(set(decoded)) != len(decoded):
        raise ValueError("Empty or duplicate decoded page sequence")
    if requested is not None:
        expected = sorted(set(requested))[:limit]
        if decoded != expected:
            raise ValueError(f"Decoded pages {decoded} do not match requested pages {expected}")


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
    refine_max_rounds: int = 3,
    force_reconstruct_font: bool = False,
    use_pdf_scale_hint: bool = True,
    use_paddle_vl: bool = True,
    vl_model_dir: str | Path | None = None,
    vlm_config: VLMConfig | None = None,
    engine: str = "hierarchy",
    dpi: int = 144,
    book_spec_cache: str | Path | None = None,
    frozen_manifest: str | None = None,
    figure_policy: str = "strict-vector",
) -> dict[str, Any]:
    """Run the BookRecon pipeline (Stage 0 metrology/OCR -> Stage 1-3 hierarchy or facsimile engine).

    Deliverables written to ``output_dir``:
      - ``book.pdf``: verified pure-vector searchable PDF
      - ``book.typ`` & ``book_theme.typ`` & ``hierarchy_spec.json`` (under ``engine="hierarchy"``)
      - ``book.native.json`` & ``book.stylesheet.json`` (under ``engine="facsimile"``)
      - ``book.program.json``, ``measure.json``, ``spec.json``, ``degradation.json``, ``hierarchy.json``
      - ``summary.json``
    """
    eng = engine.lower().strip()
    if eng not in ("hierarchy", "hierarchy_v16", "facsimile"):
        raise ValueError(
            f"Unsupported engine {engine!r}. Choose 'hierarchy' (default), "
            "'hierarchy_v16' (legacy V16 baseline), or 'facsimile' (v12 offline baseline)."
        )
    if eng in ("hierarchy", "hierarchy_v16") and not vlm_is_configured(vlm_config):
        raise RuntimeError(
            f"--engine {eng} requires a configured multimodal VLM "
            "(pass --config configs/vision-probe.yaml and set BOOKRECON_VLM_API_KEY)."
        )

    t0 = time.monotonic()
    stage_seconds: dict[str, float] = {}
    last_stage = t0

    def finish_stage(name: str) -> None:
        nonlocal last_stage
        now = time.monotonic()
        stage_seconds[name] = round(now - last_stage, 3)
        last_stage = now

    src = Path(pdf_path)
    if frozen_manifest is not None:
        from .harness.theme_cache import require_manifest, theme_directory
        from .typst_engine.compiler import mitex_available

        if eng != "hierarchy" or book_spec_cache is None or vlm_config is None:
            raise ValueError("--frozen-manifest requires hierarchy and --spec-cache")
        sha = file_hash(src)
        folder = theme_directory(Path(book_spec_cache), sha, vlm_config.model, mitex_available(),
                                 excluded=measure_excluded)
        require_manifest(folder, sha, frozen_manifest)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Stage 0a: Full-resolution subpixel measurement across the book
    meas = measure_book(src, excluded=measure_excluded, max_pages=measure_max_pages)
    write_json(out / "measure.json", meas.model_dump())
    finish_stage("book_measurement")
    if meas.body_cluster is None:
        raise RuntimeError("S2 failed to identify a body typography cluster")

    # Stage 0b: Discrete publisher specification inversion
    inv = invert_book_spec(meas, use_pdf_scale_hint=use_pdf_scale_hint)
    write_json(out / "spec.json", inv.model_dump())
    spec = inv.best.spec

    # Stage 0c: Scan optical/ink degradation estimation
    excl_set = set(measure_excluded)
    degradation_pages = []
    deg_samples = []
    for num, gray, _, _ in iter_native_pages(src, excluded=excl_set, max_pages=6):
        degradation_pages.append(num)
        deg_samples.append(gray)
    deg = estimate_degradation(deg_samples)
    finish_stage("spec_and_degradation")

    # Stage 0d: Multi-instance 4x super-resolved glyph atlas + forward-domain font retrieval
    fonts_dir = out / "fonts"
    fonts_dir.mkdir(exist_ok=True)
    atlas = build_glyph_atlas(
        src,
        body_pitch_px=meas.body_cluster.char_pitch_px.median,
        degradation=deg,
        output_dir=fonts_dir / "atlas",
        page_numbers=atlas_pages,
        excluded=measure_excluded,
        max_pages=atlas_max_pages,
        min_instances=3,
        max_chars=150,
    )
    ret = None
    if has_font_evidence(atlas):
        ret = retrieve_font_from_atlas(
            atlas, max_eval_chars=28, output_path=fonts_dir / "retrieval.json"
        )
        deg = deg.model_copy(update={"delta_px": ret.estimated_delta_px})
        active_font: CandidateFont = ret.best.font
    else:
        candidates = discover_cjk_fonts()
        if not candidates:
            raise RuntimeError("No installed CJK font available for the provisional template")
        active_font = candidates[0]
        write_json(fonts_dir / "retrieval.json", {
            "status": "insufficient_cjk_evidence", "provisional_font": active_font.font_id,
        })
    write_json(out / "degradation.json", deg.model_dump())

    recon_info: dict[str, Any] | None = None
    if ret is not None and (force_reconstruct_font or not ret.library_hit):
        rec = reconstruct_font_from_atlas(
            atlas,
            fonts_dir / "reconstructed.ttf",
            delta_px=ret.estimated_delta_px,
            font_name=f"BookRecon_{src.stem[:16]}",
            meta_output=fonts_dir / "reconstructed.json",
        )
        recon_info = rec.model_dump()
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

    finish_stage("glyph_atlas_and_font")
    # Stage 0e: Book-wide physical typographic hierarchy swatches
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

    background = {
        "measurement": [p.page_number for p in meas.pages],
        "degradation": degradation_pages,
        "glyph_atlas": atlas.sampled_pages,
        "hierarchy": hierarchy.sampled_pages,
    }
    if any(excl_set.intersection(pages) for pages in background.values()):
        raise ValueError("Excluded page used by a book measurement stage")
    write_json(out / "measurement_scope.json", {"excluded": sorted(excl_set), "sampled": background})
    finish_stage("style_hierarchy")
    # Stage 0f: High-recall OCR/VL decoding + pure-vector non-text reconstruction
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
    finish_stage("page_decode")

    decoded_pnums = [int(p["page_number"]) for p in program.content["pages"]]
    _check_decoded_pages(decoded_pnums, decode_pages, decode_max_pages)
    needed_scans = sorted(set(decoded_pnums))
    scan_cache: dict[int, Any] = {}
    if needed_scans:
        import cv2
        import numpy as np
        import pypdfium2 as pdfium

        from .measure.dewarp import dewarp_page_if_curved

        pdf_doc = pdfium.PdfDocument(str(src))
        try:
            render_scale = 300.0 / 72.0
            for pnum in needed_scans:
                if 1 <= pnum <= len(pdf_doc):
                    arr = np.array(pdf_doc[pnum - 1].render(scale=render_scale).to_pil())
                    raw_g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
                    scan_cache[pnum], _dw = dewarp_page_if_curved(raw_g)
        finally:
            pdf_doc.close()

    tmpl = infer_book_template_from_program(
        program, active_font, hierarchy=hierarchy, vlm_config=vlm_config
    )

    book_pdf = out / "book.pdf"
    finish_stage("scan_and_template")
    stage_summary: dict[str, Any]

    if eng in ("hierarchy", "hierarchy_v16"):
        assert vlm_config is not None
        hier_dir = out / "hierarchy_typst"
        hier_dir.mkdir(exist_ok=True)
        write_json(hier_dir / "template.json", tmpl.model_dump())
        v17_active = eng == "hierarchy"
        s4_top_families = [r.font.family for r in (ret.rankings if ret else [])[:10] if r.font.family]
        hier_res = run_hierarchical_vlm_harness(
            program,
            tmpl,
            scan_cache,
            hier_dir,
            vlm_config=vlm_config,
            max_rounds=max(1, refine_max_rounds),
            ppi=float(dpi),
            source_pdf=src,
            calibration_excluded=measure_excluded,
            book_spec_cache=book_spec_cache,
            frozen_manifest=frozen_manifest,
            v17_mode=v17_active,
            figure_policy=figure_policy,
            s4_rankings=s4_top_families,
        )
        quality = assess_report(hier_res.model_dump())
        write_json(out / "quality.json", quality)
        shutil.copy2(hier_res.book_typ_path, out / "book.typ")
        shutil.copy2(hier_res.book_pdf_path, out / "book-typst.pdf")
        shutil.copy2(hier_res.book_pdf_path, book_pdf)
        shutil.copy2(hier_res.theme_typ_path, out / "book_theme.typ")
        shutil.copy2(hier_res.hierarchy_spec_path, out / "hierarchy_spec.json")
        if hier_res.whole_book_census_path and Path(hier_res.whole_book_census_path).is_file():
            shutil.copy2(hier_res.whole_book_census_path, out / "whole_book_census.json")
        for v17_fname in (
            "discovery.json",
            "book_design.json",
            "style_dictionary.json",
            "template_assignments.json",
            "role_font_matches.json",
            "verification.json",
            "execution_manifest.json",
            "stage_timings.json",
            "solver_trace.jsonl",
            "feedback_trace.jsonl",
        ):
            src_f = hier_dir / v17_fname
            if src_f.is_file():
                shutil.copy2(src_f, out / v17_fname)
        for v17_sub in ("page_ir", "evidence"):
            sub_p = hier_dir / v17_sub
            if sub_p.is_dir():
                shutil.copytree(sub_p, out / v17_sub, dirs_exist_ok=True)
        if (hier_dir / "assets").is_dir() and any((hier_dir / "assets").iterdir()):
            shutil.copytree(hier_dir / "assets", out / "assets", dirs_exist_ok=True)
        chars_extracted = _count_pdf_chars(book_pdf)
        stage_summary = {
            "mode": "hierarchical_v17_ir_solver" if v17_active else "hierarchical_vlm_page_plan",
            "engine_version": hier_res.engine_version,
            "v17_active": hier_res.v17_active,
            "quality": quality,
            "book_typ": str(out / "book.typ"),
            "book_pdf": str(book_pdf),
            "book_theme_typ": str(out / "book_theme.typ"),
            "hierarchy_spec_json": str(out / "hierarchy_spec.json"),
            "whole_book_census_json": str(out / "whole_book_census.json")
            if (out / "whole_book_census.json").is_file()
            else None,
            "discovery_json": str(out / "discovery.json") if (out / "discovery.json").is_file() else None,
            "book_design_json": str(out / "book_design.json") if (out / "book_design.json").is_file() else None,
            "style_dictionary_json": str(out / "style_dictionary.json")
            if (out / "style_dictionary.json").is_file()
            else None,
            "template_assignments_json": str(out / "template_assignments.json")
            if (out / "template_assignments.json").is_file()
            else None,
            "verification_json": str(out / "verification.json") if (out / "verification.json").is_file() else None,
            "solver_trace_jsonl": str(out / "solver_trace.jsonl") if (out / "solver_trace.jsonl").is_file() else None,
            "feedback_trace_jsonl": str(out / "feedback_trace.jsonl")
            if (out / "feedback_trace.jsonl").is_file()
            else None,
            "whole_book_total_pages": hier_res.whole_book_total_pages,
            "whole_book_pages_scanned": hier_res.whole_book_pages_scanned,
            "spec_cache_hit": hier_res.spec_cache_hit,
            "theme_manifest_sha256": hier_res.theme_manifest_sha256,
            "tables_subinspected": hier_res.tables_subinspected,
            "pages": hier_res.pages,
            "chars_extracted": chars_extracted,
            "image_xobjects": hier_res.total_image_xobjects,
            "mean_cjk_recall": hier_res.mean_cjk_recall,
            "final_overflow_pages": hier_res.overflow_pages,
            "layout_review_pages": hier_res.layout_review_pages,
            "total_collisions": hier_res.total_collisions,
            "total_style_violations_stripped": hier_res.total_style_violations_stripped,
            "trace_path": hier_res.trace_path,
            "report_path": hier_res.report_path,
            "compare_images": hier_res.compare_images,
        }
    else:
        from .facsimile import run_facsimile_reconstruction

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
        shutil.copy2(fac_res.book_pdf_path, book_pdf)
        if (fac_dir / "assets").is_dir() and any((fac_dir / "assets").iterdir()):
            shutil.copytree(fac_dir / "assets", out / "assets", dirs_exist_ok=True)
        chars_extracted = _count_pdf_chars(book_pdf)
        stage_summary = {
            "mode": f"facsimile_v12_{fac_res.backend}",
            "backend": fac_res.backend,
            "book_typ": str(out / "book.typ") if (out / "book.typ").is_file() else "",
            "book_native_json": str(out / "book.native.json")
            if (out / "book.native.json").is_file()
            else "",
            "book_stylesheet_json": str(out / "book.stylesheet.json")
            if (out / "book.stylesheet.json").is_file()
            else "",
            "book_pdf": str(book_pdf),
            "pages": fac_res.pages,
            "chars_extracted": chars_extracted,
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

    finish_stage("reconstruction_and_verification")
    summary: dict[str, Any] = {
        "stage_seconds": stage_seconds,
        "schema_version": "6.0",
        "engine": eng,
        "source_pdf": str(src),
        "source_sha256": file_hash(src),
        "duration_seconds": round(time.monotonic() - t0, 2),
        "deliverables": {
            "book_pdf": str(book_pdf),
            "book_pdf_sha256": file_hash(book_pdf) if book_pdf.is_file() else None,
            "book_typ": str(out / "book.typ") if (out / "book.typ").is_file() else None,
            "book_theme_typ": str(out / "book_theme.typ")
            if (out / "book_theme.typ").is_file()
            else None,
            "hierarchy_spec": str(out / "hierarchy_spec.json")
            if (out / "hierarchy_spec.json").is_file()
            else None,
            "book_stylesheet": str(out / "book.stylesheet.json")
            if (out / "book.stylesheet.json").is_file()
            else None,
            "hierarchy": str(out / "hierarchy.json"),
            "hierarchy_swatches": hierarchy.swatch_sheet_path,
            "book_program": str(out / "book.program.json"),
            "fonts_dir": str(fonts_dir),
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
        "stage_b_reconstruction": stage_summary,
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
            "library_hit": ret.library_hit if ret else None,
            "provisional": ret is None,
            "selected_font": active_font.font_id,
            "margin": ret.margin_top1_top2 if ret else None,
            "estimated_delta_px": ret.estimated_delta_px if ret else None,
            "atlas_chars": len(atlas.entries),
            "atlas_outliers": len(atlas.outliers),
            "reconstructed": recon_info is not None,
        },
        "s5_decode_and_build": {
            "pages_compiled": stage_summary["pages"],
            "lines_decoded": sum(len(p.lines) for p in decoded_pages),
            "math_formula_lines": sum(
                1 for p in decoded_pages for ln in p.lines if "$" in ln.text
            ),
            "rules_detected": sum(len(p.rules) for p in decoded_pages),
            "chars_extracted": stage_summary["chars_extracted"],
            "image_xobjects": stage_summary["image_xobjects"],
            "edits": sum(len(ln.edits) for p in decoded_pages for ln in p.lines),
            "review_items": sum(len(p.review_items) for p in decoded_pages),
        },
    }
    write_json(out / "summary.json", summary)
    return summary
