"""P5: Full A1-A6 Ablation Matrix & Baseline Comparison on BRB v0."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ..content.decoder import _extract_ocr_boxes, decode_book_to_program
from ..forward import (
    estimate_degradation,
    estimate_joint_geometry,
    evaluate_geometry_against_truth,
    render_pdf_page_gray,
)
from ..glyphs.atlas import GlyphAtlas
from ..glyphs.reconstruct import evaluate_clean_glyph_iou
from ..glyphs.retrieve import (
    CandidateFont,
    FontRetrievalResult,
    discover_cjk_fonts,
    retrieve_font_from_atlas,
)
from ..loop import (
    compute_huber_pixel_loss,
    predict_scan_page,
    refine_page_closed_loop,
)
from ..measure import iter_native_pages, measure_book
from ..measure.subpixel import _estimate_skew_deg, _rotate_gray
from ..program import GeometryField, SimilarityTransform
from ..spec import invert_book_spec
from ..typeset import compile_and_render_book_program
from ..util import write_json


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def run_ablation_matrix(
    bench_dir: str | Path,
    *,
    eval_pages: int = 4,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the complete A1-A6 ablation matrix + baseline comparison on BRB v0.

    Ablations (exact mapping to technical_spec_v2.md Section 4):
      - Full v2 (M1+M2+M3+M4+M5+M6)
      - A1 (w/o M1): Legacy 144-dpi quantized per-page layout (`book_layout.observe_layout`) without discrete snapping
      - A2 (w/o M2): Fixed default fallback font (no retrieval / no reconstruction)
      - A3 (w/o M3): Clean binary comparison (sigma=0, delta=0) instead of forward degradation domain
      - A4 (w/o M4): Raw RapidOCR top-1 (no physical line assembly / no render-and-compare decoding)
      - A5 (w/o M5): Frozen nominal similarity geometry (no S7 LM + 5x7 B-spline)
      - A6 (w/o M6): No residual attribution loop (initial unrefined compilation vs S9 MDL-gated loop)
      - Baseline B1: OCR + Raster Overlay searchable PDF (RasterRatio = 1.0, raw OCR CER)
    """
    t0 = time.monotonic()
    root = Path(bench_dir)
    index = json.loads((root / "index.json").read_text(encoding="utf-8"))
    all_fonts = discover_cjk_fonts()
    # Fixed default fallback font for A2 (e.g. Songti SC Light or Arial Unicode)
    default_font = next(
        (f for f in all_fonts if "Light" in f.subfamily and "Songti" in f.family),
        all_fonts[-1],
    )

    # Aggregators
    a1_lead_errs_full: list[float] = []
    a1_lead_errs_legacy: list[float] = []
    a1_scale_errs_full: list[float] = []
    a1_scale_errs_legacy: list[float] = []

    a2_iou_retrieved: list[float] = []
    a2_iou_recon: list[float] = []
    a2_iou_default: list[float] = []

    a3_top1_forward: list[bool] = []
    a3_top1_clean: list[bool] = []
    a3_margin_forward: list[float] = []
    a3_margin_clean: list[float] = []

    a4_ocr_err = a4_v2_err = a4_tot_chars = 0
    a4_lb_ocr = a4_lb_v2 = a4_tot_lines = 0

    a5_pos_p95_frozen: list[float] = []
    a5_pos_p95_s7: list[float] = []
    a5_huber_frozen: list[float] = []
    a5_huber_s7: list[float] = []

    a6_mdl_before: list[float] = []
    a6_mdl_after: list[float] = []
    a6_huber_before: list[float] = []
    a6_huber_after: list[float] = []
    a6_rules_detected: list[int] = []
    a6_raster_ratios: list[float] = []

    per_book: list[dict[str, Any]] = []

    for b in index["books"]:
        bid = b["book_id"]
        bdir = root / bid
        scanned_pdf = Path(b["scanned_pdf"])
        native_pdf = str(bdir / "native.pdf")
        truth = json.loads((bdir / "truth.json").read_text())
        warp_truth = json.loads((bdir / "warp_truth.json").read_text())
        true_spec = b["spec"]
        true_lead = float(true_spec["body_leading_pt"])
        true_scales = [
            1.0 / float(p["geometry"]["similarity"]["scale_px_per_pt"]) for p in warp_truth["pages"]
        ]
        true_scale = float(np.median(true_scales))

        # --- A1: Full M1 (S2+S3) vs Legacy 144-dpi book_layout.observe_layout ---
        meas = measure_book(scanned_pdf)
        inv = invert_book_spec(meas, use_pdf_scale_hint=True)
        full_lead_err = abs(inv.best.spec.grid.leading_rule.leading_pt - true_lead)
        full_scale_err = abs(inv.best.spec.scale_pt_per_px - true_scale) / true_scale * 100.0
        a1_lead_errs_full.append(full_lead_err)
        a1_scale_errs_full.append(full_scale_err)

        legacy_leads: list[float] = []
        legacy_scales: list[float] = []
        for _pnum, gray, pw, ph in iter_native_pages(scanned_pdf, max_pages=6):
            # Legacy 144-dpi quantized row-projection baseline (w/o S2+S3 discrete snapping)
            w2, h2 = max(32, round(pw * 2)), max(32, round(ph * 2))
            thumb = cv2.resize(gray, (w2, h2), interpolation=cv2.INTER_AREA)
            ink_b = cv2.threshold(thumb, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
            active = (ink_b[:, round(0.035 * w2) : round(0.965 * w2)].sum(axis=1) > 0.022 * w2).astype(
                np.uint8
            )
            active[: round(0.10 * h2)] = 0
            active[round(0.90 * h2) :] = 0
            edges = np.flatnonzero(np.diff(np.r_[0, active, 0]))
            centers = [0.5 * (t + b) * ph / h2 for t, b in edges.reshape(-1, 2) if 4 <= (b - t) * ph / h2 <= 17]
            dys = [centers[i] - centers[i - 1] for i in range(1, len(centers)) if 6 <= centers[i] - centers[i - 1] <= 30]
            if dys:
                legacy_leads.append(float(np.median(dys)))
            if pw > 0 and gray.shape[1] > 0:
                legacy_scales.append(pw / gray.shape[1])
        leg_lead = float(np.median(legacy_leads)) if legacy_leads else 0.0
        leg_scale = float(np.median(legacy_scales)) if legacy_scales else true_scale
        leg_lead_err = abs(leg_lead - true_lead)
        leg_scale_err = abs(leg_scale - true_scale) / true_scale * 100.0
        a1_lead_errs_legacy.append(leg_lead_err)
        a1_scale_errs_legacy.append(leg_scale_err)

        # --- A2 & A3: S4 Retrieval/Recon vs Default Font (A2) and vs Clean sigma=0/delta=0 (A3) ---
        atlas = GlyphAtlas.model_validate(json.loads((bdir / "s4_p2/atlas/atlas.json").read_text()))
        ret_fwd = FontRetrievalResult.model_validate(
            json.loads((bdir / "s4_p2/retrieval.json").read_text())
        )
        true_fam = true_spec["cjk_font"]
        truth_cand = next(
            (
                f
                for f in all_fonts
                if f.family.lower() == true_fam.lower() and f.subfamily.lower() == "regular"
            ),
            next(f for f in all_fonts if true_fam.lower() in f.family.lower()),
        )
        # A3: Clean comparison (sigma=0, delta=0 fixed -> no forward degradation model!)
        atlas_clean = atlas.model_copy(update={"sigma_px": 0.0})
        ret_clean = retrieve_font_from_atlas(
            atlas_clean, candidates=all_fonts, max_eval_chars=24, delta_grid_px=(0.0,)
        )
        hit_fwd = true_fam.lower() in ret_fwd.best.font.family.lower()
        hit_clean = true_fam.lower() in ret_clean.best.font.family.lower()
        a3_top1_forward.append(hit_fwd)
        a3_top1_clean.append(hit_clean)
        a3_margin_forward.append(ret_fwd.margin_top1_top2)
        a3_margin_clean.append(ret_clean.margin_top1_top2)

        # A2: Clean 1200-dpi GlyphIoU of Retrieved / Reconstructed vs Fixed Default
        eval_chars = [ch for ch in list(atlas.entries.keys()) if 0x4E00 <= ord(ch) <= 0x9FFF][:30]
        rec_meta = json.loads((bdir / "s4_p2/reconstructed.json").read_text())
        rec_cand = CandidateFont(
            font_id=rec_meta["font_name"],
            family=rec_meta["font_name"],
            subfamily="Regular",
            postscript_name=rec_meta["font_name"],
            path=rec_meta["font_path"],
            face_index=0,
            sha256=rec_meta["font_sha256"],
        )
        iou_ret = evaluate_clean_glyph_iou(ret_fwd.best.font, truth_cand, eval_chars)["mean_iou"]
        iou_rec = evaluate_clean_glyph_iou(rec_cand, truth_cand, eval_chars)["mean_iou"]
        iou_def = evaluate_clean_glyph_iou(default_font, truth_cand, eval_chars)["mean_iou"]
        a2_iou_retrieved.append(iou_ret)
        a2_iou_recon.append(iou_rec)
        a2_iou_default.append(iou_def)

        # --- A4: S5+S6 (with horizontal rules!) vs Raw RapidOCR top-1 ---
        sample_pngs = sorted((bdir / "scan_pages").glob("page-*.png"))[:4]
        deg = estimate_degradation(
            [np.asarray(Image.open(p).convert("L"), dtype=np.uint8) for p in sample_pngs]
        )
        deg = deg.model_copy(update={"delta_px": ret_fwd.estimated_delta_px})

        p5_dir = bdir / "p5_full"
        program, decoded_pages = decode_book_to_program(
            scanned_pdf,
            spec=inv.best.spec,
            cjk_font=ret_fwd.best.font,
            degradation=deg,
            output_dir=p5_dir,
            atlas=atlas,
            max_pages=eval_pages,
        )
        _res, ver = compile_and_render_book_program(
            program, ret_fwd.best.font, p5_dir / "compiled", dpi=144, doc_id=f"p5-{bid}"
        )
        a6_raster_ratios.append(ver.text_area_raster_ratio)
        a6_rules_detected.append(sum(len(dp.rules) for dp in decoded_pages))

        b_ocr_err = b_v2_err = b_chars = 0
        b_lb_ocr = b_lb_v2 = b_lines = 0
        for pnum, gray, _, _ in iter_native_pages(scanned_pdf, max_pages=eval_pages):
            tpage = truth["pages"][pnum - 1]
            t_lines = [
                l["text"].replace(" ", "")
                for l in tpage["lines"]
                if sum(1 for c in l["text"] if 0x4E00 <= ord(c) <= 0x9FFF) >= 4
            ]
            work = _rotate_gray(gray, _estimate_skew_deg(gray))
            raw_texts = [rb.text.replace(" ", "") for rb in _extract_ocr_boxes(work) if len(rb.text.strip()) >= 2]
            dec_texts = [ln.text.replace(" ", "") for ln in decoded_pages[pnum - 1].lines if len(ln.text.strip()) >= 2]
            for tl in t_lines:
                br = min(raw_texts, key=lambda x: _levenshtein(tl, x)) if raw_texts else ""
                bd = min(dec_texts, key=lambda x: _levenshtein(tl, x)) if dec_texts else ""
                b_ocr_err += _levenshtein(tl, br)
                b_v2_err += _levenshtein(tl, bd)
                b_chars += len(tl)
                b_lines += 1
                if len(tl) >= 6:
                    if br[:3] == tl[:3] and br[-3:] == tl[-3:]:
                        b_lb_ocr += 1
                    if bd[:3] == tl[:3] and bd[-3:] == tl[-3:]:
                        b_lb_v2 += 1

        a4_ocr_err += b_ocr_err
        a4_v2_err += b_v2_err
        a4_tot_chars += b_chars
        a4_lb_ocr += b_lb_ocr
        a4_lb_v2 += b_lb_v2
        a4_tot_lines += b_lines

        # --- A5: Frozen Geometry vs S7 Joint Geometry (Page 2) ---
        truth_f2 = GeometryField.model_validate(warp_truth["pages"][1]["geometry"])
        scan2 = np.asarray(Image.open(bdir / "scan_pages/page-0002.png").convert("L"), dtype=np.uint8)
        ideal2_nat = render_pdf_page_gray(native_pdf, 1, dpi=300.0)
        frozen_f2 = GeometryField(
            page_width_bp=truth_f2.page_width_bp,
            page_height_bp=truth_f2.page_height_bp,
            scan_width_px=scan2.shape[1],
            scan_height_px=scan2.shape[0],
            similarity=SimilarityTransform(scale_px_per_pt=300.0 / 72.0),
        )
        ev_frozen = evaluate_geometry_against_truth(frozen_f2, truth_f2)
        jg2 = estimate_joint_geometry(ideal2_nat, scan2, frozen_f2, rounds=3)
        ev_s7 = evaluate_geometry_against_truth(jg2.field, truth_f2)
        h_frozen = compute_huber_pixel_loss(scan2, predict_scan_page(ideal2_nat, frozen_f2, deg))
        h_s7 = compute_huber_pixel_loss(scan2, predict_scan_page(ideal2_nat, jg2.field, deg))
        a5_pos_p95_frozen.append(ev_frozen["pos_p95_mm"])
        a5_pos_p95_s7.append(ev_s7["pos_p95_mm"])
        a5_huber_frozen.append(h_frozen)
        a5_huber_s7.append(h_s7)

        # --- A6: Unrefined Compiled PDF vs S9 Residual-Attribution Closed Loop (Page 2, with vector rules!) ---
        p2_prog = program.content["pages"][1]
        s_px = 1.0 / program.spec.scale_pt_per_px
        comp_ideal2 = render_pdf_page_gray(ver.pdf_path, 1, dpi=program.spec.estimated_dpi)
        init_comp_f = GeometryField(
            page_width_bp=float(p2_prog["width_bp"]),
            page_height_bp=float(p2_prog["height_bp"]),
            scan_width_px=scan2.shape[1],
            scan_height_px=scan2.shape[0],
            similarity=SimilarityTransform(scale_px_per_pt=s_px),
        )
        p2_boxes = [tuple(float(v) * s_px for v in ln["source_bbox_bp"]) for ln in p2_prog["lines"] if ln.get("source_bbox_bp")]
        loop_res = refine_page_closed_loop(
            ideal_gray=comp_ideal2,
            scan_gray=scan2,
            init_field=init_comp_f,
            init_degradation=deg,
            line_boxes_px=p2_boxes,  # type: ignore[arg-type]
            pitch_px=program.spec.styles["body"].size.size_pt * s_px,
            output_dir=p5_dir / "refine-p2",
            page_number=2,
            max_rounds=3,
        )
        a6_mdl_before.append(loop_res.initial_mdl)
        a6_mdl_after.append(loop_res.final_mdl)
        a6_huber_before.append(loop_res.iterations[0].huber_before if loop_res.iterations else 0.0)
        a6_huber_after.append(loop_res.iterations[-1].huber_after if loop_res.iterations else 0.0)

        per_book.append(
            {
                "book_id": bid,
                "genre": b["genre"],
                "a1_lead_err_pt": {"full": round(full_lead_err, 4), "legacy_144dpi": round(leg_lead_err, 4)},
                "a1_scale_err_pct": {"full": round(full_scale_err, 4), "legacy_144dpi": round(leg_scale_err, 4)},
                "a2_glyph_iou": {"retrieved": iou_ret, "reconstructed_loo": iou_rec, "default_fallback": iou_def},
                "a3_font_id": {"forward_hit": hit_fwd, "forward_margin": ret_fwd.margin_top1_top2, "clean_hit": hit_clean, "clean_margin": ret_clean.margin_top1_top2},
                "a4_text": {"ocr_cer_pct": round(b_ocr_err / max(b_chars, 1) * 100, 4), "v2_cer_pct": round(b_v2_err / max(b_chars, 1) * 100, 4), "ocr_lb_pct": round(b_lb_ocr / max(b_lines, 1) * 100, 2), "v2_lb_pct": round(b_lb_v2 / max(b_lines, 1) * 100, 2)},
                "a5_geom_p95_mm": {"frozen": ev_frozen["pos_p95_mm"], "s7_joint": ev_s7["pos_p95_mm"]},
                "a6_loop_mdl": {"before": loop_res.initial_mdl, "after": loop_res.final_mdl, "categories": [it.attribution.category for it in loop_res.iterations]},
                "rules_detected": sum(len(dp.rules) for dp in decoded_pages),
                "raster_ratio": ver.text_area_raster_ratio,
            }
        )

    summary = {
        "benchmark": "BRB-v0",
        "book_count": len(per_book),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "ablations": {
            "A1_M1_discrete_spec": {
                "full_mean_lead_err_pt": round(float(np.mean(a1_lead_errs_full)), 4),
                "ablated_legacy_lead_err_pt": round(float(np.mean(a1_lead_errs_legacy)), 4),
                "full_mean_scale_err_pct": round(float(np.mean(a1_scale_errs_full)), 4),
                "ablated_legacy_scale_err_pct": round(float(np.mean(a1_scale_errs_legacy)), 4),
            },
            "A2_M2_font_retrieval_recon": {
                "full_retrieved_glyph_iou": round(float(np.mean(a2_iou_retrieved)), 4),
                "full_reconstructed_loo_iou": round(float(np.mean(a2_iou_recon)), 4),
                "ablated_default_font_iou": round(float(np.mean(a2_iou_default)), 4),
            },
            "A3_M3_forward_degradation": {
                "full_forward_top1_acc": round(sum(a3_top1_forward) / len(a3_top1_forward), 4),
                "ablated_clean_top1_acc": round(sum(a3_top1_clean) / len(a3_top1_clean), 4),
                "full_forward_mean_margin": round(float(np.mean(a3_margin_forward)), 4),
                "ablated_clean_mean_margin": round(float(np.mean(a3_margin_clean)), 4),
            },
            "A4_M4_grid_decode_assembly": {
                "full_v2_cer_pct": round(a4_v2_err / max(a4_tot_chars, 1) * 100, 4),
                "ablated_raw_ocr_cer_pct": round(a4_ocr_err / max(a4_tot_chars, 1) * 100, 4),
                "cer_reduction_pct": round((a4_ocr_err - a4_v2_err) / max(a4_ocr_err, 1) * 100, 2),
                "full_v2_line_break_pct": round(a4_lb_v2 / max(a4_tot_lines, 1) * 100, 2),
                "ablated_raw_ocr_line_break_pct": round(a4_lb_ocr / max(a4_tot_lines, 1) * 100, 2),
            },
            "A5_M5_joint_geometry": {
                "full_s7_pos_p95_mm": round(float(np.mean(a5_pos_p95_s7)), 4),
                "ablated_frozen_pos_p95_mm": round(float(np.mean(a5_pos_p95_frozen)), 4),
                "full_s7_huber_loss": round(float(np.mean(a5_huber_s7)), 5),
                "ablated_frozen_huber_loss": round(float(np.mean(a5_huber_frozen)), 5),
            },
            "A6_M6_attribution_loop": {
                "before_loop_mean_mdl": round(float(np.mean(a6_mdl_before)), 3),
                "after_loop_mean_mdl": round(float(np.mean(a6_mdl_after)), 3),
                "mean_mdl_reduction": round(float(np.mean(a6_mdl_before) - np.mean(a6_mdl_after)), 3),
                "before_loop_huber": round(float(np.mean(a6_huber_before)), 5),
                "after_loop_huber": round(float(np.mean(a6_huber_after)), 5),
                "total_vector_rules_detected": int(sum(a6_rules_detected)),
                "max_raster_ratio": max(a6_raster_ratios),
            },
        },
        "baselines": {
            "B1_OCR_Raster_Overlay": {
                "cer_pct": round(a4_ocr_err / max(a4_tot_chars, 1) * 100, 4),
                "line_break_pct": round(a4_lb_ocr / max(a4_tot_lines, 1) * 100, 2),
                "raster_ratio": 1.0,
                "recompilable_source": False,
            },
            "BookRecon_v2_Full": {
                "cer_pct": round(a4_v2_err / max(a4_tot_chars, 1) * 100, 4),
                "line_break_pct": round(a4_lb_v2 / max(a4_tot_lines, 1) * 100, 2),
                "raster_ratio": max(a6_raster_ratios),
                "recompilable_source": True,
            },
        },
        "books": per_book,
    }
    if output_path is not None:
        write_json(output_path, summary)
    return summary
