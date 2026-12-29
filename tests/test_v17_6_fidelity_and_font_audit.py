"""V17.6 verification tests: figure fidelity gate, anti-degradation acceptance, paired font validation & preflight."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from bookrecon.glyphs.font_catalog import discover_multiscript_catalog
from bookrecon.glyphs.role_font_matcher import (
    RoleFontSample,
    match_role_font_with_real_typst,
    preflight_resolve_typst_fonts,
    verify_pdf_embedded_fonts,
)
from bookrecon.harness.hierarchical_vlm import (
    RelationalPageTelemetry,
    _prefer_candidate_with_reason,
)
from bookrecon.harness.page_plan import Figure
from bookrecon.ir.nodes import PageIR, ParagraphNode
from bookrecon.quality import assess_report
from bookrecon.typst_engine.compiler import compile_book_typst
from bookrecon.typst_engine.palette import BookTypstPalette
from bookrecon.verification.error_attribution import AttributedError
from bookrecon.verification.feedback_router import FeedbackRouter, attempt_revectorize_page_rasters
from bookrecon.verification.figure_fidelity import (
    build_retained_raster_verdict,
    classify_figure_asset,
    is_figure_class_vectorizable,
    verify_revectorized_figure,
)


def _make_shaded_illustration(path: Path) -> None:
    """Synthetic grayscale illustration with solid shaded 3D-style gray panels (non-vectorizable)."""
    img = np.full((240, 320), 252, dtype=np.uint8)
    # Two large shaded panels with smooth midtone interiors
    cv2.rectangle(img, (25, 40), (145, 195), 135, -1)
    cv2.rectangle(img, (25, 40), (145, 195), 35, 2)
    cv2.circle(img, (235, 115), 62, 155, -1)
    cv2.circle(img, (235, 115), 62, 30, 2)
    cv2.line(img, (145, 115), (173, 115), 30, 3)
    cv2.imwrite(str(path), img)


def _make_clean_line_diagram_with_watermark(path: Path) -> None:
    """Synthetic crisp black-and-white line diagram crossed by a thin light-gray diagonal watermark."""
    img = np.full((220, 340), 253, dtype=np.uint8)
    # Thin light-gray watermark across background (should NOT trigger shaded_illustration!)
    cv2.putText(img, "SAMPLE WATERMARK", (30, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 196, 2, cv2.LINE_AA)
    # Crisp dark flowchart boxes & connecting arrows
    cv2.rectangle(img, (24, 30), (130, 95), 25, 2)
    cv2.rectangle(img, (200, 30), (310, 95), 25, 2)
    cv2.rectangle(img, (110, 135), (230, 195), 25, 2)
    cv2.arrowedLine(img, (130, 62), (198, 62), 25, 2, tipLength=0.18)
    cv2.arrowedLine(img, (255, 95), (200, 134), 25, 2, tipLength=0.18)
    cv2.imwrite(str(path), img)


def test_v17_6_figure_classification_and_destructive_vectorization_rejected(tmp_path: Path) -> None:
    """Shaded grayscale illustrations are retained clean; bloated/collapsed vector PDFs are rejected."""
    shaded_png = tmp_path / "shaded.png"
    _make_shaded_illustration(shaded_png)
    fig_cls, metrics = classify_figure_asset(shaded_png, run_ocr=False)
    assert fig_cls in {"grayscale_illustration", "photograph"}, (fig_cls, metrics)
    assert not is_figure_class_vectorizable(fig_cls)

    # Now construct a deliberately destructive vector PDF that crushes all gray panels into solid black
    bad_vec_res = compile_book_typst(
        "#set page(width: 160pt, height: 120pt, margin: 10pt)\n#rect(width: 100%, height: 100%, fill: black)\n",
        BookTypstPalette(),
        tmp_path / "bad_vec_dir",
        ppi=144.0,
    )
    bad_vec_pdf = Path(bad_vec_res.pdf_path)
    verdict = verify_revectorized_figure(
        shaded_png,
        bad_vec_pdf,
        figure_id="F1",
        figure_class="line_diagram",
        check_ocr=False,
    )
    assert not verdict.accepted
    assert verdict.status == "revectorize_rejected_rolled_back"
    assert verdict.stroke_inflation_ratio > 1.55 or verdict.tonal_collapse > 0.3

    # Verify clean line diagram with thin light-gray watermark IS classified as vectorizable & passes fidelity!
    diag_png = tmp_path / "diag_wm.png"
    _make_clean_line_diagram_with_watermark(diag_png)
    diag_cls, diag_metrics = classify_figure_asset(diag_png, run_ocr=False)
    assert diag_cls == "line_diagram", (diag_cls, diag_metrics)
    assert is_figure_class_vectorizable(diag_cls)

    asset_dir = tmp_path / "assets"
    work_dir = tmp_path / "work"
    asset_dir.mkdir()
    work_dir.mkdir()
    dst_diag = asset_dir / "photo-p0001-00.png"
    cv2.imwrite(str(dst_diag), cv2.imread(str(diag_png)))
    figs = {"F1": Figure(id="F1", path="assets/photo-p0001-00.png", box=(40.0, 60.0, 260.0, 200.0), caption="Diagram")}
    new_figs, notes = attempt_revectorize_page_rasters(figs, asset_dir=asset_dir, page_work_dir=work_dir)
    assert any(n.get("status") == "revectorized_to_pdf" for n in notes), notes
    assert new_figs["F1"].path.endswith(".pdf")


def test_v17_6_prefer_candidate_forbids_trading_structure_for_zero_rasters() -> None:
    """Removing raster XObjects must NOT override a structural score regression."""
    prev = RelationalPageTelemetry(
        page_number=22,
        compiled=True,
        page_count=1,
        cjk_recall=0.995,
        bigram_recall=0.99,
        num_token_recall=1.0,
        figure_recall=1.0,
        image_xobjects=2,
        char_overlap_collisions=0,
    )
    degraded = prev.model_copy(update={"image_xobjects": 0, "char_overlap_collisions": 2})
    ok, reason = _prefer_candidate_with_reason(degraded, prev)
    assert not ok, f"Should reject structural regression even when image_xobjects dropped: {reason}"

    clean_upgrade = prev.model_copy(update={"image_xobjects": 0})
    ok2, reason2 = _prefer_candidate_with_reason(clean_upgrade, prev)
    assert ok2 and "without_regression" in reason2


def test_v17_6_figure_policy_strict_vector_vs_fidelity_and_router_chaining(tmp_path: Path) -> None:
    """Strict-vector flags retained rasters transparently; fidelity accepts audited non-vectorizable rasters."""
    shaded_png = tmp_path / "assets" / "photo-p0017-00.png"
    shaded_png.parent.mkdir(parents=True)
    _make_shaded_illustration(shaded_png)
    verdict_strict = build_retained_raster_verdict(
        shaded_png, figure_id="F1", figure_class="grayscale_illustration", figure_policy="strict-vector"
    )
    verdict_fid = build_retained_raster_verdict(
        shaded_png, figure_id="F1", figure_class="grayscale_illustration", figure_policy="fidelity"
    )

    rep_strict = {
        "pages": 1,
        "total_image_xobjects": 1,
        "figure_policy": "strict-vector",
        "page_telemetry": [
            {
                "page_number": 17,
                "compiled": True,
                "page_count": 1,
                "cjk_recall": 0.99,
                "bigram_recall": 0.99,
                "num_token_recall": 1.0,
                "figure_recall": 1.0,
                "image_xobjects": 1,
                "visual_verified": True,
                "figure_fidelity_verdicts": [verdict_strict.model_dump()],
            }
        ],
    }
    q_strict = assess_report(rep_strict)
    assert q_strict["state"] == "diagnostic"
    assert "存在位图(不可无损矢量化已保真保留)" in q_strict["diagnostic"]["17"]

    rep_fid = dict(rep_strict, figure_policy="fidelity")
    rep_fid["page_telemetry"] = [
        dict(rep_strict["page_telemetry"][0], figure_fidelity_verdicts=[verdict_fid.model_dump()])
    ]
    q_fid = assess_report(rep_fid)
    assert q_fid["state"] == "review", q_fid  # No independent verification dimensions
    assert not q_fid["diagnostic"]

    # Verify FeedbackRouter chains figure_asset_recovery -> asset_reextraction in one pass
    router = FeedbackRouter(max_attempts_per_key=2)
    ir = PageIR(
        page_number=17,
        width_pt=500.0,
        height_pt=700.0,
        root_nodes=[ParagraphNode(stable_id="P1", text="F1")],
    )
    fig = Figure(id="F1", path="assets/photo-p0017-00.png", box=(40.0, 200.0, 220.0, 320.0), caption="Fig 1")
    tel = RelationalPageTelemetry(page_number=17, compiled=True, page_count=1, figure_recall=0.0, image_xobjects=0)
    p_state = {
        "pnum": 17,
        "pw": 500.0,
        "ph": 700.0,
        "p_work": tmp_path / "p17",
        "page_ir": ir,
        "figures": {"F1": fig},
        "expected_figs": [fig.path],
        "best_tel": tel,
    }
    p_state["p_work"].mkdir()

    def _fake_recompile(st: dict, new_ir: PageIR) -> tuple[bool, RelationalPageTelemetry]:
        st["page_ir"] = new_ir
        new_tel = RelationalPageTelemetry(page_number=17, compiled=True, page_count=1, figure_recall=1.0, image_xobjects=1)
        st["best_tel"] = new_tel
        return True, new_tel

    recs = router.route_page_errors(
        [
            AttributedError(
                scope="page",
                target="page:17",
                error_type="figure_missing",
                confidence=0.98,
                route="vlm_semantic_repair",
            )
        ],
        page_state=p_state,
        recompile_ir_fn=_fake_recompile,
        asset_dir=tmp_path / "assets",
        figure_policy="strict-vector",
    )
    routes = [r.route for r in recs]
    assert "figure_asset_recovery" in routes and "asset_reextraction" in routes, routes
    assert p_state.get("figure_fidelity_verdicts"), "Chained raster audit must populate figure_fidelity_verdicts"


def test_v17_6_paired_font_validation_and_typst_preflight(tmp_path: Path) -> None:
    """Paired font matching uses held-out validation; preflight eliminates silent Typst font fallbacks."""
    cat = discover_multiscript_catalog()
    # 1. Test Typst preflight resolves intentionally broken/ambiguous families cleanly
    req = {
        "body": "FandolSong",
        "heading": "Source Han Sans",  # Missing 'CN' suffix on many installs -> would silently fall back!
        "mono": "NonExistentMonoFaceXYZ",
    }
    resolved, pf_dirs, pf_details = preflight_resolve_typst_fonts(req, palette=BookTypstPalette(), catalog=cat)
    assert pf_details["body"]["status"] in {"verified", "resolved_from_fallback"}
    assert resolved["mono"] != "NonExistentMonoFaceXYZ", pf_details
    assert pf_details["mono"]["embedded"], pf_details

    # Compile a tiny real PDF with the preflight-resolved families and verify EmbeddedFontAudit
    pal = BookTypstPalette(font_dirs=pf_dirs)
    doc = (
        "#set page(width: 220pt, height: 120pt, margin: 12pt)\n"
        f'#text(font: "{resolved["body"]}", size: 10.5pt)[正文宋体测试样例]\n\n'
        f'#text(font: "{resolved["heading"]}", weight: "bold", size: 13pt)[标题黑体测试]\n\n'
        f'#text(font: "{resolved["mono"]}", size: 9pt)[int main() {{ return 0; }}]\n'
    )
    cres = compile_book_typst(doc, pal, tmp_path / "pf_check", ppi=144.0)
    audit = verify_pdf_embedded_fonts(
        cres.pdf_path,
        requested_families={"body": resolved["body"], "heading": resolved["heading"], "mono": resolved["mono"]},
        resolved_families=resolved,
    )
    assert not audit.missing_or_fallback_roles, audit.model_dump()
    assert all(ra.fallback_glyph_ratio == 0.0 for ra in audit.role_audits), audit.model_dump()

    # 2. Test paired comparison with 4 synthetic lines rendered in FandolHei Bold vs wrong FandolHei Regular baseline
    true_fam = "FandolHei" if cat.has_family("FandolHei") else resolved["heading"]
    texts = [
        "第一章 计算机网络与通信协议基础",
        "第二章 操作系统进程调度与内存管理",
        "第三章 编译原理词法分析与语法树",
        "第四章 数据库事务隔离与索引结构",
    ]
    synth_doc = (
        "#set page(width: 260pt, height: 48pt, margin: 10pt)\n"
        f'#set text(font: "{cat.typst_name(true_fam)}", size: 12pt, weight: "bold", lang: "zh", region: "cn")\n'
        + "\n#pagebreak()\n".join(f'"{t}"' for t in texts)
    )
    synth_pal = BookTypstPalette(font_dirs=cat.dirs_for_families([true_fam]))
    s_res = compile_book_typst(synth_doc, synth_pal, tmp_path / "synth_bold", ppi=144.0)
    samples: list[RoleFontSample] = []
    for i, (img_p, txt) in enumerate(zip(s_res.page_images, texts, strict=True)):
        g = cv2.imread(img_p, cv2.IMREAD_GRAYSCALE)
        ys, xs = np.nonzero(g < 220)
        y0, y1 = max(0, int(ys.min()) - 2), min(g.shape[0], int(ys.max()) + 3)
        x0, x1 = max(0, int(xs.min()) - 2), min(g.shape[1], int(xs.max()) + 3)
        crop = g[y0:y1, x0:x1]
        samples.append(
            RoleFontSample(
                page_number=i + 1,
                line_id=f"L{i + 1}",
                text=txt,
                crop_gray=crop,
                width_bp=(x1 - x0) * 72.0 / 144.0,
                height_bp=(y1 - y0) * 72.0 / 144.0,
            )
        )
    spec = match_role_font_with_real_typst(
        "heading",
        samples,
        [(true_fam, "regular"), (true_fam, "bold")],
        font_size_pt=12.0,
        catalog=cat,
        ppi=144.0,
        baseline_candidate=(true_fam, "regular"),
    )
    assert spec.font_weight == "bold", spec.model_dump()
    assert spec.held_out_gain is not None and spec.held_out_gain > 0.0, spec.model_dump()
    assert spec.should_replace_incumbent, spec.model_dump()
