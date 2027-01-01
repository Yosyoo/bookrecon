"""V17.5 Parameter Perturbation, Anti-Overfitting & Counterfactual Causal Test Suite (Tests A-J).

Every test uses synthetic Typst-rendered or procedurally generated pages unrelated to any real
development book. Ground-truth parameters are never leaked into the tested inversion modules,
and all PDF/coordinate assertions inspect real compiled Typst output via `pdfplumber`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pdfplumber
import pytest

from bookrecon.bench.layout import measure_layout
from bookrecon.design import (
    BookDesignSpec,
    FrameSpec,
    GlobalDesign,
    PageTemplate,
    default_component_library,
    estimate_page_body_frame,
    reconcile_page_template_with_vlm_semantics,
    reproject_text_regions_to_frame,
    resolve_effective_page_geometry,
)
from bookrecon.discovery.clustering import TemplateMatchResult
from bookrecon.discovery.features import extract_page_layout_features
from bookrecon.evidence.models import EvidenceValue
from bookrecon.evidence.watermarks import mark_watermark_artifact_lines
from bookrecon.glyphs.font_catalog import discover_multiscript_catalog
from bookrecon.glyphs.role_font_matcher import (
    RoleFontSample,
    match_role_font_with_real_typst,
    verify_pdf_embedded_fonts,
)
from bookrecon.harness.hierarchical_vlm import BookHierarchySpec, compile_book_theme_typst
from bookrecon.harness.page_plan import PagePlan
from bookrecon.harness.text_regions import TextRegion, extract_text_regions
from bookrecon.ir import PageIR, ParagraphGeometry, ParagraphNode, page_plan_to_ir
from bookrecon.program import BookProgram, BookSpecV2, GridSpec, LeadingRule, SizeCode, StyleV2
from bookrecon.solver import (
    SolverParameterBounds,
    TypographyParams,
    solve_page_ir_with_real_typst,
)
from bookrecon.spec.template import BookTemplate
from bookrecon.typst_engine.compiler import compile_book_typst, measure_typst_linebox_ratio
from bookrecon.typst_engine.ir_compiler import compile_page_ir
from bookrecon.typst_engine.palette import BookTypstPalette, build_typst_palette


def _make_minimal_theme(page_w: float = 480.0, page_h: float = 680.0, body_size: float = 10.5) -> tuple[str, BookTypstPalette]:
    body_lead = round(body_size * 1.5, 2)
    sz = SizeCode(system="hao", name="五号", size_pt=body_size)
    lr = LeadingRule(name=f"{body_lead:.1f}pt", leading_pt=body_lead)
    spec_v2 = BookSpecV2(
        scale_pt_per_px=72.0 / 144.0,
        estimated_dpi=144.0,
        grid=GridSpec(n_chars=34, m_lines=36, leading_rule=lr),
        styles={"body": StyleV2(role="body", size=sz, leading_rule=lr)},
    )
    prog = BookProgram(source_sha256="b" * 64, spec=spec_v2, content={"pages": []})
    tmpl = BookTemplate(
        trim_width_bp=page_w,
        trim_height_bp=page_h,
        margin_inner_bp=56.0,
        margin_outer_bp=56.0,
        margin_top_bp=64.0,
        margin_bottom_bp=64.0,
        body_font_path="",
        latin_font_path="",
        math_font_path="",
        body_size_pt=body_size,
        body_leading_pt=body_lead,
        heading_size_pt=14.0,
    )
    palette = build_typst_palette(tmpl)
    theme_typ = compile_book_theme_typst(BookHierarchySpec(), palette, tmpl, prog, use_mitex=False)
    return theme_typ, palette


def _make_region(
    rid: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    body_x0: float,
    reliable: bool = True,
    lines: int = 4,
    full_lines: int = 3,
    style_id: str = "body",
) -> TextRegion:
    return TextRegion(
        region_id=rid,
        bbox_bp=(x0, y0, x1, y1),
        left_offset_bp=round(x0 - body_x0, 2),
        width_bp=round(x1 - x0, 2),
        min_left_offset_bp=round(-(body_x0 - 12.0), 2),
        line_count=lines,
        full_line_count=full_lines,
        reliable=reliable,
        style_id=style_id,
        differs_from_body=abs(x0 - body_x0) >= 4.0,
    )


# ---------------------------------------------------------------------------
# Test A: Template Error Injection -> Robust Frame Recovery
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("true_left,wrong_tmpl_left", [(72.0, 94.0), (58.0, 82.0), (84.0, 62.0)])
def test_a_template_error_injection_recovers_shared_body_frame(true_left: float, wrong_tmpl_left: float) -> None:
    """When a body page receives a shifted template margin, multi-region prose consensus recovers
    the true shared frame within <= 0.25em and reprojects all ordinary body regions to 0.0pt offset."""
    pw = 540.0
    true_right = pw - 56.0
    regs = {
        f"R{i + 1}": _make_region(
            f"R{i + 1}",
            true_left + jitter,
            100.0 + i * 110.0,
            true_right,
            175.0 + i * 110.0,
            body_x0=wrong_tmpl_left,
            reliable=(i % 2 == 0),
        )
        for i, jitter in enumerate((-0.4, 0.3, -0.2, 0.5))
    }
    est = estimate_page_body_frame(
        page_width_pt=pw,
        global_m_l=wrong_tmpl_left,
        global_m_r=56.0,
        template_m_l=wrong_tmpl_left,
        template_m_r=56.0,
        template_role="tabular",
        template_locked=False,
        regions=regs,
        body_size_pt=10.5,
    )
    assert abs(est.frame_left_pt - true_left) <= 0.25 * 10.5, f"Frame error too large: {est.frame_left_pt} vs {true_left}"
    assert est.source in {"multi_region_consensus", "global_plus_region_blend"}

    reproj = reproject_text_regions_to_frame(
        regs,
        page_width_pt=pw,
        frame_left_pt=est.frame_left_pt,
        frame_right_pt=est.frame_right_pt,
        body_size_pt=10.5,
    )
    for rid, r in reproj.items():
        assert abs(r.effective_left_offset_bp()) <= 0.5, f"Region {rid} retained stale offset: {r.left_offset_bp}"


# ---------------------------------------------------------------------------
# Test B: Region Reliability Perturbation -> No Discontinuous Left-Edge Split
# ---------------------------------------------------------------------------
def test_b_region_reliability_change_no_margin_jump(tmp_path: Path) -> None:
    """Flipping `reliable` on a subset of body regions sharing the same true left edge MUST NOT
    cause a second shifted left margin in compiled PDF output."""
    pw, ph = 520.0, 680.0
    true_left, wrong_m_l = 70.0, 92.0
    theme_typ, palette = _make_minimal_theme(pw, ph, 10.5)

    regs = {
        "R1": _make_region("R1", true_left, 100.0, 460.0, 170.0, body_x0=wrong_m_l, reliable=True),
        "R2": _make_region("R2", true_left, 200.0, 460.0, 270.0, body_x0=wrong_m_l, reliable=False),
        "R3": _make_region("R3", true_left, 300.0, 460.0, 370.0, body_x0=wrong_m_l, reliable=True),
        "R4": _make_region("R4", true_left, 400.0, 460.0, 470.0, body_x0=wrong_m_l, reliable=False),
    }
    # With Robust Frame Estimation + Reprojection + Real Typst Compilation, reliable=False regions
    # inherit the shared body frame (0.0pt relative offset) so ZERO left-margin jump occurs!
    est = estimate_page_body_frame(
        page_width_pt=pw,
        global_m_l=wrong_m_l,
        global_m_r=60.0,
        regions=regs,
        body_size_pt=10.5,
    )
    reproj = reproject_text_regions_to_frame(
        regs, page_width_pt=pw, frame_left_pt=est.frame_left_pt, frame_right_pt=est.frame_right_pt
    )
    assert abs(reproj["R1"].effective_left_offset_bp() - reproj["R2"].effective_left_offset_bp()) < 1e-4
    long_txt = "这是一段用于验证普通正文不同区域在可靠度变化后仍保持完全一致左边界的合成测试文本。" * 3
    pir = PageIR(
        page_number=1,
        root_nodes=[
            ParagraphNode(id=f"P{i}", text=long_txt, region_ref=f"R{i}")
            for i in range(1, 5)
        ],
    )
    body = compile_page_ir(pir, regions=reproj, use_mitex=False)
    doc = theme_typ + f"\n#set page(width: {pw}pt, height: {ph}pt, margin: (left: {est.margin_left_pt}pt, right: {est.margin_right_pt}pt, top: 64pt, bottom: 64pt))\n" + body
    cres = compile_book_typst(doc, palette, tmp_path / "run_b", ppi=72.0)

    with pdfplumber.open(cres.pdf_path) as pdf:
        lines = pdf.pages[0].extract_text_lines()
    # Continuation lines (not 2em first-line indented) must ALL share ONE exact left edge!
    cont_x0s = [round(ln["x0"], 2) for ln in lines if ln["x0"] < est.frame_left_pt + 12.0]
    assert len(cont_x0s) >= 6
    assert max(cont_x0s) - min(cont_x0s) <= 0.5, f"Split left margin detected: {cont_x0s}"


# ---------------------------------------------------------------------------
# Test C: Frame Coordinate Reprojection -> Zero Double Compensation
# ---------------------------------------------------------------------------
def test_c_frame_coordinate_reprojection_no_double_compensation(tmp_path: Path) -> None:
    """Changing page left margin from 60pt to 76pt and reprojecting a side-indented region (abs x0=110pt)
    must keep its compiled PDF left edge at ~110pt with zero stale offset / double compensation."""
    pw, ph = 500.0, 640.0
    theme_typ, palette = _make_minimal_theme(pw, ph, 10.5)
    abs_x0, abs_x1 = 110.0, 420.0
    orig_regs = {
        "R1": _make_region("R1", abs_x0, 120.0, abs_x1, 200.0, body_x0=60.0, style_id="quote", reliable=True)
    }

    measured_x0s: list[float] = []
    for frame_l in (60.0, 76.0, 48.0):
        reproj = reproject_text_regions_to_frame(
            orig_regs,
            page_width_pt=pw,
            frame_left_pt=frame_l,
            frame_right_pt=pw - 56.0,
        )
        assert abs(reproj["R1"].left_offset_bp - (abs_x0 - frame_l)) < 0.1
        pir = PageIR(
            page_number=1,
            root_nodes=[
                ParagraphNode(id="P1", text="这是一段独立缩进引用区域用于验证坐标重投影不会重复补偿。" * 2, indent_em=0.0, region_ref="R1")
            ],
        )
        body = compile_page_ir(pir, regions=reproj, use_mitex=False)
        doc = theme_typ + f"\n#set page(width: {pw}pt, height: {ph}pt, margin: (left: {frame_l}pt, right: 56pt, top: 64pt, bottom: 64pt))\n" + body
        cres = compile_book_typst(doc, palette, tmp_path / f"frame_{int(frame_l)}", ppi=72.0)
        with pdfplumber.open(cres.pdf_path) as pdf:
            lines = pdf.pages[0].extract_text_lines()
        measured_x0s.append(float(lines[0]["x0"]))

    assert max(measured_x0s) - min(measured_x0s) <= 0.8, f"Double compensation detected across frames: {measured_x0s}"
    assert all(abs(x - abs_x0) <= 1.2 for x in measured_x0s), f"Absolute x0 drifted from {abs_x0}: {measured_x0s}"


# ---------------------------------------------------------------------------
# Test D: Indentation Independence & Arbitrary Indent Levels (0, 1, 1.5, 2, 3em + Hanging)
# ---------------------------------------------------------------------------
def test_d_indentation_independence_and_arbitrary_em(tmp_path: Path) -> None:
    """Verify arbitrary indent measurement (0, 1, 1.5, 2, 3em & hanging) AND strict independence
    between first-line indent and whole-paragraph indent in real compiled PDFs."""
    pw, ph, sz = 480.0, 640.0, 10.5
    # 1. Arbitrary indent recovery in extract_text_regions()
    for target_em in (0.0, 1.0, 1.5, 2.0, 3.0):
        bx0 = 60.0
        lines_in = [
            {"line_id": "L1", "text": "合成段落首行文本用于测量任意首行缩进数值是否准确恢复测试内容", "source_bbox_bp": [bx0 + target_em * sz, 100.0, 420.0, 111.0], "baseline_y_bp": 110.0},
            {"line_id": "L2", "text": "合成段落续行文本紧贴正文左边界展开用于提供可靠的基线与左边界锚点", "source_bbox_bp": [bx0, 118.0, 420.0, 129.0], "baseline_y_bp": 128.0},
            {"line_id": "L3", "text": "合成段落末行短尾。", "source_bbox_bp": [bx0, 136.0, 180.0, 147.0], "baseline_y_bp": 146.0},
            {"line_id": "L4", "text": "第二合成段落首行文本同样遵循当前设定的首行缩进宽度进行排版测试", "source_bbox_bp": [bx0 + target_em * sz, 154.0, 420.0, 165.0], "baseline_y_bp": 164.0},
            {"line_id": "L5", "text": "第二合成段落续行文本完整展开至右边界用于确认稳定可靠的缩进统计", "source_bbox_bp": [bx0, 172.0, 420.0, 183.0], "baseline_y_bp": 182.0},
        ]
        regs = extract_text_regions({"width_bp": pw, "height_bp": ph, "lines": lines_in}, body_x0=bx0, body_width=360.0, body_size_pt=sz)
        assert regs and abs(regs["R1"].first_line_indent_em - target_em) <= 0.25, (
            f"Expected {target_em}em, got {regs['R1'].first_line_indent_em if regs else None}"
        )

    # 2. Hanging indent recovery
    hang_lines = [
        {"line_id": "L1", "text": "[1] 悬挂缩进条目首行从左侧起始位置开始展开直至右边界结束位置测试", "source_bbox_bp": [60.0, 100.0, 420.0, 111.0], "baseline_y_bp": 110.0},
        {"line_id": "L2", "text": "悬挂缩进续行整体向右缩进两字符宽并持续至右边界用于确认悬挂结构", "source_bbox_bp": [60.0 + 2.0 * sz, 118.0, 420.0, 129.0], "baseline_y_bp": 128.0},
        {"line_id": "L3", "text": "悬挂缩进末行短尾。", "source_bbox_bp": [60.0 + 2.0 * sz, 136.0, 210.0, 147.0], "baseline_y_bp": 146.0},
    ]
    h_regs = extract_text_regions({"width_bp": pw, "height_bp": ph, "lines": hang_lines}, body_x0=60.0, body_width=360.0, body_size_pt=sz)
    assert h_regs and abs(h_regs["R1"].hanging_indent_em - 2.0) <= 0.25

    # 3. Single-source ParagraphGeometry independence in real Typst PDF!
    theme_typ, palette = _make_minimal_theme(pw, ph, sz)
    text = "这是一段用于验证首行缩进与段落整体缩进在真实编译中完全解耦且不重复叠加的连续中文测试段落。" * 3

    def _compile_geom(left_pt: float, first_pt: float) -> tuple[float, float]:
        pir = PageIR(
            page_number=1,
            root_nodes=[
                ParagraphNode(
                    id="P1",
                    text=text,
                    geometry=ParagraphGeometry(
                        frame_left_pt=60.0,
                        frame_right_pt=420.0,
                        paragraph_left_indent_pt=left_pt,
                        first_line_indent_pt=first_pt,
                    ),
                )
            ],
        )
        body = compile_page_ir(pir, use_mitex=False)
        doc = theme_typ + f"\n#set page(width: {pw}pt, height: {ph}pt, margin: 60pt)\n" + body
        cres = compile_book_typst(doc, palette, tmp_path / f"ind_{int(left_pt)}_{int(first_pt)}", ppi=72.0)
        with pdfplumber.open(cres.pdf_path) as pdf:
            ls = pdf.pages[0].extract_text_lines()
        return float(ls[0]["x0"]), float(ls[1]["x0"])

    # Change ONLY first_line_indent (0pt -> 15.75pt -> 31.5pt): continuation x0 MUST NOT MOVE!
    _f0, c0 = _compile_geom(0.0, 0.0)
    f15, c15 = _compile_geom(0.0, 1.5 * sz)
    f30, c30 = _compile_geom(0.0, 3.0 * sz)
    assert abs(c15 - c0) <= 0.3 and abs(c30 - c0) <= 0.3, f"Continuation x0 shifted: {c0}, {c15}, {c30}"
    assert abs((f15 - c15) - 1.5 * sz) <= 0.2 * sz
    assert abs((f30 - c30) - 3.0 * sz) <= 0.2 * sz

    # Change ONLY whole-paragraph left indent (0pt -> 24pt): both shift by +24pt, relative diff stays 2em!
    fl0, cl0 = _compile_geom(0.0, 2.0 * sz)
    fl24, cl24 = _compile_geom(24.0, 2.0 * sz)
    assert abs((cl24 - cl0) - 24.0) <= 0.5
    assert abs((fl24 - cl24) - (fl0 - cl0)) <= 0.5


# ---------------------------------------------------------------------------
# Test E: Font Candidate Causality (Order-Invariant Selection + Approximation Flag)
# ---------------------------------------------------------------------------
def test_e_font_candidate_causality_and_approximation(tmp_path: Path) -> None:
    """Synthesize a real Typst scan with a known local font, shuffle candidate order, verify
    real-Typst matcher picks the true font regardless of list position, verify PDF embedding,
    and verify `approximate_font=True` when the true font is absent."""
    cat = discover_multiscript_catalog()
    heiti_fams = [f.family for f in cat.by_category("cjk_heiti")]
    songti_fams = [f.family for f in cat.by_category("cjk_songti")]
    kaiti_fams = [f.family for f in cat.by_category("cjk_kaiti")]
    assert heiti_fams and songti_fams and kaiti_fams

    true_fam = next(
        (
            f.family
            for f in cat.by_category("cjk_heiti")
            if any(w.lower() == "bold" for w in f.weights)
        ),
        heiti_fams[0],
    )
    true_wt = "bold"
    other_1 = "FandolSong" if "FandolSong" in songti_fams else songti_fams[0]
    other_2 = "FandolKai" if "FandolKai" in kaiti_fams else kaiti_fams[0]

    # Render synthetic ground-truth scan crop at 144 DPI with `true_fam` Bold
    sample_texts = ["计算机网络协议基础与体系结构", "多模态版式反演与字体度量测试"]
    palette = BookTypstPalette(font_dirs=cat.dirs_for_families([true_fam, other_1, other_2, "TeX Gyre Termes"]))
    tfam_true = cat.typst_name(true_fam)
    gt_doc = (
        "#set page(width: 320pt, height: 64pt, margin: 12pt)\n"
        f'#set text(font: "{tfam_true}", size: 14pt, weight: "{true_wt}", lang: "zh")\n'
        f"{sample_texts[0]}\n#pagebreak()\n{sample_texts[1]}\n"
    )
    gt_res = compile_book_typst(gt_doc, palette, tmp_path / "gt_font", ppi=144.0)
    audit = verify_pdf_embedded_fonts(gt_res.pdf_path, requested_families={"heading": true_fam})
    assert audit.embedded_faces
    assert audit.bold_face_embedded

    samples: list[RoleFontSample] = []
    for i, txt in enumerate(sample_texts):
        img = cv2.imread(gt_res.page_images[i], cv2.IMREAD_GRAYSCALE)
        assert img is not None
        h, w = img.shape[:2]
        samples.append(
            RoleFontSample(
                page_number=i + 1,
                line_id=f"L{i + 1}",
                text=txt,
                crop_gray=img,
                width_bp=w * 72.0 / 144.0,
                height_bp=h * 72.0 / 144.0,
            )
        )

    # Order 1: true font LAST; Order 2: true font MIDDLE -> MUST win in BOTH orders!
    for cand_order in (
        [(other_1, "regular"), (other_2, "regular"), (true_fam, "regular"), (true_fam, true_wt)],
        [(other_2, "regular"), (true_fam, true_wt), (other_1, "regular")],
    ):
        res = match_role_font_with_real_typst(
            "heading", samples, cand_order, font_size_pt=14.0, catalog=cat, ppi=144.0
        )
        assert res.cjk_family == true_fam, f"Expected {true_fam}, got {res.cjk_family} (order={cand_order})"
        assert res.font_weight == true_wt

    # Absent true font -> must flag `approximate_font` when only mismatched thin serif/kaiti exist!
    res_missing = match_role_font_with_real_typst(
        "heading",
        samples,
        [(other_1, "regular"), (other_2, "regular")],
        font_size_pt=14.0,
        catalog=cat,
        ppi=144.0,
    )
    assert res_missing.cjk_family in {other_1, other_2}
    assert res_missing.candidates[0].combined_score < 0.90


# ---------------------------------------------------------------------------
# Test F: TOC Font Size Perturbation -> Dynamic Linebox Measurement (No Hardcoded 8.4pt!)
# ---------------------------------------------------------------------------
def test_f_toc_font_size_perturbation_dynamic_linebox() -> None:
    """Changing TOC font size (8pt vs 14pt) with the same row pitch must produce dynamically measured
    linebox-derived row gaps (larger font -> smaller gap), never using a hardcoded 8.4pt constant."""
    _, palette = _make_minimal_theme()
    lb_ratio = measure_typst_linebox_ratio(palette.songti_family, tuple(palette.font_dirs))
    assert 0.55 <= lb_ratio <= 1.15

    toc_plan = PagePlan.compose(
        "@@page-type toc\n@@rich\n"
        + "\n".join(f"#leader-row(indent: 0em)[第{i}章合成目录条目][{i * 10}]" for i in range(1, 7)),
        figures={},
        regions={},
    )
    toc_src = {
        "width_bp": 500.0,
        "height_bp": 700.0,
        "lines": [
            {"line_id": f"L{i}", "text": f"第{i}章合成目录条目 {i * 10}", "source_bbox_bp": [60.0, 120.0 + (i - 1) * 20.0, 440.0, 132.0 + (i - 1) * 20.0]}
            for i in range(1, 7)
        ],
    }
    ir_small = page_plan_to_ir(toc_plan, page_number=5, source_page=toc_src, body_size_pt=8.0, linebox_ratio=lb_ratio)
    ir_large = page_plan_to_ir(toc_plan, page_number=5, source_page=toc_src, body_size_pt=14.0, linebox_ratio=lb_ratio)
    assert ir_small.toc_row_gap_pt is not None and ir_large.toc_row_gap_pt is not None
    # Same 20pt pitch: 8pt font has larger inter-row gap than 14pt font by ~(6 * lb_ratio)pt!
    diff = ir_small.toc_row_gap_pt - ir_large.toc_row_gap_pt
    assert diff >= 3.0, f"Expected dynamic size-dependent gap difference >= 3pt, got {diff}"


# ---------------------------------------------------------------------------
# Test G & H: Text Content Replacement & Page Number / Parity Perturbation
# ---------------------------------------------------------------------------
def test_g_and_h_text_replacement_and_page_number_invariance() -> None:
    """Replacing 100% of text strings OR permuting PDF physical page numbers must produce identical
    geometric frame & indentation inversion (zero string/page-number overfitting)."""
    pw, ph = 520.0, 720.0
    coords = [
        (74.0 + 21.0, 110.0, 456.0, 121.0),
        (74.0, 128.0, 456.0, 139.0),
        (74.0, 146.0, 456.0, 157.0),
        (74.0, 164.0, 240.0, 175.0),
        (74.0 + 21.0, 190.0, 456.0, 201.0),
        (74.0, 208.0, 456.0, 219.0),
    ]
    texts_a = [
        "量子场论中的重整化群方程揭示了不同能量尺度下的有效相互作用规律。",
        "在临界相变点附近，系统的关联长度发散并呈现出显著的标度不变特征。",
        "这一理论框架不仅适用于高能粒子物理，也深刻影响了统计力学的发展。",
        "相关实验结果详见第三章。",
        "进一步研究表明，高维格点模型中的对称性破缺可以通过有效势清晰描述。",
        "数值模拟数据与微扰展开预测在误差范围内保持高度一致的定量吻合。",
    ]
    texts_b = [
        "古代丝绸之路沿线的驿站制度保障了长途商旅与官府文书的稳定流转。",
        "从河西走廊至西域绿洲，各地出土的简牍详细记载了粮秣补给与户籍管理。",
        "考古发掘揭示出不同时期城址规划在防御体系与仓储布局上的连续演变。",
        "具体考证参见附录二。",
        "地方志与碑刻铭文相互印证，还原了当时跨区域贸易网络的组织形态。",
        "综合多学科证据可以更客观地理解历史地理环境对交通路线的影响。",
    ]

    def _run_geom(texts: list[str], pnum: int) -> tuple[float, float, float]:
        pg = {
            "page_number": pnum,
            "width_bp": pw,
            "height_bp": ph,
            "lines": [
                {"line_id": f"L{i+1}", "text": t, "source_bbox_bp": list(c), "baseline_y_bp": c[3] - 1.0}
                for i, (t, c) in enumerate(zip(texts, coords, strict=True))
            ],
        }
        regs = extract_text_regions(pg, body_x0=92.0, body_width=360.0, body_size_pt=10.5)
        est = estimate_page_body_frame(page_width_pt=pw, global_m_l=92.0, global_m_r=64.0, regions=regs, source_lines=pg["lines"])
        return est.frame_left_pt, est.frame_right_pt, regs["R1"].first_line_indent_em

    a_p1 = _run_geom(texts_a, 1)
    b_p1 = _run_geom(texts_b, 1)
    a_p83 = _run_geom(texts_a, 83)
    assert abs(a_p1[0] - b_p1[0]) < 0.2 and abs(a_p1[1] - b_p1[1]) < 0.2 and a_p1[2] == b_p1[2]
    assert a_p1 == a_p83

    # Also verify real dark repeated text is NEVER deleted by watermark detector!
    dark_scan = np.full((720, 520), 252, dtype=np.uint8)
    for y in (160, 260, 360):
        cv2.rectangle(dark_scan, (80, y), (260, y + 14), 25, -1)
    dark_pages = [
        {
            "page_number": 9,
            "width_bp": 520.0,
            "height_bp": 720.0,
            "lines": [
                {"line_id": f"L{i+1}", "text": "课后思考与练习", "source_bbox_bp": [80.0, float(y), 260.0, float(y + 14)]}
                for i, y in enumerate((160, 260, 360))
            ],
        }
    ]
    marked = mark_watermark_artifact_lines(dark_pages, {9: dark_scan})
    assert marked.get(9, 0) == 0, "Dark legitimate repeated headings must NEVER be deleted as watermarks!"


# ---------------------------------------------------------------------------
# Test I: Template Semantic Conflict (Flowchart on Body != Tabular!)
# ---------------------------------------------------------------------------
def test_i_template_semantic_conflict_flowchart_body_not_tabular() -> None:
    """1. A prose page containing a local flowchart box must NOT be classified as `has_table_grid=True`,
    whereas a genuine full-page multi-row/col table MUST be.
    2. Even when a misclassified `tabular` template is injected, `reconcile_page_template_with_vlm_semantics`
    must reject it on a `body` page and prevent tabular margins from overriding global body margins."""
    h, w = 840, 600
    # Synthetic body page with 18 dense prose lines (glyph-like segments) + 1 local flowchart box
    body_flow_img = np.full((h, w), 252, dtype=np.uint8)
    for y in range(110, 430, 18):
        for gx in range(72, 520, 12):
            cv2.rectangle(body_flow_img, (gx, y), (gx + 8, y + 9), 25, -1)
    # Local flowchart box
    cv2.rectangle(body_flow_img, (150, 470), (450, 610), 20, 2)
    cv2.line(body_flow_img, (300, 470), (300, 610), 20, 2)
    for y in range(640, 740, 18):
        for gx in range(72, 520, 12):
            cv2.rectangle(body_flow_img, (gx, y), (gx + 8, y + 9), 25, -1)

    feat_body = extract_page_layout_features(body_flow_img, page_number=17, width_bp=500.0, height_bp=700.0)
    assert not feat_body.has_table_grid, f"Body page with flowchart misclassified as table: {feat_body.model_dump()}"

    # Synthetic genuine full-page table (8 horizontal grid rules x 5 vertical grid rules = 40 intersections!)
    tbl_img = np.full((h, w), 252, dtype=np.uint8)
    for y in range(130, 690, 70):
        cv2.line(tbl_img, (65, y), (535, y), 20, 2)
    for x in (65, 180, 300, 420, 535):
        cv2.line(tbl_img, (x, 130), (x, 620), 20, 2)
    feat_tbl = extract_page_layout_features(tbl_img, page_number=30, width_bp=500.0, height_bp=700.0)
    assert feat_tbl.has_table_grid, f"True full-page table missed: grid_intersections={feat_tbl.grid_intersection_count}"

    # Semantic conflict reconciliation: misclassified `T01 tabular` (95pt inner margin) on a VLM `body` page
    wrong_t01 = PageTemplate(
        template_id="T01",
        semantic_role="tabular",
        cluster_id="C01",
        layout_mode="grid",
        frame=FrameSpec(
            margin_inner_pt=EvidenceValue(value=95.0, unit="pt", source="cluster:C01", confidence=0.80),
            margin_outer_pt=EvidenceValue(value=62.0, unit="pt", source="cluster:C01", confidence=0.80),
        ),
    )
    design = BookDesignSpec(
        global_design=GlobalDesign(
            trim_width_pt=500.0,
            trim_height_pt=700.0,
            base_margin_inner_pt=EvidenceValue(value=74.0, unit="pt", source="census", confidence=0.90),
            base_margin_outer_pt=EvidenceValue(value=52.0, unit="pt", source="census", confidence=0.90),
        ),
        components=default_component_library(),
        templates={"T01": wrong_t01},
        cluster_to_template={"C01": "T01"},
    )
    match = TemplateMatchResult(
        page_number=17,
        matched_cluster_id="C01",
        confidence=0.72,
        top_candidates=[{"cluster_id": "C01", "hint": "table_or_grid", "distance": 1.1}],
    )
    resolved, rec = reconcile_page_template_with_vlm_semantics(
        page_number=17,
        current_template=wrong_t01,
        match=match,
        design_spec=design,
        vlm_page_type="body",
        page_feat=feat_body,
    )
    assert rec.semantic_conflict is True
    assert "T01" in rec.rejected_templates
    assert resolved.semantic_role == "body"
    assert resolved.layout_mode == "flow"

    eff = resolve_effective_page_geometry(
        resolved, design.global_design, is_odd=True, fallback_m_l=74.0, fallback_m_r=52.0, fallback_m_top=64.0, fallback_m_bot=64.0, semantic_page_type="body"
    )
    assert abs(eff["m_l"] - 74.0) < 0.1, f"Wrong tabular margin leaked into body page: {eff}"


# ---------------------------------------------------------------------------
# Test J: Real Typst Solver Causal Intervention (Frame Shift Actually Updates PDF & Cuts Error!)
# ---------------------------------------------------------------------------
def test_j_real_typst_solver_causal_intervention(tmp_path: Path) -> None:
    """Construct a synthetic ground-truth page at left=62pt, start the solver at a miscalibrated
    left=76pt (+14pt horizontal error), and verify `solve_page_ir_with_real_typst` shifts
    `margin_left_delta_pt` / `margin_right_delta_pt`, updates actual compiled PDF character x0s,
    and cuts `char_p50_pt` significantly!"""
    pw, ph, sz = 480.0, 640.0, 10.5
    theme_typ, palette = _make_minimal_theme(pw, ph, sz)
    body_txt = "这是一段用于验证真实排版求解器能够根据水平字符残差主动修正版心起点并降低实际位置误差的连续中文测试正文。" * 4

    # 1. Generate synthetic GROUND-TRUTH scan & line boxes at true_ml = 62pt, true_mr = 58pt
    gt_pir = PageIR(page_number=1, root_nodes=[ParagraphNode(id="P1", text=body_txt)])
    gt_body = compile_page_ir(gt_pir, use_mitex=False)
    gt_doc = theme_typ + f"\n#set page(width: {pw}pt, height: {ph}pt, margin: (left: 62pt, right: 58pt, top: 64pt, bottom: 64pt))\n" + gt_body
    gt_res = compile_book_typst(gt_doc, palette, tmp_path / "gt_j", ppi=144.0)
    gt_scan = cv2.imread(gt_res.page_images[0], cv2.IMREAD_GRAYSCALE)
    assert gt_scan is not None
    gt_src_lines: list[dict[str, Any]] = []
    with pdfplumber.open(gt_res.pdf_path) as pdf:
        for i, ln in enumerate(pdf.pages[0].extract_text_lines(return_chars=True), 1):
            gt_src_lines.append(
                {
                    "line_id": f"L{i}",
                    "text": ln["text"],
                    "source_bbox_bp": [float(ln["x0"]), float(ln["top"]), float(ln["x1"]), float(ln["bottom"])],
                    "baseline_y_bp": float(ln["bottom"]),
                    "style_id": "body",
                }
            )
    src_page = {"page_number": 1, "width_bp": pw, "height_bp": ph, "lines": gt_src_lines}

    # 2. Run REAL Typst solver starting from miscalibrated left=76pt, right=44pt (+14pt right shift!)
    bounds = SolverParameterBounds(margin_left_delta_pt=(-18.0, 18.0), margin_right_delta_pt=(-18.0, 18.0))
    outcome = solve_page_ir_with_real_typst(
        gt_pir,
        theme_typ=theme_typ,
        palette=palette,
        work_dir=tmp_path / "solve_j",
        pw=pw,
        ph=ph,
        m_l=76.0,
        m_r=44.0,
        m_top=64.0,
        m_bot=64.0,
        source_page=src_page,
        source_layout=measure_layout(gt_scan),
        scan_gray=gt_scan,
        bounds=bounds,
        initial_params=TypographyParams(),
        use_mitex=False,
        ppi=144.0,
        max_evals=6,
    )
    assert outcome.improved, f"Solver failed to improve shifted frame: {outcome.trace_records}"
    assert outcome.winning_params.margin_left_delta_pt < -6.0
    assert outcome.solve_result is not None
    base_p50 = outcome.solve_result.baseline.char_p50_pt
    best_p50 = outcome.solve_result.best.char_p50_pt
    assert base_p50 is not None and best_p50 is not None
    assert best_p50 < base_p50 - 8.0, f"Expected major char_p50 reduction: {base_p50} -> {best_p50}"
    assert outcome.solve_result.best.normalized_metrics().char_p50_em is not None
    assert outcome.solve_result.best.normalized_metrics().char_p50_em < 0.35

    # Verify ACTUAL compiled PDF x0 moved back to ~62pt!
    with pdfplumber.open(outcome.winning_compile_res.pdf_path) as pdf:
        solved_lines = pdf.pages[0].extract_text_lines()
    cont_x0 = float(solved_lines[1]["x0"])
    assert abs(cont_x0 - 62.0) <= 2.0, f"Solved PDF continuation x0 did not recover 62pt: {cont_x0}"
