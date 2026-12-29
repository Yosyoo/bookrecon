"""BookRecon V18.0 causal, sequencing, whole-book style discovery, and multi-DPI invariance tests.

Strictly synthetic, zero-overfit fixtures (zero book names, real page numbers, or sample text)
verifying real Typst compilation and PDF-level causality without external VLM network calls.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pdfplumber
import pytest

from bookrecon.bench.layout import (
    CharPositionMetrics,
    LayoutDelta,
    LayoutIR,
    align_source_and_render_chars,
)
from bookrecon.config import VLMConfig
from bookrecon.design.specs import (
    PageTemplate,
)
from bookrecon.design.style_discovery import (
    DiscoveredStyleSpec,
    StyleDictionary,
    audit_style_dictionary_in_pdf,
    discover_book_visual_styles,
    interpret_visual_styles_vlm,
)
from bookrecon.glyphs.font_catalog import discover_multiscript_catalog
from bookrecon.glyphs.role_font_matcher import (
    RoleFontSample,
    match_role_font_with_real_typst,
    preflight_resolve_typst_fonts,
    verify_pdf_embedded_fonts,
)
from bookrecon.harness import hierarchical_vlm as hvlm
from bookrecon.harness.hierarchical_vlm import (
    BookHierarchySpec,
    RelationalPageTelemetry,
    compile_book_theme_typst,
    run_hierarchical_vlm_harness,
)
from bookrecon.harness.page_plan import PagePlan
from bookrecon.ir import (
    CodeBlockNode,
    HeadingNode,
    PageIR,
    ParagraphNode,
    TOCEntryNode,
    page_plan_to_ir,
)
from bookrecon.nontext.detect import NonTextRegion
from bookrecon.nontext.reconstruct import reconstruct_vector_diagram
from bookrecon.program import BookProgram, BookSpecV2, GridSpec, LeadingRule, SizeCode, StyleV2
from bookrecon.solver.grid_solver import solve_toc_or_grid_layout
from bookrecon.solver.typst_loop import solve_page_ir_with_real_typst
from bookrecon.spec.template import BookTemplate
from bookrecon.typst_engine.compiler import compile_book_typst
from bookrecon.typst_engine.ir_compiler import compile_page_ir
from bookrecon.typst_engine.palette import build_typst_palette
from bookrecon.verification.char_metrology import CharErrorSignature
from bookrecon.verification.figure_fidelity import (
    build_retained_raster_verdict,
    classify_figure_asset,
    is_figure_class_vectorizable,
    verify_revectorized_figure,
)
from bookrecon.verification.page_dimensions import (
    build_page_verification_dimensions,
    compute_render_artifact_sha256,
    has_reliable_geometry_trigger,
    summarize_verification_by_page_type,
)


def _minimal_book(pages: list[dict], *, pw: float = 440.0, ph: float = 640.0) -> tuple[BookProgram, BookTemplate]:
    sz = SizeCode(system="point", name="body", size_pt=10.5)
    lr = LeadingRule(name="body", leading_pt=16.5)
    spec_v2 = BookSpecV2(
        scale_pt_per_px=0.5,
        estimated_dpi=144.0,
        grid=GridSpec(n_chars=30, m_lines=28, leading_rule=lr),
        styles={"body": StyleV2(role="body", size=sz, leading_rule=lr)},
    )
    prog = BookProgram(
        source_sha256="b" * 64,
        spec=spec_v2,
        content={"pages": pages},
    )
    tmpl = BookTemplate(
        trim_width_bp=pw,
        trim_height_bp=ph,
        margin_inner_bp=54.0,
        margin_outer_bp=54.0,
        margin_top_bp=54.0,
        margin_bottom_bp=54.0,
        body_font_path="",
        latin_font_path="",
        math_font_path="",
        body_size_pt=10.5,
        body_leading_pt=16.5,
        heading_size_pt=14.0,
    )
    return prog, tmpl


def _draw_synthetic_scan(pw: float, ph: float, lines: list[dict], *, dpi: float = 144.0) -> np.ndarray:
    scale = dpi / 72.0
    img = np.full((round(ph * scale), round(pw * scale)), 255, dtype=np.uint8)
    for ln in lines:
        x0, y0, x1, y1 = ln["source_bbox_bp"]
        px0, py0 = max(0, round(x0 * scale)), max(0, round(y0 * scale))
        px1, py1 = min(img.shape[1], round(x1 * scale)), min(img.shape[0], round(y1 * scale))
        val = int(ln.get("_ink_gray", 30))
        thick = max(1, round(float(ln.get("_stroke_frac", 0.35)) * max(2, py1 - py0)))
        cy = (py0 + py1) // 2
        img[max(py0, cy - thick // 2) : min(py1, cy + thick // 2 + 1), px0:px1] = val
    return img


# ---------------------------------------------------------------------------
# 1. Acceptance & Optimization Sequencing + 5-Dimension Verification
# ---------------------------------------------------------------------------


def test_v18_qa_no_defects_cannot_mask_geometry_and_invalidates_on_render_change() -> None:
    """NO DEFECTS only represents visual opinion for one render digest:
    - Reliable geometry error triggers solver instead of early-stop.
    - Changing render invalidates stale visual approval via sha256 mismatch.
    - 5-dimension overall_passed NEVER masks a failing dimension.
    """
    tel = RelationalPageTelemetry(
        page_number=1,
        compiled=True,
        compiled_via_ir=True,
        visual_verified=True,
        page_count=1,
        cjk_recall=1.0,
        bigram_recall=1.0,
        num_token_recall=1.0,
        formula_recall=1.0,
        figure_recall=1.0,
        layout=LayoutDelta(
            source=LayoutIR(extent=None, grid=None, bands=0),
            render=LayoutIR(extent=None, grid=None, bands=0),
            char_pos=CharPositionMetrics(
                source_chars=40,
                render_chars=40,
                matched_chars=36,
                measured_chars=30,
                estimated_chars=6,
                measured_char_ratio=0.833,
                match_coverage=0.90,
                unmatched_char_rate=0.10,
                p50_pt=38.4,
                p90_pt=45.2,
                p95_pt=49.1,
                error_signature=CharErrorSignature(sample_count=36, uniform_dx_pt=16.5),
            ),
        ),
    )
    trig, reasons = has_reliable_geometry_trigger(tel)
    assert trig is True
    assert any("char_p50_high" in r for r in reasons)
    assert any("uniform_dx_shift" in r for r in reasons)

    sha_v1 = compute_render_artifact_sha256("body v1", "setup v1", theme_typ="theme v1", figure_paths=["a.pdf"])
    sha_v2 = compute_render_artifact_sha256("body v2", "setup v1", theme_typ="theme v1", figure_paths=["a.pdf"])
    assert sha_v1 != sha_v2

    # Same digest: visual passes, but geometry FAILS -> overall_passed MUST be False!
    dims_same = build_page_verification_dimensions(
        tel,
        semantic_role="title",
        render_revision=1,
        current_render_sha256=sha_v1,
        verified_render_sha256=sha_v1,
    )
    assert dims_same.visual.status == "pass"
    assert dims_same.geometry.status == "fail"
    assert dims_same.overall_passed is False
    assert "geometry" in dims_same.unmet_dimensions

    # Post-solver render changed without re-QA -> stale approval MUST be invalidated!
    dims_stale = build_page_verification_dimensions(
        tel,
        semantic_role="title",
        render_revision=2,
        current_render_sha256=sha_v2,
        verified_render_sha256=sha_v1,
    )
    assert dims_stale.visual.status == "fail"
    assert "stale_visual_approval_sha_mismatch" in dims_stale.visual.blockers
    assert dims_stale.overall_passed is False

    # By-page-type summary preserves fallbacks, rollbacks, and unmatched rate
    summary = summarize_verification_by_page_type(
        [dims_same],
        [tel],
        feedback_history=[
            {"target": "page:1", "rolled_back": True},
            {"target": "page:1", "rolled_back": False},
        ],
    )
    bucket = summary["title/flow"]
    assert bucket["page_count"] == 1
    assert bucket["overall_passed"] == 0
    assert bucket["visual_passed"] == 1
    assert bucket["geometry_passed"] == 0
    assert bucket["feedback_actions"] == 2
    assert bucket["feedback_rollbacks"] == 1
    assert bucket["rollback_rate"] == 0.5
    assert bucket["mean_unmatched_char_rate"] == pytest.approx(0.10, abs=1e-3)


def test_v18_harness_no_defects_retains_geometry_trigger_and_skips_redundant_qa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end harness test: VLM returning `NO DEFECTS` on a page with large reliable
    horizontal offset MUST NOT early-stop before geometry solving, MUST NOT issue redundant
    QA calls when render digest is unchanged, and MUST write 5-dimension verification.json.
    """
    pw, ph = 440.0, 640.0
    # Deliberately place scan lines shifted +24pt right of default 54pt margin to trigger geometry error
    lines = [
        {
            "line_id": f"L{i + 1}",
            "text": f"测试排版几何偏移校验连续段落正文内容第{i + 1}行样本文字。",
            "source_bbox_bp": [78.0, 72.0 + i * 18.0, 396.0, 84.0 + i * 18.0],
            "baseline_y_bp": 82.0 + i * 18.0,
            "x_bp": 78.0,
        }
        for i in range(4)
    ]
    pages = [{"page_number": 1, "width_bp": pw, "height_bp": ph, "lines": lines, "nontext_blocks": []}]
    prog, tmpl = _minimal_book(pages, pw=pw, ph=ph)
    scans = {1: _draw_synthetic_scan(pw, ph, lines, dpi=96.0)}
    body_txt = "".join(ln["text"] for ln in lines)

    qa_calls = 0

    def _mock_vlm(prompt: str, images: list, cfg, **kwargs) -> str:
        nonlocal qa_calls
        if "Book Typographic Architect" in prompt:
            return '{"header":{"present":true}}'
        if "GLOBAL STYLE CALIBRATION" in prompt:
            return "{}"
        if "Round 2" in prompt or "Round 3" in prompt or "DEFECTS" in prompt:
            qa_calls += 1
            return "NO DEFECTS"
        return f"@@page-type body\n@@paragraph\n{body_txt}"

    monkeypatch.setattr(hvlm, "vlm_is_configured", lambda cfg: True)
    monkeypatch.setattr(hvlm, "call_mllm_vision", _mock_vlm)
    monkeypatch.setattr(hvlm, "run_doclayout_bp", lambda *a, **kw: [])
    monkeypatch.setattr(hvlm, "recognize_page_display_formulas_onnx", lambda *a, **kw: [])
    monkeypatch.setattr(hvlm, "classify_page_lines_onnx", lambda *a, **kw: {})
    monkeypatch.setattr(hvlm, "mitex_available", lambda: False)
    monkeypatch.setattr(
        hvlm,
        "infer_book_font_palette_mllm",
        lambda *a, **kw: (hvlm.InferredFontPalette(), discover_multiscript_catalog()),
    )

    out_dir = tmp_path / "run_seq"
    res = run_hierarchical_vlm_harness(
        prog,
        tmpl,
        scans,
        out_dir,
        vlm_config=VLMConfig(model="mock-v18"),
        max_rounds=3,
        ppi=96.0,
        enable_table_subinspector=False,
    )
    assert res.verification_path and Path(res.verification_path).is_file()
    ver = json.loads(Path(res.verification_path).read_text(encoding="utf-8"))
    assert ver["engine_version"] == "18.0"
    assert "1" in ver["page_dimensions"]
    assert ver["by_page_type_summary"]
    p1_dim = ver["page_dimensions"]["1"]
    assert set(p1_dim.keys()) >= {"content", "geometry", "typography", "graphics", "visual", "overall_passed"}
    # Because render sha did not change between Round 2 and Round 3 when no better patch arrived,
    # QA must NOT spam redundant identical-render calls!
    assert qa_calls <= 2


# ---------------------------------------------------------------------------
# 2. TOC Universal Root-Cause Fixes
# ---------------------------------------------------------------------------


def test_v18_toc_grid_solver_no_double_count_and_adapter_recovers_level_indents() -> None:
    """Verify all three universal TOC root-cause fixes:
    1. Single-line TOC grid solver does NOT double-count leading + row_gap.
    2. `page_plan_to_ir` recovers physical per-level TOC horizontal indents (0 / 2 / 4 em)
       and computes `toc_row_gap` against the active font's `linebox_ratio`.
    3. `align_source_and_render_chars` filters cross-row duplicate-char jumps.
    """
    # 1. Single-line TOC with 28 rows at 10.5pt (linebox=7.0pt) + 7.5pt gap -> 28 * 14.5 = 406pt <= 440pt
    #    (With old double-counting of base_leading_pt=8.0pt, height was falsely 630pt -> crushed to 0.72!)
    sol = solve_toc_or_grid_layout(
        available_width_pt=330.0,
        available_height_pt=440.0,
        row_count=28,
        linebox_pt=7.0,
        base_leading_pt=8.0,
        base_row_gap_pt=7.5,
        single_line_rows=True,
    )
    assert sol.feasible is True
    assert sol.row_gap_pt == pytest.approx(7.5, abs=0.05)  # Must NOT pre-compress!
    assert sol.row_pitch_pt == pytest.approx(14.5, abs=0.05)

    # 2. Per-level horizontal indent recovery & active linebox_ratio sensitivity
    src_lines = [
        {"line_id": "L1", "text": "目录", "source_bbox_bp": [190.0, 70.0, 250.0, 92.0]},
        {"line_id": "L2", "text": "第一章总论 1", "source_bbox_bp": [60.0, 140.0, 380.0, 151.0]},
        {"line_id": "L3", "text": "第一节背景 2", "source_bbox_bp": [81.0, 158.0, 380.0, 169.0]},
        {"line_id": "L4", "text": "一基本概念 3", "source_bbox_bp": [102.0, 176.0, 380.0, 187.0]},
        {"line_id": "L5", "text": "第二章方法 10", "source_bbox_bp": [60.0, 194.0, 380.0, 205.0]},
        {"line_id": "L6", "text": "第一节模型 11", "source_bbox_bp": [81.0, 212.0, 380.0, 223.0]},
    ]
    plan_txt = (
        "@@page-type toc\n"
        "@@heading\n#h1(align: center)[目录]\n"
        "@@rich\n"
        '#leader-row(indent: 0em)[第一章总论][1]\n'
        '#leader-row(indent: 1em)[第一节背景][2]\n'
        '#leader-row(indent: 2em)[一基本概念][3]\n'
        '#leader-row(indent: 0em)[第二章方法][10]\n'
        '#leader-row(indent: 1em)[第一节模型][11]\n'
    )
    from bookrecon.harness.page_plan import unwrap_plan_response

    plan = PagePlan.compose(unwrap_plan_response(plan_txt), {}, {})
    src_page = {"page_number": 5, "width_bp": 440.0, "height_bp": 640.0, "lines": src_lines}
    ir_tall_lb = page_plan_to_ir(plan, page_number=5, source_page=src_page, body_size_pt=10.5, linebox_ratio=0.80)
    ir_short_lb = page_plan_to_ir(plan, page_number=5, source_page=src_page, body_size_pt=10.5, linebox_ratio=0.65)
    toc_nodes = [n for n in ir_short_lb.root_nodes if isinstance(n, TOCEntryNode)]
    assert len(toc_nodes) == 5
    # Measured x0 offsets: 0pt -> 0.0em, 21pt/10.5 -> 2.0em, 42pt/10.5 -> 4.0em!
    assert toc_nodes[0].indent_em == pytest.approx(0.0, abs=0.05)
    assert toc_nodes[1].indent_em == pytest.approx(2.0, abs=0.05)
    assert toc_nodes[2].indent_em == pytest.approx(4.0, abs=0.05)
    # Shorter font linebox (0.65 vs 0.80) MUST yield a larger toc_row_gap_pt to preserve the same 18pt pitch!
    assert ir_short_lb.toc_row_gap_pt is not None and ir_tall_lb.toc_row_gap_pt is not None
    assert ir_short_lb.toc_row_gap_pt > ir_tall_lb.toc_row_gap_pt + 1.0

    # 3. Cross-row duplicate-char mismatch guard in `align_source_and_render_chars`
    # Two rows with long matching anchors + omitted middle row + trailing short "99" jumping 260pt across rows!
    src_p = {
        "lines": [
            {"text": "第一章算法分析导论12", "source_bbox_bp": [60.0, 100.0, 170.0, 112.0]},
            {"text": "第二章数据结构实现34", "source_bbox_bp": [60.0, 130.0, 170.0, 142.0]},
            {"text": "第三章缺失条目99", "source_bbox_bp": [60.0, 420.0, 140.0, 432.0]},
        ]
    }
    ren_chars = []
    for idx, ch in enumerate("第一章算法分析导论12"):
        ren_chars.append({"text": ch, "x0": 60.0 + idx * 10.0, "x1": 70.0 + idx * 10.0, "top": 102.0, "bottom": 114.0})
    for idx, ch in enumerate("第二章数据结构实现34"):
        ren_chars.append({"text": ch, "x0": 60.0 + idx * 10.0, "x1": 70.0 + idx * 10.0, "top": 132.0, "bottom": 144.0})
    # Render has a different label followed by "99" at y=160 while source had "99" at y=420 (260pt cross-row jump!)
    for idx, ch in enumerate("附录索引99"):
        ren_chars.append({"text": ch, "x0": 60.0 + idx * 10.0, "x1": 70.0 + idx * 10.0, "top": 160.0, "bottom": 172.0})
    cm = align_source_and_render_chars(src_p, [], ren_chars)
    assert cm is not None
    assert cm.cross_row_mismatch_count >= 2
    assert cm.p50_pt < 20.0  # Anchor rows stay clean, uncorrupted by cross-row jump
    assert cm.unmatched_char_rate > 0.0


def test_v18_typst_loop_evaluates_uncompressed_toc_first(tmp_path: Path) -> None:
    """`solve_page_ir_with_real_typst` on a grid/TOC page MUST evaluate (1.0, 1.0) first
    instead of overwriting `p_init` with a pre-compressed `0.72` seed!"""
    pw, ph = 440.0, 640.0
    src_lines = [
        {"line_id": f"L{i + 1}", "text": f"第{i + 1}节目录内容条目{i + 1}", "source_bbox_bp": [60.0, 90.0 + i * 18.0, 380.0, 102.0 + i * 18.0]}
        for i in range(10)
    ]
    prog, tmpl = _minimal_book([{"page_number": 1, "width_bp": pw, "height_bp": ph, "lines": src_lines}], pw=pw, ph=ph)
    pal = build_typst_palette(tmpl)
    spec = BookHierarchySpec()
    theme_typ = compile_book_theme_typst(spec, pal, tmpl, prog, use_mitex=False)

    rows = "\n".join(f"#leader-row(indent: 0em)[第{i + 1}节目录内容条目{i + 1}][{i + 1}]" for i in range(10))
    from bookrecon.harness.page_plan import unwrap_plan_response

    plan = PagePlan.compose(unwrap_plan_response(f"@@page-type toc\n@@rich\n{rows}"), {}, {})
    pir = page_plan_to_ir(plan, page_number=1, source_page=prog.content["pages"][0], body_size_pt=10.5)
    t_toc = PageTemplate(template_id="T_toc", semantic_role="toc", layout_mode="grid")

    outcome = solve_page_ir_with_real_typst(
        pir,
        template=t_toc,
        theme_typ=theme_typ,
        palette=pal,
        work_dir=tmp_path / "solve_toc",
        source_page=prog.content["pages"][0],
        source_layout=LayoutIR(extent=None, grid=None, bands=0),
        pw=pw,
        ph=ph,
        m_l=54.0,
        m_r=54.0,
        m_top=54.0,
        m_bot=54.0,
        is_odd=True,
        hdr_asc=20.0,
        ftr_desc=20.0,
        base_leading_pt=8.0,
        use_mitex=False,
        ppi=96.0,
        max_evals=4,
    )
    assert outcome.initial_params.block_gap_scale == pytest.approx(1.0, abs=1e-4)
    assert outcome.winning_params.block_gap_scale >= 0.85


# ---------------------------------------------------------------------------
# 3. Whole-Book Style Discovery (`StyleDictionary`) Causal Proof + `raw` Mono Fix
# ---------------------------------------------------------------------------


def test_v18_style_dictionary_discovery_vlm_interpretation_and_pdf_causality(tmp_path: Path) -> None:
    """Prove full V18.0 causal chain:
    1. Multi-page physical feature clustering discovers distinct styles (auto-K, low-conf unknown/inherited).
    2. VLM semantic interpretation binds distinct roles & hierarchy levels.
    3. Two nodes in the SAME semantic role (`HeadingNode(level=2)`) with distinct `style_ref`
       (`S02` bold Heiti 18pt vs `S03` regular Songti 13pt) embed genuinely distinct font faces
       and sizes in the final real Typst `book.pdf`!
    4. `CodeBlockNode` (`raw`) embeds the resolved `FONT_MONO` (never silent DejaVuSansMono fallback).
    5. `audit_style_dictionary_in_pdf` accurately distinguishes effective vs unreferenced styles.
    """
    pw, ph = 440.0, 640.0
    p1_lines = [
        {"line_id": "L1", "text": "第一部分系统总览", "source_bbox_bp": [110.0, 80.0, 330.0, 99.0], "_stroke_frac": 0.65},
        {"line_id": "L2", "text": "普通正文第一段用于建立全书主导正文字体基准尺寸。", "source_bbox_bp": [54.0, 120.0, 386.0, 130.5], "_stroke_frac": 0.30},
        {"line_id": "L3", "text": "普通正文第二行继续提供跨页稳定正文字体统计样本。", "source_bbox_bp": [54.0, 138.0, 386.0, 148.5], "_stroke_frac": 0.30},
        {"line_id": "L4", "text": "def compute_metric(x): return x * 2", "source_bbox_bp": [70.0, 170.0, 320.0, 179.5], "_stroke_frac": 0.28},
    ]
    p2_lines = [
        {"line_id": "L1", "text": "第二部分实验验证", "source_bbox_bp": [110.0, 80.0, 330.0, 99.0], "_stroke_frac": 0.65},
        {"line_id": "L2", "text": "次级小节标题样例", "source_bbox_bp": [54.0, 118.0, 195.0, 131.5], "_stroke_frac": 0.38},
        {"line_id": "L3", "text": "第二页普通正文延续全书一致的正文网格与版心宽度。", "source_bbox_bp": [54.0, 145.0, 386.0, 155.5], "_stroke_frac": 0.30},
        {"line_id": "L4", "text": "第二页普通正文次行确保主导聚类可靠识别为正文。", "source_bbox_bp": [54.0, 163.0, 386.0, 173.5], "_stroke_frac": 0.30},
        {"line_id": "L5", "text": "def verify_pdf(p): return True", "source_bbox_bp": [70.0, 195.0, 290.0, 204.5], "_stroke_frac": 0.28},
    ]
    pages = [
        {"page_number": 1, "width_bp": pw, "height_bp": ph, "lines": p1_lines},
        {"page_number": 2, "width_bp": pw, "height_bp": ph, "lines": p2_lines},
    ]
    scans = {
        1: _draw_synthetic_scan(pw, ph, p1_lines, dpi=144.0),
        2: _draw_synthetic_scan(pw, ph, p2_lines, dpi=144.0),
    }

    sdict, crops = discover_book_visual_styles(pages, scans, body_size_pt=10.5, body_leading_pt=17.5)
    assert len(sdict.styles) >= 3
    assert sdict.styles[0].style_id == "S01"
    assert sdict.styles[0].semantic_role == "body"
    # Singleton subheading cluster should start low-confidence/unknown or provisional
    assert any(st.style_id != "S01" for st in sdict.styles)

    # Mock VLM semantic interpretation on cluster crop board
    mock_interp = {}
    for st in sdict.styles:
        if st.style_id == "S01":
            mock_interp[st.style_id] = {
                "semantic_role": "body",
                "script_class": "songti",
                "font_weight": "regular",
                "alignment": "justify",
                "confidence": 0.94,
                "reasoning": "Dominant prose body",
            }
        elif st.feature_centroid.get("ascii_ratio", 0.0) > 0.7:
            mock_interp[st.style_id] = {
                "semantic_role": "code",
                "script_class": "mono",
                "font_weight": "regular",
                "alignment": "left",
                "confidence": 0.91,
                "reasoning": "ASCII monospace code",
            }
        elif st.font_size_pt >= 15.0:
            mock_interp[st.style_id] = {
                "semantic_role": "heading_l1",
                "hierarchy_level": 1,
                "script_class": "heiti",
                "font_weight": "bold",
                "alignment": "center",
                "confidence": 0.90,
                "reasoning": "Centered large heading",
            }
        else:
            mock_interp[st.style_id] = {
                "semantic_role": "unknown",
                "inherits_from": "S01",
                "confidence": 0.40,
                "reasoning": "Ambiguous singleton",
            }

    sdict_vlm = interpret_visual_styles_vlm(
        sdict,
        crops,
        vlm_config=VLMConfig(model="mock-v18"),
        call_vlm_fn=lambda prompt, imgs, cfg, **kw: json.dumps(mock_interp),
    )
    assert any(st.semantic_role == "heading_l1" and st.status == "confirmed" for st in sdict_vlm.styles)
    assert any(st.semantic_role == "code" and st.status == "confirmed" for st in sdict_vlm.styles)

    # Now build a controlled causal StyleDictionary with TWO distinct heading styles in the SAME broad role
    # + body + monospace code + an unreferenced style S99, and compile to REAL Typst PDF!
    cat = discover_multiscript_catalog()
    prog, tmpl = _minimal_book(pages, pw=pw, ph=ph)
    pal = build_typst_palette(tmpl)
    res_fams, pf_dirs, _ = preflight_resolve_typst_fonts(
        {
            "body": pal.songti_family,
            "heading": pal.heiti_family,
            "secondary": pal.kaiti_family,
            "latin_serif": pal.latin_family,
            "latin_sans": pal.latin_sans_family,
            "mono": pal.latin_mono_family,
        },
        palette=pal,
        catalog=cat,
    )
    pal = pal.model_copy(
        update={
            "songti_family": res_fams.get("body") or pal.songti_family,
            "heiti_family": res_fams.get("heading") or pal.heiti_family,
            "kaiti_family": res_fams.get("secondary") or pal.kaiti_family,
            "latin_mono_family": res_fams.get("mono") or pal.latin_mono_family,
            "font_dirs": pf_dirs,
        }
    )

    causal_dict = StyleDictionary(
        body_style_id="S01",
        body_size_pt=10.5,
        styles=[
            DiscoveredStyleSpec(
                style_id="S01",
                semantic_role="body",
                status="confirmed",
                font_size_pt=10.5,
                cjk_family=pal.songti_family,
                latin_family=pal.latin_family,
                font_weight="regular",
            ),
            DiscoveredStyleSpec(
                style_id="S02",
                semantic_role="heading_l1",
                hierarchy_level=1,
                status="confirmed",
                font_size_pt=18.0,
                cjk_family=pal.heiti_family,
                latin_family=pal.latin_sans_family,
                font_weight="bold",
                alignment="center",
            ),
            DiscoveredStyleSpec(
                style_id="S03",
                semantic_role="heading_l2",
                hierarchy_level=2,
                status="confirmed",
                font_size_pt=13.0,
                cjk_family=pal.kaiti_family,
                latin_family=pal.latin_family,
                font_weight="regular",
                alignment="left",
            ),
            DiscoveredStyleSpec(
                style_id="S05",
                semantic_role="code",
                status="confirmed",
                font_size_pt=9.2,
                cjk_family=pal.songti_family,
                mono_family=pal.latin_mono_family,
                font_weight="regular",
                alignment="left",
            ),
            DiscoveredStyleSpec(
                style_id="S99",
                semantic_role="aside",
                status="provisional",
                font_size_pt=8.5,
                cjk_family=pal.kaiti_family,
            ),
        ],
    )
    theme_typ = compile_book_theme_typst(BookHierarchySpec(), pal, tmpl, prog, use_mitex=False, style_dict=causal_dict)
    assert '#show raw: set text(font: (FONT_MONO, ..FONT_BODY))' in theme_typ
    assert "#let BOOK_STYLES = (" in theme_typ

    pir = PageIR(
        page_number=1,
        semantic_role="body",
        layout_mode="flow",
        root_nodes=[
            HeadingNode(id="B1", level=2, text="甲乙丙丁主标", style_ref="S02"),
            HeadingNode(id="B2", level=2, text="戊己庚辛副标", style_ref="S03"),
            ParagraphNode(id="B3", text="这是一段可自由重排的自然中文段落测试文字，绝不使用逐行坐标定位。"),
            CodeBlockNode(id="B4", code="def alpha(x):\n    return x + 1", language="python", style_ref="S05"),
        ],
    )
    compiled_body = compile_page_ir(pir, use_mitex=False)
    assert '#apply-style("S02")' in compiled_body
    assert '#apply-style("S03")' in compiled_body
    assert "#place(" not in compiled_body  # Natural reflowable prose!

    res_pdf = compile_book_typst(theme_typ + "\n" + compiled_body + "\n", pal, tmp_path / "style_causal", ppi=96.0)
    with pdfplumber.open(res_pdf.pdf_path) as pdf:
        chars = pdf.pages[0].chars
        s02_chars = [c for c in chars if c["text"] in "甲乙丙丁"]
        s03_chars = [c for c in chars if c["text"] in "戊己庚辛"]
        code_chars = [c for c in chars if c["text"] in "alpha"]
        assert s02_chars and s03_chars and code_chars

        s02_sz = float(np.median([c["size"] for c in s02_chars]))
        s03_sz = float(np.median([c["size"] for c in s03_chars]))
        assert s02_sz == pytest.approx(18.0, abs=0.8)
        assert s03_sz == pytest.approx(13.0, abs=0.8)
        s02_faces = {c["fontname"].split("+", 1)[-1] for c in s02_chars}
        s03_faces = {c["fontname"].split("+", 1)[-1] for c in s03_chars}
        assert s02_faces != s03_faces, f"Same-role S02 vs S03 must embed distinct faces: {s02_faces} vs {s03_faces}"

        # Raw monospace code MUST embed the resolved FONT_MONO, NOT silent DejaVuSansMono fallback!
        code_faces = {c["fontname"].split("+", 1)[-1] for c in code_chars}
        if "dejavu" not in pal.latin_mono_family.lower():
            assert not any("dejavusansmono" in f.lower() for f in code_faces), (
                f"raw code silently fell back to DejaVuSansMono: {code_faces} (expected {pal.latin_mono_family})"
            )

    audited = audit_style_dictionary_in_pdf(
        causal_dict, res_pdf.pdf_path, used_style_ids={"S01", "S02", "S03", "S05"}, catalog=cat
    )
    assert audited.get("S01").effective_in_pdf is True
    assert audited.get("S02").effective_in_pdf is True
    assert audited.get("S03").effective_in_pdf is True
    assert audited.get("S05").effective_in_pdf is True
    assert audited.get("S99").effective_in_pdf is False
    assert audited.get("S99").ineffective_reason == "not_referenced_on_reconstructed_pages"

    font_audit = verify_pdf_embedded_fonts(
        res_pdf.pdf_path,
        requested_families={"body": pal.songti_family, "heading": pal.heiti_family, "mono": pal.latin_mono_family},
    )
    assert font_audit.missing_glyph_count == 0
    mono_audit = next(r for r in font_audit.role_audits if r.role == "mono")
    assert mono_audit.selection_reason == "embedded_verified"
    assert mono_audit.fallback_glyph_ratio == 0.0


# ---------------------------------------------------------------------------
# 4. Page-Grouped Held-Out Split in Role Font Matcher
# ---------------------------------------------------------------------------


def test_v18_role_font_matcher_uses_page_grouped_held_out_split(tmp_path: Path) -> None:
    """When samples span >= 2 pages, held-out evaluation MUST split by page_number (zero leakage)."""
    cat = discover_multiscript_catalog()
    song_fams = [fe.family for fe in cat.by_category("cjk_songti")[:2]]
    if len(song_fams) < 1:
        pytest.skip("No CJK Songti font installed")
    target_fam = song_fams[0]
    pal = build_typst_palette(
        BookTemplate(
            trim_width_bp=300.0,
            trim_height_bp=80.0,
            margin_inner_bp=10.0,
            margin_outer_bp=10.0,
            margin_top_bp=10.0,
            margin_bottom_bp=10.0,
            body_font_path="",
            latin_font_path="",
            math_font_path="",
            body_size_pt=10.5,
            body_leading_pt=16.0,
            heading_size_pt=14.0,
        )
    )
    samples: list[RoleFontSample] = []
    texts = [
        (1, "L1", "跨页留出字体匹配测试第一页样例"),
        (1, "L2", "跨页留出字体匹配测试第一页次行"),
        (2, "L1", "跨页留出字体匹配测试第二页样例"),
        (3, "L1", "跨页留出字体匹配测试第三页样例"),
    ]
    tfam = cat.typst_name(target_fam)
    for idx, (pno, lid, txt) in enumerate(texts):
        src = (
            f'#set page(width: 240pt, height: 32pt, margin: 4pt)\n'
            f'#set text(font: "{tfam}", size: 10.5pt, lang: "zh")\n'
            f"{txt}\n"
        )
        comp = compile_book_typst(src, pal, tmp_path / f"sample_{idx}", ppi=144.0)
        g = cv2.imread(comp.page_images[0], cv2.IMREAD_GRAYSCALE)
        assert g is not None
        samples.append(
            RoleFontSample(
                page_number=pno,
                line_id=lid,
                text=txt,
                crop_gray=g,
                width_bp=240.0,
                height_bp=32.0,
            )
        )
    cands = [(f, "regular") for f in song_fams]
    spec = match_role_font_with_real_typst(
        "body",
        samples,
        cands,
        font_size_pt=10.5,
        catalog=cat,
        ppi=144.0,
        enable_vlm_tiebreak=False,
        baseline_candidate=(target_fam, "regular"),
    )
    assert spec.split_strategy == "page_grouped"
    assert spec.sample_count == 4


# ---------------------------------------------------------------------------
# 5. Multi-DPI Physical Scale Normalization (96 / 144 / 200 / 300 DPI)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dpi", [96.0, 144.0, 200.0, 300.0])
def test_v18_multi_dpi_figure_classification_and_vector_fidelity_invariance(tmp_path: Path, dpi: float) -> None:
    """Identical physical figures rendered at 96 / 144 / 200 / 300 DPI MUST yield identical
    classifications and fidelity verdicts once pixel kernels & areas are DPI-normalized!"""
    px_per_pt = dpi / 72.0
    scale_pt_per_px = 1.0 / px_per_pt
    w_pt, h_pt = 180.0, 110.0
    w_px, h_px = round(w_pt * px_per_pt), round(h_pt * px_per_pt)

    # A. Crisp bimodal line diagram (boxes + arrows) with a thin ~0.9pt faint diagonal watermark (gray 155)
    diag = np.full((h_px, w_px, 3), 255, dtype=np.uint8)
    stroke_px = max(1, round(1.4 * px_per_pt))
    wm_px = max(1, round(0.8 * px_per_pt))
    cv2.line(diag, (round(10 * px_per_pt), round(95 * px_per_pt)), (round(170 * px_per_pt), round(15 * px_per_pt)), (158, 158, 158), wm_px)
    cv2.rectangle(diag, (round(18 * px_per_pt), round(28 * px_per_pt)), (round(72 * px_per_pt), round(80 * px_per_pt)), (15, 15, 15), stroke_px)
    cv2.rectangle(diag, (round(108 * px_per_pt), round(28 * px_per_pt)), (round(162 * px_per_pt), round(80 * px_per_pt)), (15, 15, 15), stroke_px)
    cv2.line(diag, (round(72 * px_per_pt), round(54 * px_per_pt)), (round(108 * px_per_pt), round(54 * px_per_pt)), (15, 15, 15), stroke_px)

    diag_path = tmp_path / f"diag_{int(dpi)}.png"
    cv2.imwrite(str(diag_path), diag)
    cls_a, m_a = classify_figure_asset(diag_path, run_ocr=False, px_per_pt=px_per_pt)
    assert cls_a == "line_diagram", f"DPI={dpi} misclassified watermarked line diagram as {cls_a} ({m_a})"
    assert is_figure_class_vectorizable(cls_a) is True

    vec_pdf = tmp_path / f"diag_{int(dpi)}.pdf"
    reconstruct_vector_diagram(
        cv2.cvtColor(diag, cv2.COLOR_BGR2GRAY),
        NonTextRegion(region_index=0, kind="vector_diagram", bbox_px=(0.0, 0.0, float(w_px), float(h_px))),
        scale_pt_per_px,
        vec_pdf,
        separate_text=False,
    )
    verdict_a = verify_revectorized_figure(
        diag_path, vec_pdf, figure_id="F1", figure_class=cls_a, check_ocr=False, px_per_pt=px_per_pt
    )
    assert verdict_a.accepted is True, f"DPI={dpi} rejected clean vector diagram: {verdict_a.reason}"
    assert verdict_a.status == "vectorized_verified"

    # B. Solid shaded grayscale illustration (45pt x 45pt smooth gray panels) -> MUST be non-vectorizable at ALL DPIs!
    shaded = np.full((h_px, w_px, 3), 255, dtype=np.uint8)
    cv2.rectangle(shaded, (round(20 * px_per_pt), round(20 * px_per_pt)), (round(85 * px_per_pt), round(85 * px_per_pt)), (135, 135, 135), -1)
    cv2.rectangle(shaded, (round(95 * px_per_pt), round(25 * px_per_pt)), (round(155 * px_per_pt), round(85 * px_per_pt)), (115, 115, 115), -1)
    cv2.rectangle(shaded, (round(20 * px_per_pt), round(20 * px_per_pt)), (round(85 * px_per_pt), round(85 * px_per_pt)), (25, 25, 25), stroke_px)

    shaded_path = tmp_path / f"shaded_{int(dpi)}.png"
    cv2.imwrite(str(shaded_path), shaded)
    cls_b, m_b = classify_figure_asset(shaded_path, run_ocr=False, px_per_pt=px_per_pt)
    assert cls_b in {"grayscale_illustration", "photograph"}, (
        f"DPI={dpi} misclassified shaded illustration as {cls_b} ({m_b})"
    )
    assert is_figure_class_vectorizable(cls_b) is False
    ret_verdict = build_retained_raster_verdict(
        shaded_path, figure_id="F2", figure_class=cls_b, figure_policy="strict-vector", metrics=m_b
    )
    assert ret_verdict.status == "unvectorizable_raster_retained"
    assert ret_verdict.accepted is False
