"""Production integration tests for BookRecon V17 takeover (Tests A, B, C, D, E).

Verifies real production dataflow without mocks for Typst compilation or PDF measurement:
  - Test A: Default production entry takeover (Discovery -> BookDesignSpec -> Template Match
            -> PageIR -> compile_page_ir -> Real Typst Solver -> Physical Char Metrology
            -> Error Attribution -> FeedbackRouter -> Book PDF), including longitudinal TOC loop.
  - Test B: Controlled template parameter causality (body width, leading, TOC row gap,
            anchored y_frac, figure caption gap) measured directly on compiled PDF coordinates.
  - Test C: Real Typst-in-the-loop constraint solver eliminating real PDF overflow.
  - Test D: Geometric perturbation & cross-layout generalization across synthetic books.
  - Test E: Partial failure recovery (unknown/shifted/repeated figure refs, code metacharacters,
            watermarked blank pages, missing figure injection, raster diagram revectorization).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pdfplumber
import pytest

from bookrecon.config import VLMConfig
from bookrecon.design import (
    BookDesignSpec,
    GlobalDesign,
    PageTemplate,
    default_component_library,
)
from bookrecon.discovery import cluster_book_pages, extract_page_layout_features
from bookrecon.evidence.watermarks import mark_watermark_artifact_lines
from bookrecon.harness import hierarchical_vlm as hvlm
from bookrecon.harness.hierarchical_vlm import (
    BookHierarchySpec,
    compile_book_theme_typst,
    run_hierarchical_vlm_harness,
)
from bookrecon.harness.page_plan import Figure, PagePlan, recover_plan_references
from bookrecon.harness.theme_cache import publish_theme, theme_directory
from bookrecon.ir import (
    CodeBlockNode,
    GridGroupNode,
    HeadingNode,
    PageIR,
    ParagraphNode,
    TOCEntryNode,
)
from bookrecon.program import BookProgram, BookSpecV2, GridSpec, LeadingRule, SizeCode, StyleV2
from bookrecon.solver import (
    SolverParameterBounds,
    measure_pdf_overflow_pt,
    solve_page_ir_with_real_typst,
)
from bookrecon.spec.template import BookTemplate
from bookrecon.studio.server import command as studio_command
from bookrecon.typst_engine.compiler import compile_book_typst, mitex_available
from bookrecon.typst_engine.ir_compiler import compile_page_ir
from bookrecon.typst_engine.palette import build_typst_palette
from bookrecon.verification import (
    AttributedError,
    FeedbackRouter,
    attribute_page_errors,
)


def _make_template_and_program(
    pages: list[dict[str, Any]],
    *,
    page_w: float = 440.0,
    page_h: float = 640.0,
    body_size_pt: float = 10.5,
    body_leading_pt: float = 16.0,
) -> tuple[BookProgram, BookTemplate]:
    sz = SizeCode(system="hao", name="五号", size_pt=body_size_pt)
    lr = LeadingRule(name=f"{body_leading_pt:.1f}pt", leading_pt=body_leading_pt)
    spec_v2 = BookSpecV2(
        scale_pt_per_px=72.0 / 144.0,
        estimated_dpi=144.0,
        grid=GridSpec(n_chars=32, m_lines=30, leading_rule=lr),
        styles={"body": StyleV2(role="body", size=sz, leading_rule=lr)},
    )
    prog = BookProgram(
        source_sha256="a" * 64,
        spec=spec_v2,
        content={"pages": pages},
    )
    tmpl = BookTemplate(
        trim_width_bp=page_w,
        trim_height_bp=page_h,
        margin_inner_bp=52.0,
        margin_outer_bp=46.0,
        margin_top_bp=58.0,
        margin_bottom_bp=54.0,
        body_font_path="",
        latin_font_path="",
        math_font_path="",
        body_size_pt=body_size_pt,
        body_leading_pt=body_leading_pt,
        heading_size_pt=14.0,
    )
    return prog, tmpl


def _seed_theme_cache(
    cache_root: Path,
    program: BookProgram,
    tmpl: BookTemplate,
    model: str = "synthetic-v17",
) -> Path:
    """Publish a valid cached theme + font palette so production harness tests need zero external API."""
    seed = cache_root / "_seed"
    seed.mkdir(parents=True, exist_ok=True)
    spec = BookHierarchySpec()
    palette = build_typst_palette(tmpl)
    theme_typ = compile_book_theme_typst(spec, palette, tmpl, program, use_mitex=mitex_available())
    (seed / "book_theme.typ").write_text(theme_typ, encoding="utf-8")
    (seed / "hierarchy_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    from bookrecon.glyphs.font_catalog import InferredFontPalette

    fonts = InferredFontPalette(
        body_cjk_family=palette.songti_family,
        heading_cjk_family=palette.heiti_family,
        secondary_cjk_family=palette.kaiti_family,
    )
    (seed / "font_palette.json").write_text(fonts.model_dump_json(indent=2), encoding="utf-8")
    dest = theme_directory(cache_root, program.source_sha256, model, mitex_available())
    publish_theme(seed, dest, program.source_sha256)
    return cache_root


def _synth_scan_with_glyphs(
    page_w_bp: float,
    page_h_bp: float,
    lines: list[dict[str, Any]],
    *,
    dpi: float = 144.0,
    gray_val: int = 25,
) -> np.ndarray:
    """Render crisp synthetic glyph blocks matching `lines` so physical char_metrology can segment them."""
    w_px = max(120, round(page_w_bp * dpi / 72.0))
    h_px = max(180, round(page_h_bp * dpi / 72.0))
    img = np.full((h_px, w_px), 252, dtype=np.uint8)
    sx = w_px / max(page_w_bp, 1.0)
    sy = h_px / max(page_h_bp, 1.0)
    for ln in lines:
        bb = ln.get("source_bbox_bp")
        txt = str(ln.get("text") or "")
        chars = [c for c in txt if not c.isspace()]
        if not bb or not chars:
            continue
        x0, y0, x1, y1 = (float(v) for v in bb)
        px0, py0 = int(x0 * sx), int(y0 * sy)
        px1, py1 = int(x1 * sx), int(y1 * sy)
        lw_px = max(4, px1 - px0)
        step = lw_px / max(len(chars), 1)
        gw = max(2, int(step * 0.68))
        ink = int(ln.get("_ink_gray", gray_val))
        for ci in range(len(chars)):
            cx0 = px0 + int(ci * step)
            cx1 = min(w_px - 1, cx0 + gw)
            cv2.rectangle(img, (cx0, max(0, py0)), (max(cx0 + 1, cx1), min(h_px - 1, max(py0 + 2, py1))), ink, -1)
    return img


def _make_vector_pdf_figure(path: Path, width_pt: float = 120.0, height_pt: float = 60.0) -> Path:
    """Create a minimal pure-vector PDF asset using Typst (zero raster XObjects)."""
    work = path.parent / f"_figtmp_{path.stem}"
    work.mkdir(parents=True, exist_ok=True)
    doc = (
        f"#set page(width: {width_pt:.1f}pt, height: {height_pt:.1f}pt, margin: 4pt)\n"
        "#rect(width: 100%, height: 100%, stroke: 1pt + black)[#align(center + horizon)[FIG]]\n"
    )
    _, tpl = _make_template_and_program([])
    res = compile_book_typst(doc, build_typst_palette(tpl), work, ppi=72.0)
    import shutil

    shutil.copy2(res.pdf_path, path)
    return path


# ---------------------------------------------------------------------------
# TEST A: Default Production Entry Takeover & Longitudinal TOC Closed Loop
# ---------------------------------------------------------------------------


def test_a_default_production_entry_executes_v17_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Default `hierarchy` production entry must execute Discovery, BookDesignSpec, Template Match,
    PageIR + compile_page_ir, Real Typst Solver, Physical Char Metrology, and FeedbackRouter."""
    fake_books = tmp_path / "books"
    fake_books.mkdir()
    from bookrecon.studio import server as studio_srv

    monkeypatch.setattr(studio_srv, "BOOKS", fake_books)
    monkeypatch.setattr(studio_srv, "library", lambda: [{"name": "demo.pdf", "pages": 10, "size": 1000}])
    cmd = studio_command(
        {"name": "demo.pdf", "mode": "hierarchy", "first": 1, "last": 4, "dpi": 144, "rounds": 2},
        tmp_path / "studio_out",
        ready=True,
    )
    assert "run" in cmd and "--config" in cmd and "--engine" not in cmd

    pw, ph = 440.0, 640.0
    # Page 1: Anchored title page (series top-left, title upper-center, author right below, publisher bottom)
    p1_lines = [
        {"line_id": "L1", "text": "合成系列丛书", "source_bbox_bp": [56.0, 72.0, 140.0, 84.0], "baseline_y_bp": 82.0, "x_bp": 56.0},
        {"line_id": "L2", "text": "多模态版式反演导论", "source_bbox_bp": [110.0, 185.0, 330.0, 208.0], "baseline_y_bp": 205.0, "x_bp": 110.0},
        {"line_id": "L3", "text": "测试作者编著", "source_bbox_bp": [165.0, 232.0, 275.0, 245.0], "baseline_y_bp": 243.0, "x_bp": 165.0},
        {"line_id": "L4", "text": "科学出版机构", "source_bbox_bp": [160.0, 520.0, 280.0, 533.0], "baseline_y_bp": 531.0, "x_bp": 160.0},
    ]
    # Page 2: Blank page polluted ONLY by 3 repeated light-gray watermark OCR lines
    p2_lines = [
        {"line_id": "L1", "text": "合成水印标记", "source_bbox_bp": [120.0, 150.0, 300.0, 175.0], "baseline_y_bp": 170.0, "x_bp": 120.0, "_ink_gray": 195},
        {"line_id": "L2", "text": "合成水印标记", "source_bbox_bp": [120.0, 300.0, 300.0, 325.0], "baseline_y_bp": 320.0, "x_bp": 120.0, "_ink_gray": 195},
        {"line_id": "L3", "text": "合成水印标记", "source_bbox_bp": [120.0, 450.0, 300.0, 475.0], "baseline_y_bp": 470.0, "x_bp": 120.0, "_ink_gray": 195},
    ]
    # Page 3: Structured TOC page (longitudinal closed loop!)
    p3_lines = []
    for i in range(12):
        y = 110.0 + i * 24.0
        p3_lines.append(
            {
                "line_id": f"L{i+1}",
                "text": f"第{i+1}节目录条目测试标题{i+1}",
                "source_bbox_bp": [58.0, y, 360.0, y + 11.0],
                "baseline_y_bp": y + 10.0,
                "x_bp": 58.0,
            }
        )
    # Page 4: Standard body page
    p4_lines = []
    for i in range(14):
        y = 75.0 + i * 18.0
        p4_lines.append(
            {
                "line_id": f"L{i+1}",
                "text": f"这是正文段落第{i+1:02d}行用于验证物理字符测绘与自然流式排版测试内容。",
                "style_id": "body",
                "source_bbox_bp": [52.0, y, 388.0, y + 11.0],
                "baseline_y_bp": y + 10.0,
                "x_bp": 52.0,
            }
        )

    pages = [
        {"page_number": 1, "width_bp": pw, "height_bp": ph, "lines": p1_lines, "nontext_blocks": []},
        {"page_number": 2, "width_bp": pw, "height_bp": ph, "lines": p2_lines, "nontext_blocks": []},
        {"page_number": 3, "width_bp": pw, "height_bp": ph, "lines": p3_lines, "nontext_blocks": []},
        {"page_number": 4, "width_bp": pw, "height_bp": ph, "lines": p4_lines, "nontext_blocks": []},
    ]
    scan_grays = {
        1: _synth_scan_with_glyphs(pw, ph, p1_lines),
        2: _synth_scan_with_glyphs(pw, ph, p2_lines, gray_val=195),
        3: _synth_scan_with_glyphs(pw, ph, p3_lines),
        4: _synth_scan_with_glyphs(pw, ph, p4_lines),
    }
    prog, tmpl = _make_template_and_program(pages, page_w=pw, page_h=ph)
    cache_root = _seed_theme_cache(tmp_path / "cache", prog, tmpl, model="synthetic-v17")

    # Deterministic synthetic VLM replies representing realistic multimodal composition
    toc_rows = "\n".join(
        f'#leader-row(indent: {0 if i % 4 == 0 else 1}em)[第{i+1}节目录条目测试标题{i+1}][{i+1}]'
        for i in range(12)
    )
    body_text = "".join(ln["text"] for ln in p4_lines)
    replies = iter(
        [
            (
                "@@page-type title\n"
                "@@anchored-top\n#noindent[合成系列丛书]\n"
                "@@anchored-upper\n#h1(align: center)[多模态版式反演导论]\n"
                "@@anchored-center\n#center-line[测试作者编著]\n"
                "@@anchored-bottom\n#center-line[科学出版机构]"
            ),
            "@@page-type blank\n@@blank\nintentional blank",
            f"@@page-type toc\n@@heading\n#h1(align: center)[目录]\n@@rich\n{toc_rows}",
            f"@@page-type body\n@@paragraph\n{body_text}",
        ]
    )
    monkeypatch.setattr(hvlm, "call_mllm_vision", lambda *a, **kw: next(replies, "NO DEFECTS"))
    monkeypatch.setattr(hvlm, "vlm_is_configured", lambda cfg: True)

    out_dir = tmp_path / "v17_run"
    res = run_hierarchical_vlm_harness(
        prog,
        tmpl,
        scan_grays,
        out_dir,
        vlm_config=VLMConfig(model="synthetic-v17"),
        max_rounds=1,
        ppi=96.0,
        book_spec_cache=cache_root,
    )

    # Hard architecture takeover assertions — will FAIL if any V17 module is bypassed!
    assert res.engine_version == "17.0"
    assert res.discovery_path and Path(res.discovery_path).is_file()
    assert res.book_design_path and Path(res.book_design_path).is_file()
    assert res.template_assignments_path and Path(res.template_assignments_path).is_file()
    assert res.verification_path and Path(res.verification_path).is_file()
    assert (out_dir / "execution_manifest.json").is_file()
    assert (out_dir / "stage_timings.json").is_file()
    assert (out_dir / "solver_trace.jsonl").is_file()
    assert res.book_attribution is not None
    assert res.pages == 4
    assert res.overflow_pages == 0

    by_page = {t.page_number: t for t in res.page_telemetry}
    for pnum in (1, 2, 3, 4):
        tel = by_page[pnum]
        # Every single page MUST have a non-null template_id and be compiled through PageIR!
        assert tel.template_id is not None and tel.template_id != ""
        assert tel.compiled_via_ir is True
        assert (out_dir / "page_ir" / f"p{pnum:04d}.json").is_file()

    # Verify Page 1 (anchored title) used REAL scan y_frac positioning (NOT equal #v(1fr)!)
    p1_ir = json.loads((out_dir / "page_ir" / "p0001.json").read_text(encoding="utf-8"))
    assert p1_ir["layout_mode"] == "anchored"
    y_fracs = [n["y_frac"] for n in p1_ir["root_nodes"] if n["type"] == "anchored_group"]
    assert all(y is not None for y in y_fracs)
    # Author (index 2) sits much closer to Title (index 1) than to Publisher (index 3)!
    assert (y_fracs[2] - y_fracs[1]) < 0.45 * (y_fracs[3] - y_fracs[2])

    # Verify Page 2 (watermarked blank page) is NOT misclassified as content_loss!
    p2_tel = by_page[2]
    assert p2_tel.is_blank_page is True
    assert p2_tel.layout_mode == "blank"
    assert p2_tel.cjk_recall == 1.0
    assert not any(e["error_type"] == "content_loss" for e in p2_tel.attributed_errors)

    # Verify Page 3 (longitudinal TOC closed loop): structured TOCEntryNode + real Typst solver ran!
    p3_ir = json.loads((out_dir / "page_ir" / "p0003.json").read_text(encoding="utf-8"))
    toc_nodes = [n for n in p3_ir["root_nodes"] if n["type"] == "toc_entry"]
    assert len(toc_nodes) == 12
    assert by_page[3].solver_evaluations >= 1

    # Verify Page 4 (body) used REAL physical character metrology (not purely estimated_from_line_box!)
    p4_cpos = by_page[4].layout.char_pos if by_page[4].layout else None
    assert p4_cpos is not None
    assert p4_cpos.measured_chars > 0
    assert p4_cpos.source_char_position_kind in ("measured", "mixed")


# ---------------------------------------------------------------------------
# TEST B: Controlled Parameter Causality on Final Compiled PDF
# ---------------------------------------------------------------------------


def test_b_template_parameters_causally_alter_compiled_pdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Modifying PageTemplate parameters (width, leading, TOC row gap, anchor y_frac, caption gap)
    through the REAL production harness MUST produce measurable geometric changes in `book.pdf`."""
    pw, ph = 440.0, 640.0
    fig_dir = tmp_path / "src_assets"
    fig_dir.mkdir()
    fig_pdf = _make_vector_pdf_figure(fig_dir / "fig-p0004-00.pdf", width_pt=120.0, height_pt=60.0)

    body_text = "这是一段用于验证模板参数因果性的连续中文测试正文。" * 16
    p1_lines = [{"line_id": "L1", "text": body_text[:30], "source_bbox_bp": [52.0, 70.0, 388.0, 82.0], "baseline_y_bp": 80.0, "x_bp": 52.0}]
    p2_lines = [{"line_id": f"L{i+1}", "text": f"条目{i+1}", "source_bbox_bp": [52.0, 80.0 + i * 20.0, 380.0, 92.0 + i * 20.0], "baseline_y_bp": 90.0 + i * 20.0, "x_bp": 52.0} for i in range(8)]
    p3_lines = [
        {"line_id": "L1", "text": "主标题测试", "source_bbox_bp": [120.0, 150.0, 320.0, 172.0], "baseline_y_bp": 170.0, "x_bp": 120.0},
        {"line_id": "L2", "text": "出版信息测试", "source_bbox_bp": [140.0, 520.0, 300.0, 535.0], "baseline_y_bp": 533.0, "x_bp": 140.0},
    ]
    p4_lines = [{"line_id": "L1", "text": "图1 测试插图说明", "source_bbox_bp": [160.0, 180.0, 280.0, 192.0], "baseline_y_bp": 190.0, "x_bp": 160.0}]

    pages = [
        {"page_number": 1, "width_bp": pw, "height_bp": ph, "lines": p1_lines, "nontext_blocks": []},
        {"page_number": 2, "width_bp": pw, "height_bp": ph, "lines": p2_lines, "nontext_blocks": []},
        {"page_number": 3, "width_bp": pw, "height_bp": ph, "lines": p3_lines, "nontext_blocks": []},
        {
            "page_number": 4,
            "width_bp": pw,
            "height_bp": ph,
            "lines": p4_lines,
            "nontext_blocks": [
                {
                    "kind": "vector_diagram",
                    "bbox_bp": [160.0, 80.0, 280.0, 140.0],
                    "asset_path": str(fig_pdf),
                    "caption": "图1 测试插图说明",
                }
            ],
        },
    ]
    scans = {
        1: _synth_scan_with_glyphs(pw, ph, p1_lines),
        2: _synth_scan_with_glyphs(pw, ph, p2_lines),
        3: _synth_scan_with_glyphs(pw, ph, p3_lines),
        4: _synth_scan_with_glyphs(pw, ph, p4_lines),
    }
    prog, tmpl = _make_template_and_program(pages, page_w=pw, page_h=ph)
    cache_root = _seed_theme_cache(tmp_path / "cache", prog, tmpl, model="causal-v17")
    monkeypatch.setattr(hvlm, "vlm_is_configured", lambda cfg: True)

    toc_rows = "\n".join(f"#leader-row(indent: 0em)[条目{i+1}][{i+1}]" for i in range(8))

    def _run_with_design(run_name: str, design: BookDesignSpec) -> Path:
        replies = iter(
            [
                f"@@page-type body\n@@paragraph\n{body_text}",
                f"@@page-type toc\n@@rich\n{toc_rows}",
                "@@page-type title\n@@anchored-upper\n#h1(align: center)[主标题测试]\n@@anchored-bottom\n#center-line[出版信息测试]",
                "@@page-type body\n@@figure F1",
            ]
        )
        monkeypatch.setattr(hvlm, "call_mllm_vision", lambda *a, **kw: next(replies, "NO DEFECTS"))
        out = tmp_path / run_name
        (out / "assets").mkdir(parents=True, exist_ok=True)
        import shutil

        shutil.copy2(fig_pdf, out / "assets" / fig_pdf.name)
        res = run_hierarchical_vlm_harness(
            prog,
            tmpl,
            scans,
            out,
            vlm_config=VLMConfig(model="causal-v17"),
            max_rounds=1,
            ppi=96.0,
            book_spec_cache=cache_root,
            book_design_spec=design,
        )
        return Path(res.book_pdf_path)

    def _make_design(
        *,
        body_width_delta: float,
        body_leading_scale: float,
        toc_gap: float,
        title_y_frac: float,
        cap_gap: float,
    ) -> BookDesignSpec:
        return BookDesignSpec(
            source_sha256=prog.source_sha256,
            global_design=GlobalDesign(trim_width_pt=pw, trim_height_pt=ph),
            components=default_component_library(),
            templates={
                "T_body": PageTemplate(
                    template_id="T_body",
                    semantic_role="body",
                    layout_mode="flow",
                    body_width_delta_pt=body_width_delta,
                    leading_scale=body_leading_scale,
                    figure_caption_gap_pt=cap_gap,
                ),
                "T_toc": PageTemplate(
                    template_id="T_toc",
                    semantic_role="toc",
                    layout_mode="grid",
                    toc_row_gap_pt=toc_gap,
                ),
                "T_title": PageTemplate(
                    template_id="T_title",
                    semantic_role="title_or_frontmatter",
                    layout_mode="anchored",
                    anchored_zones={"upper_center": title_y_frac, "bottom": 0.85},
                ),
            },
        )

    # For anchored y_frac causality, clear source_page lines on page 3 so template.anchored_zones drives placement
    pages_no_p3_src = [dict(p) for p in pages]
    pages_no_p3_src[2] = {**pages[2], "lines": []}
    prog.content["pages"] = pages_no_p3_src

    pdf_a = _run_with_design(
        "run_a",
        _make_design(body_width_delta=-20.0, body_leading_scale=0.90, toc_gap=1.0, title_y_frac=0.14, cap_gap=2.0),
    )
    pdf_b = _run_with_design(
        "run_b",
        _make_design(body_width_delta=+24.0, body_leading_scale=1.18, toc_gap=12.0, title_y_frac=0.44, cap_gap=24.0),
    )

    with pdfplumber.open(str(pdf_a)) as pa, pdfplumber.open(str(pdf_b)) as pb:
        # 1 & 2. Body width & leading causality on page 1
        lines_a1 = pa.pages[0].extract_text_lines()
        lines_b1 = pb.pages[0].extract_text_lines()
        width_a = max(ln["x1"] - ln["x0"] for ln in lines_a1)
        width_b = max(ln["x1"] - ln["x0"] for ln in lines_b1)
        assert width_b > width_a + 25.0, f"Expected wider body frame: {width_b} vs {width_a}"
        pitch_a = lines_a1[2]["top"] - lines_a1[1]["top"]
        pitch_b = lines_b1[2]["top"] - lines_b1[1]["top"]
        assert pitch_b > pitch_a + 1.2, f"Expected larger body pitch: {pitch_b} vs {pitch_a}"

        # 3. TOC row gap causality on page 2
        lines_a2 = pa.pages[1].extract_text_lines()
        lines_b2 = pb.pages[1].extract_text_lines()
        span_a2 = lines_a2[-1]["top"] - lines_a2[0]["top"]
        span_b2 = lines_b2[-1]["top"] - lines_b2[0]["top"]
        assert span_b2 > span_a2 + 30.0, f"Expected taller TOC span: {span_b2} vs {span_a2}"

        # 4. Anchored y_frac causality on page 3
        lines_a3 = pa.pages[2].extract_text_lines()
        lines_b3 = pb.pages[2].extract_text_lines()
        assert lines_b3[0]["top"] > lines_a3[0]["top"] + 80.0, (
            f"Expected title shifted downward: {lines_b3[0]['top']} vs {lines_a3[0]['top']}"
        )

        # 5. Figure caption gap causality on page 4
        cap_a = next(ln for ln in pa.pages[3].extract_text_lines() if "测试插图" in ln["text"])["top"]
        cap_b = next(ln for ln in pb.pages[3].extract_text_lines() if "测试插图" in ln["text"])["top"]
        assert cap_b > cap_a + 14.0, f"Expected caption pushed lower: {cap_b} vs {cap_a}"


# ---------------------------------------------------------------------------
# TEST C: Real Typst-in-the-Loop Constraint Solver (Zero Mock Eval!)
# ---------------------------------------------------------------------------


def test_c_real_typst_solver_eliminates_overflow_and_reduces_error(tmp_path: Path) -> None:
    """Real Typst solver must resolve a real 2-page PDF overflow down to 1 page without shrinking fonts."""
    pw, ph = 400.0, 520.0
    m_l, m_r, m_top, m_bot = 48.0, 48.0, 48.0, 48.0
    prog, tmpl = _make_template_and_program(
        [{"page_number": 1, "width_bp": pw, "height_bp": ph, "lines": []}],
        page_w=pw,
        page_h=ph,
        body_size_pt=10.5,
        body_leading_pt=17.5,
    )
    palette = build_typst_palette(tmpl)
    theme_typ = compile_book_theme_typst(BookHierarchySpec(), palette, tmpl, prog, use_mitex=False)

    # Construct 29 TOC rows that genuinely overflow onto page 2 by ~2-3 rows at scale=1.0
    entries = [
        TOCEntryNode(id=f"T{i}", title=f"第{i}章 真实Typst约束求解测试章节标题", page_label=str(i * 3), level=1, row_gap_pt=6.0)
        for i in range(1, 30)
    ]
    page_ir = PageIR(page_number=1, template_id="T_toc", semantic_role="toc", layout_mode="grid", root_nodes=entries)

    # The physical line box varies with the installed face. Use a short
    # calibration strip to give the untouched baseline room for 27 rows.
    strip = page_ir.model_copy(update={"root_nodes": entries[:5]})
    strip_doc = (
        theme_typ
        + f"\n#set page(width: {pw}pt, height: {ph}pt, margin: (left: {m_l}pt, right: {m_r}pt, top: {m_top}pt, bottom: {m_bot}pt))\n"
        + compile_page_ir(strip, use_mitex=False)
    )
    calibration = compile_book_typst(strip_doc, palette, tmp_path / "row_probe", ppi=72.0)
    with pdfplumber.open(calibration.pdf_path) as measured:
        rows = measured.pages[0].extract_text_lines()
    assert len(rows) == 5
    pitch = (rows[-1]["top"] - rows[0]["top"]) / (len(rows) - 1)
    ph = m_top + m_bot + 27 * pitch

    # Confirm baseline genuinely overflows in real Typst BEFORE solver!
    base_body = compile_page_ir(page_ir, use_mitex=False)
    base_doc = (
        theme_typ
        + f"\n#set page(width: {pw}pt, height: {ph}pt, margin: (left: {m_l}pt, right: {m_r}pt, top: {m_top}pt, bottom: {m_bot}pt))\n"
        + base_body
    )
    base_res = compile_book_typst(base_doc, palette, tmp_path / "base_chk", ppi=72.0)
    assert base_res.page_count >= 2, "Synthetic problem must overflow at baseline before solving"
    base_ov = measure_pdf_overflow_pt(base_res.pdf_path, margin_top_pt=m_top, margin_bottom_pt=m_bot)
    assert base_ov.overflow_pt > 0.0

    # Run REAL Typst-in-the-loop solver!
    outcome = solve_page_ir_with_real_typst(
        page_ir,
        theme_typ=theme_typ,
        palette=palette,
        work_dir=tmp_path / "solve_work",
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        m_top=m_top,
        m_bot=m_bot,
        bounds=SolverParameterBounds(leading_scale=(0.84, 1.08), block_gap_scale=(0.45, 1.25)),
        base_leading_pt=9.1,
        body_linebox_pt=8.4,
        use_mitex=False,
        ppi=72.0,
        max_evals=8,
    )
    assert outcome.evaluations >= 1
    assert outcome.winning_compile_res is not None
    assert outcome.winning_compile_res.page_count == 1
    assert outcome.winning_overflow is not None and outcome.winning_overflow.overflow_pt == 0.0
    assert outcome.winning_compile_res.total_image_xobjects == 0
    assert "#set text(size:" not in outcome.winning_setup  # Font size strictly locked!
    # Verify zero content deletion in solved PDF
    with pdfplumber.open(outcome.winning_compile_res.pdf_path) as pdf:
        txt = pdf.pages[0].extract_text() or ""
    assert all(txt.count(f"第{i}章") == 1 for i in range(1, 30))


# ---------------------------------------------------------------------------
# TEST D: Geometric Perturbation & Generalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pw", "ph", "font_pt", "lead_pt", "cols", "text_sample"),
    [
        (380.0, 540.0, 9.5, 14.5, 1, "紧凑开本中文正文与English混合排版测试内容。"),
        (520.0, 740.0, 11.0, 17.0, 2, "Wide academic format with mixed 中文术语 and technical terms."),
        (612.0, 792.0, 10.5, 15.5, 1, "Standard Letter English technical prose with inline numbers 2026 and metrics 98.5%."),
    ],
)
def test_d_geometric_perturbation_and_generalization(
    tmp_path: Path,
    pw: float,
    ph: float,
    font_pt: float,
    lead_pt: float,
    cols: int,
    text_sample: str,
) -> None:
    """Pipeline primitives (discovery, PageIR, IR compiler, real Typst) generalize across arbitrary geometry & scripts."""
    prog, tmpl = _make_template_and_program(
        [{"page_number": 1, "width_bp": pw, "height_bp": ph, "lines": []}],
        page_w=pw,
        page_h=ph,
        body_size_pt=font_pt,
        body_leading_pt=lead_pt,
    )
    palette = build_typst_palette(tmpl)
    theme_typ = compile_book_theme_typst(BookHierarchySpec(), palette, tmpl, prog, use_mitex=False)

    children = [
        HeadingNode(id="H1", level=2, text="Section Overview"),
        ParagraphNode(id="P1", text=text_sample * 4),
        CodeBlockNode(id="C1", code="def solve(x):\n    return x * 2  # keep indent & $special #chars"),
    ]
    root = [GridGroupNode(id="G1", columns=cols, children=children)] if cols > 1 else children
    pir = PageIR(page_number=1, template_id="T_gen", layout_mode="grid" if cols > 1 else "flow", root_nodes=root)
    compiled_body = compile_page_ir(pir, use_mitex=False)
    doc = (
        theme_typ
        + f"\n#set page(width: {pw:.1f}pt, height: {ph:.1f}pt, margin: 46pt)\n"
        + compiled_body
    )
    res = compile_book_typst(doc, palette, tmp_path / f"gen_{int(pw)}_{cols}", ppi=72.0)
    assert res.page_count >= 1
    assert res.total_image_xobjects == 0
    with pdfplumber.open(res.pdf_path) as pdf:
        extracted = "\n".join(p.extract_text() or "" for p in pdf.pages)
    assert "def solve(x):" in extracted

    # Discovery also handles varied aspect ratios without crashing
    f1 = extract_page_layout_features(
        _synth_scan_with_glyphs(pw, ph, [{"text": text_sample[:20], "source_bbox_bp": [46.0, 70.0, pw - 46.0, 82.0]}]),
        page_number=1,
        width_bp=pw,
        height_bp=ph,
    )
    disc = cluster_book_pages([f1])
    assert disc.pages_analyzed == 1 and len(disc.clusters) == 1


# ---------------------------------------------------------------------------
# TEST E: Partial Failure Recovery & Executable FeedbackRouter
# ---------------------------------------------------------------------------


def test_e_partial_failure_recovery_and_feedback_router(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify local ref recovery, code metacharacters, watermark blank pages, missing figure injection,
    and raster line-art revectorization via FeedbackRouter — preserving semantic content."""
    pw, ph = 440.0, 640.0
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    f1_pdf = _make_vector_pdf_figure(asset_dir / "fig-p0001-00.pdf", 120.0, 55.0)
    f2_pdf = _make_vector_pdf_figure(asset_dir / "fig-p0001-01.pdf", 120.0, 55.0)

    # 1. Shifted / unknown / repeated figure references + unknown region ref -> locally repaired!
    figs = {
        "F1": Figure(path=f"assets/{f1_pdf.name}", box=(60.0, 120.0, 180.0, 175.0), caption="图A"),
        "F2": Figure(path=f"assets/{f2_pdf.name}", box=(200.0, 120.0, 320.0, 175.0), caption="图B"),
    }
    bad_plan = PagePlan.compose(
        (
            "@@paragraph R99\n完整有效正文段落必须保留。\n"
            "@@figure F0\n"
            "@@figure F0\n"
            "@@figure F9\n"
            "@@code\n<%@ page language=\"java\" %>\n  int x = 1; // #set $math$ `tick`"
        ),
        figs,
        regions={},
    )
    repaired, notes = recover_plan_references(bad_plan)
    assert notes
    compiled_repaired = repaired.compile()
    assert "完整有效正文段落必须保留" in compiled_repaired
    assert f1_pdf.name in compiled_repaired and f2_pdf.name in compiled_repaired

    # 2. Watermark detection marks light-gray repeated stamps without touching dark body print
    wm_pages = [
        {
            "page_number": 4,
            "width_bp": pw,
            "height_bp": ph,
            "lines": [
                {"text": "样张水印测试", "source_bbox_bp": [100.0, 150.0, 300.0, 175.0], "_ink_gray": 195},
                {"text": "样张水印测试", "source_bbox_bp": [100.0, 320.0, 300.0, 345.0], "_ink_gray": 195},
                {"text": "样张水印测试", "source_bbox_bp": [100.0, 490.0, 300.0, 515.0], "_ink_gray": 195},
            ],
        }
    ]
    wm_scans = {4: _synth_scan_with_glyphs(pw, ph, wm_pages[0]["lines"], gray_val=195)}
    marked = mark_watermark_artifact_lines(wm_pages, wm_scans)
    assert marked.get(4) == 3
    assert all(ln.get("is_watermark_artifact") for ln in wm_pages[0]["lines"])

    # 3. FeedbackRouter: missing figure injection + raster diagram revectorization using REAL Typst!
    # Create a crisp bimodal line-art PNG diagram (vectorizable -> should convert to pure-vector PDF with 0 xobjects!)
    diag_png = asset_dir / "photo-p0005-00.png"
    diag_img = np.full((180, 320, 3), 255, dtype=np.uint8)
    cv2.rectangle(diag_img, (25, 25), (140, 155), (15, 15, 15), 3)
    cv2.rectangle(diag_img, (185, 25), (295, 155), (15, 15, 15), 3)
    cv2.line(diag_img, (140, 90), (185, 90), (15, 15, 15), 3)
    cv2.imwrite(str(diag_png), diag_img)

    p_work = tmp_path / "work_p5"
    (p_work / "assets").mkdir(parents=True, exist_ok=True)
    import shutil

    shutil.copy2(diag_png, p_work / "assets" / diag_png.name)

    prog, tmpl = _make_template_and_program(
        [{"page_number": 5, "width_bp": pw, "height_bp": ph, "lines": []}], page_w=pw, page_h=ph
    )
    palette = build_typst_palette(tmpl)
    theme_typ = compile_book_theme_typst(BookHierarchySpec(), palette, tmpl, prog, use_mitex=False)

    # Start with a PageIR that DROPPED the figure (figure_missing!)
    ir_no_fig = PageIR(
        page_number=5,
        template_id="T01",
        root_nodes=[ParagraphNode(id="P1", text="图表说明正文段落。")],
    )
    p5_figs = {
        "F1": Figure(path=f"assets/{diag_png.name}", box=(100.0, 180.0, 320.0, 290.0), caption="示意图")
    }
    p5_state: dict[str, Any] = {
        "pnum": 5,
        "pw": pw,
        "ph": ph,
        "p_work": p_work,
        "page_ir": ir_no_fig,
        "figures": p5_figs,
        "expected_figs": [f"assets/{diag_png.name}"],
        "best_tel": {"page_number": 5, "figure_recall": 0.0, "image_xobjects": 0},
    }

    def _real_recompile(st: dict[str, Any], new_ir: PageIR) -> tuple[bool, Any]:
        body = compile_page_ir(new_ir, figures=st["figures"], use_mitex=False)
        doc = theme_typ + f"\n#set page(width: {pw}pt, height: {ph}pt, margin: 48pt)\n" + body
        cres = compile_book_typst(doc, palette, st["p_work"], ppi=72.0)
        st["page_ir"] = new_ir
        has_fig = any(f.path in body for f in st["figures"].values())
        st["best_tel"] = {
            "page_number": 5,
            "figure_recall": 1.0 if has_fig else 0.0,
            "image_xobjects": cres.total_image_xobjects,
            "page_count": cres.page_count,
        }
        return True, st["best_tel"]

    router = FeedbackRouter(max_attempts_per_key=2)

    # Step 3a: Route `figure_missing` -> FeedbackRouter injects F1 and compiles!
    err_missing = attribute_page_errors(
        {"page_number": 5, "compiled": True, "figure_recall": 0.0, "missing_figures": [f"assets/{diag_png.name}"]}
    )
    recs_miss = router.route_page_errors(err_missing, page_state=p5_state, recompile_ir_fn=_real_recompile)
    assert any(r.route == "figure_asset_recovery" and r.accepted for r in recs_miss)
    assert p5_state["best_tel"]["figure_recall"] == 1.0
    # Now the raster PNG is embedded, so image_xobjects == 1!
    assert p5_state["best_tel"]["image_xobjects"] >= 1

    # Step 3b: Route `raster_xobject_leak` -> FeedbackRouter revectorizes PNG to pure-vector PDF & drops xobjects to 0!
    err_raster = [
        AttributedError(
            scope="page",
            target="page:5",
            error_type="raster_xobject_leak",
            confidence=1.0,
            route="asset_reextraction",
            evidence={"image_xobjects": p5_state["best_tel"]["image_xobjects"]},
        )
    ]
    recs_ras = router.route_page_errors(
        err_raster, page_state=p5_state, recompile_ir_fn=_real_recompile, asset_dir=asset_dir
    )
    assert any(r.route == "asset_reextraction" and r.accepted for r in recs_ras)
    assert p5_state["best_tel"]["image_xobjects"] == 0
    assert p5_state["figures"]["F1"].path.endswith(".pdf")


def test_live_vlm_root_cause_regressions() -> None:
    """Synthetic regression guards for general physical bugs uncovered during real VLM E2E testing."""
    from bookrecon.harness.hierarchical_vlm import _book_default_page_geometry
    from bookrecon.harness.page_plan import PagePlan
    from bookrecon.ir.adapters import page_plan_to_ir
    from bookrecon.solver.constraints import check_hard_constraints
    from bookrecon.verification.char_metrology import CharErrorSignature
    from bookrecon.verification.error_attribution import attribute_book_errors

    # 1. Physical census margins must NOT be overwritten by a divergent n_chars * font_size estimate
    prog, tmpl = _make_template_and_program(
        [{"page_number": 1, "width_bp": 560.0, "height_bp": 755.0, "lines": []}],
        page_w=560.0,
        page_h=755.0,
    )
    # Census measured 78pt inner / 53pt outer (body_w = 429pt), while n_chars=36*10.5=378pt diverges by > 9%
    pg = _book_default_page_geometry(
        tmpl,
        {"margin_inner_frac": 78.0 / 560.0, "margin_outer_frac": 53.0 / 560.0, "margin_top_frac": 0.1, "margin_bottom_frac": 0.11},
        prog,
    )
    assert abs(pg.margin_inner_pt - 78.0) < 1.5
    assert abs(pg.margin_outer_pt - 53.0) < 1.5

    # 2. Anchored geometry vertical clustering: duplicate overlay string near top must NOT drag bottom zone up
    plan_title = PagePlan.compose(
        "@@page-type title\n"
        "@@anchored-top\n#noindent[合成丛书名]\n"
        "@@anchored-upper\n#h1(align: center)[合成书籍主标题]\n"
        "@@anchored-bottom\n#center-line[合成出版机构]\n#center-line[合成城市]",
        figures={},
        regions={},
    )
    src_title = {
        "width_bp": 560.0,
        "height_bp": 755.0,
        "lines": [
            {"line_id": "L1", "text": "合成丛书名", "source_bbox_bp": [78.0, 85.0, 160.0, 98.0]},
            {"line_id": "L2", "text": "合成出版机构", "source_bbox_bp": [210.0, 125.0, 350.0, 200.0]},  # diagonal overlay!
            {"line_id": "L3", "text": "合成书籍主标题", "source_bbox_bp": [140.0, 210.0, 420.0, 236.0]},
            {"line_id": "L4", "text": "合成出版机构", "source_bbox_bp": [220.0, 625.0, 340.0, 639.0]},
            {"line_id": "L5", "text": "合成城市", "source_bbox_bp": [260.0, 645.0, 300.0, 657.0]},
        ],
    }
    ir_title = page_plan_to_ir(
        plan_title,
        page_number=1,
        source_page=src_title,
        margin_left_pt=78.0,
        margin_right_pt=53.0,
        margin_top_pt=75.0,
        margin_bottom_pt=85.0,
    )
    bottom_nodes = [n for n in ir_title.root_nodes if getattr(n, "zone", None) == "bottom"]
    assert bottom_nodes and bottom_nodes[0].y_frac is not None and bottom_nodes[0].y_frac > 0.75

    # 3. Solver hard constraint allows non-increasing baseline raster count, rejects NEW raster leaks
    g_ok = check_hard_constraints(
        cjk_recall=0.99, baseline_cjk_recall=0.99, figure_recall=1.0, baseline_figure_recall=1.0,
        image_xobjects=2, baseline_image_xobjects=2,
    )
    assert g_ok.allowed
    g_bad = check_hard_constraints(
        cjk_recall=0.99, baseline_cjk_recall=0.99, figure_recall=1.0, baseline_figure_recall=1.0,
        image_xobjects=3, baseline_image_xobjects=2,
    )
    assert not g_bad.allowed

    # 4. Book margin attribution uses signed uniform_dx_pt (opposite signs must not trigger false book shift)
    rep_mixed = attribute_book_errors(
        [{"page_number": 1, "compiled": True, "layout": {}}, {"page_number": 2, "compiled": True, "layout": {}}],
        char_signatures_by_page={
            1: CharErrorSignature(sample_count=40, uniform_dx_pt=+12.0),
            2: CharErrorSignature(sample_count=40, uniform_dx_pt=-12.0),
        },
    )
    assert not any(e.error_type == "systematic_book_margin_shift" for e in rep_mixed.book_errors)

    # 5. TOC heading-to-entries drop gap is measured from scan and emitted by compile_page_ir
    toc_plan = PagePlan.compose(
        "@@page-type toc\n@@heading\n#h1(align: center)[目录]\n@@rich\n"
        + "\n".join(f"#leader-row(indent: 0em)[第{i}节合成条目][{i}]" for i in range(1, 6)),
        figures={},
        regions={},
    )
    toc_src = {
        "width_bp": 560.0,
        "height_bp": 755.0,
        "lines": [{"line_id": "L0", "text": "目录", "source_bbox_bp": [250.0, 90.0, 310.0, 112.0]}]
        + [
            {"line_id": f"L{i}", "text": f"第{i}节合成条目 {i}", "source_bbox_bp": [78.0, 210.0 + (i - 1) * 16.0, 480.0, 221.0 + (i - 1) * 16.0]}
            for i in range(1, 6)
        ],
    }
    toc_ir = page_plan_to_ir(toc_plan, page_number=5, source_page=toc_src, margin_top_pt=75.0, margin_bottom_pt=85.0)
    compiled_toc = compile_page_ir(toc_ir, use_mitex=False)
    assert "#v(" in compiled_toc


@pytest.mark.parametrize("kept", [1, 3])
def test_omission_crops_reach_composition_and_patch(tmp_path, monkeypatch, kept):
    """Simulate an incomplete first reply. Exercise the real Typst and final PDF checks."""
    texts = ["春风吹过山谷", "海面泛起浪花", "夜空星辰闪烁", "远处灯光明亮"]
    lines = [
        {"line_id": f"L{i}", "text": text, "style_id": "body", "x_bp": 52,
             "source_bbox_bp": [52, 100 + i*20, 128, 111 + i*20], "baseline_y_bp": 110 + i*20}
        for i, text in enumerate(texts)
    ]
    pg = {"page_number": 1, "width_bp": 440, "height_bp": 640, "lines": lines, "nontext_blocks": []}
    scan = _synth_scan_with_glyphs(440, 640, lines)
    program, template = _make_template_and_program([pg], page_w=440, page_h=640)
    cache = _seed_theme_cache(tmp_path / "cache", program, template)
    calls = []

    def reply(prompt, images, *args, **kwargs):
        calls.append((prompt, images))
        if len(calls) == 1:
            return "@@paragraph\n" + "".join(texts[:kept])
        if len(calls) == 2:
            return ("@@paragraph\n" if kept == 1 else "@@B1 paragraph\n") + "".join(texts)
        return "NO DEFECTS"

    monkeypatch.setattr(hvlm, "call_mllm_vision", reply)
    monkeypatch.setattr(hvlm, "vlm_is_configured", lambda cfg: True)
    out = tmp_path / "run"
    result = run_hierarchical_vlm_harness(
        program, template, {1: scan}, out, vlm_config=VLMConfig(model="synthetic-v17"),
        max_rounds=2, ppi=96, book_spec_cache=cache,
    )
    trace = [json.loads(row) for row in (out / "trace.jsonl").read_text().splitlines()]
    event, = [row for row in trace if row["stage"] == "omission_crops"]
    band, = event["bands"]
    assert band["line_ids"] == [ln["line_id"] for ln in lines[kept:]]
    assert any(row["stage"] == "fresh_composition" for row in trace) == (kept == 1)
    prompt, imgs = calls[1]
    assert "suspected omissions" in prompt and len(imgs) == 2
    y0, y1 = band["y_bp"]
    assert np.array_equal(imgs[-1], scan[int(2*y0):int(2*y1)])
    tel, = result.page_telemetry
    assert tel.compiled_via_ir
    assert tel.cjk_recall == 1 and not tel.missing_lines
    with pdfplumber.open(out / "book.pdf") as pdf:
        page, = pdf.pages
        restored = "".join(c["text"] for c in page.chars)
        assert all(restored.count(t) == 1 for t in texts)


def test_missing_independent_caption_in_merged_row(tmp_path, monkeypatch):
    """Repair a masked omission without treating the entire merged row as missing."""
    body = "雨后的山林清新明亮远处的河水缓缓流过山谷"
    caption = "树木年轮"
    lines = [{"line_id": "L1", "text": body+caption, "style_id": "body",
              "source_bbox_bp": [45, 112, 380, 122], "baseline_y_bp": 121, "x_bp": 45}]
    raw = [{"id": "T1", "text": body, "bbox_bp": [45, 112, 290, 122], "confidence": 1},
           {"id": "T2", "text": caption, "bbox_bp": [332, 112, 380, 122], "confidence": 1}]
    page = {"page_number": 1, "width_bp": 440, "height_bp": 640, "lines": lines, "source_fragments": raw,
            "nontext_blocks": []}
    program, template = _make_template_and_program([page], page_w=440, page_h=640)
    cache = _seed_theme_cache(tmp_path / "cache", program, template)
    layout = [{"role": label, "label": label, "bbox_bp": frag["bbox_bp"], "score": 0.98}
              for label, frag in zip(["text", "caption"], raw, strict=True)]
    monkeypatch.setattr(hvlm, "run_doclayout_bp", lambda *a, **k: layout)
    monkeypatch.setattr(hvlm, "vlm_is_configured", lambda cfg: True)
    calls = []

    def reply(prompt, images, *args, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            return "@@paragraph\n{{T1}}"
        if len(calls) == 2:
            return "@@B1 columns\n{{T1}}\n||\n{{T2}}"
        return "NO DEFECTS"

    monkeypatch.setattr(hvlm, "call_mllm_vision", reply)
    out = tmp_path / "out"
    result = run_hierarchical_vlm_harness(
        program, template, {1: _synth_scan_with_glyphs(440, 640, lines)}, out,
        vlm_config=VLMConfig(model="synthetic-v17"), max_rounds=2, ppi=96, book_spec_cache=cache,
    )
    assert "T2 caption" in calls[0] and "missing:T2" in calls[1]
    events = [json.loads(row) for row in (out / "trace.jsonl").read_text().splitlines()]
    first = next(e for e in events if e["stage"] == "page_verified")
    event, = [e for e in events if e["stage"] == "omission_crops"]
    band, = event["bands"]
    assert band["fragment_ids"] == ["T2"] and not band["line_ids"]
    assert first["missing_line_count"] == 0 and first["fragment_issues"] == ["missing:T2"]
    tel, = result.page_telemetry
    assert tel.compiled_via_ir and not tel.fragment_issues
    evidence = json.loads((out / "source-p0001.json").read_text())
    assert [r["state"] for r in evidence["coverage"]] == ["observed", "observed"]
    with pdfplumber.open(out / "book.pdf") as pdf:
        pg, = pdf.pages
        assert "".join(c["text"] for c in pg.chars) == body+caption
