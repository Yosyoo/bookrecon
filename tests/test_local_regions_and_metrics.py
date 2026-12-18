"""Synthetic unit and real Typst compilation tests for local text regions,
top-heading soft hints, borderless kv blocks, and character-level position metrics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pdfplumber
import pytest
import typst

from bookrecon.bench.layout import (
    LayoutIR,
    align_source_and_render_chars,
    compare_layout,
    measure_layout,
)
from bookrecon.harness.hierarchical_vlm import (
    BookHierarchySpec,
    RelationalPageTelemetry,
    compile_book_theme_typst,
    enforce_page_hierarchy_constraints,
)
from bookrecon.harness.page_metrology import (
    _build_page_reference_manifest,
    analyze_page_top_header_hint,
)
from bookrecon.harness.page_plan import Figure, PagePlan
from bookrecon.harness.prompts import (
    build_stage2_compose_prompt,
    build_stage3b_relational_qa_prompt,
)
from bookrecon.harness.text_regions import (
    TextRegion,
    extract_text_regions,
    format_text_regions_manifest,
)
from bookrecon.program import BookProgram, BookSpecV2, GridSpec, LeadingRule, SizeCode, StyleV2
from bookrecon.quality import assess_report
from bookrecon.spec.template import BookTemplate
from bookrecon.typst_engine.palette import BookTypstPalette, build_typst_palette


def _make_program(
    body_size_pt: float = 10.0,
    body_leading_pt: float = 18.0,
    pages: list[dict] | None = None,
) -> BookProgram:
    sz = SizeCode(system="point", name="body", size_pt=body_size_pt)
    lr = LeadingRule(name="body", leading_pt=body_leading_pt)
    spec = BookSpecV2(
        scale_pt_per_px=72.0 / 300.0,
        estimated_dpi=300.0,
        grid=GridSpec(n_chars=34, m_lines=30, leading_rule=lr),
        styles={"body": StyleV2(role="body", size=sz, leading_rule=lr)},
    )
    return BookProgram(source_sha256="0" * 64, spec=spec, content={"pages": pages or []})


def _synthetic_cjk_line(offset: int, n: int) -> str:
    return "".join(chr(0x4E00 + ((offset + i) % 1200)) for i in range(n))


def test_extract_text_regions_multiline_stats_and_noise_guards():
    # Body frame: x0=50, width=320 (x1=370), 10pt size, 16pt baseline pitch
    lines = [
        # Region 1: normal body prose (3 full lines + 1 short last line)
        {
            "line_id": "L1",
            "style_id": "body",
            "source_bbox_bp": [70.0, 90.0, 370.0, 100.0],
            "baseline_y_bp": 98.5,
            "text": _synthetic_cjk_line(0, 30),
        },
        {
            "line_id": "L2",
            "style_id": "body",
            "source_bbox_bp": [50.0, 106.0, 370.0, 116.0],
            "baseline_y_bp": 114.5,
            "text": _synthetic_cjk_line(30, 32),
        },
        {
            "line_id": "L3",
            "style_id": "body",
            "source_bbox_bp": [50.0, 122.0, 370.0, 132.0],
            "baseline_y_bp": 130.5,
            "text": _synthetic_cjk_line(62, 32),
        },
        {
            "line_id": "L4",
            "style_id": "body",
            "source_bbox_bp": [50.0, 138.0, 130.0, 148.0],
            "baseline_y_bp": 146.5,
            "text": _synthetic_cjk_line(94, 8),  # short paragraph-ending line
        },
        # Formula and 1-char noise between regions (must be excluded)
        {
            "line_id": "L5",
            "style_id": "body",
            "is_formula": True,
            "source_bbox_bp": [120.0, 165.0, 290.0, 182.0],
            "baseline_y_bp": 178.0,
            "text": "a + b = c + d",
        },
        {
            "line_id": "L6",
            "style_id": "body",
            "source_bbox_bp": [52.0, 188.0, 62.0, 196.0],
            "baseline_y_bp": 195.0,
            "text": "x",  # single-char noise
        },
        # Region 2: narrower indented local note/quote (x0=74, width=216, 9pt char pitch, 13pt pitch)
        {
            "line_id": "L7",
            "style_id": "quote",
            "source_bbox_bp": [74.0, 220.0, 290.0, 229.0],
            "baseline_y_bp": 227.5,
            "text": _synthetic_cjk_line(200, 24),
        },
        {
            "line_id": "L8",
            "style_id": "quote",
            "source_bbox_bp": [74.0, 233.0, 290.0, 242.0],
            "baseline_y_bp": 240.5,
            "text": _synthetic_cjk_line(224, 24),
        },
        {
            "line_id": "L9",
            "style_id": "quote",
            "source_bbox_bp": [74.0, 246.0, 290.0, 255.0],
            "baseline_y_bp": 253.5,
            "text": _synthetic_cjk_line(248, 24),
        },
        {
            "line_id": "L10",
            "style_id": "quote",
            "source_bbox_bp": [74.0, 259.0, 137.0, 268.0],
            "baseline_y_bp": 266.5,
            "text": _synthetic_cjk_line(272, 7),  # short last line must not shrink width/pitch
        },
    ]
    page = {"width_bp": 420.0, "height_bp": 600.0, "body_size_pt": 10.0, "lines": lines}
    regions = extract_text_regions(
        page, body_x0=50.0, body_width=320.0, body_size_pt=10.0, body_pitch_pt=16.0
    )
    assert list(regions.keys()) == ["R1", "R2"]

    r1, r2 = regions["R1"], regions["R2"]
    assert r1.evidence_line_ids == ["L1", "L2", "L3", "L4"]
    assert r1.width_bp == pytest.approx(320.0, abs=1.0)
    assert r1.char_pitch_pt == pytest.approx(10.0, abs=0.15)
    assert r1.baseline_pitch_pt == pytest.approx(16.0, abs=0.1)
    assert r1.reliable and not r1.differs_from_body

    assert r2.evidence_line_ids == ["L7", "L8", "L9", "L10"]
    assert "L5" not in r2.evidence_line_ids and "L6" not in r2.evidence_line_ids
    assert r2.left_offset_bp == pytest.approx(24.0, abs=0.5)
    assert r2.width_bp == pytest.approx(216.0, abs=1.0)
    assert r2.char_pitch_pt == pytest.approx(9.0, abs=0.15)
    assert r2.font_size_pt == pytest.approx(9.0, abs=0.15)
    assert r2.baseline_pitch_pt == pytest.approx(13.0, abs=0.1)
    assert r2.reliable and r2.differs_from_body

    manifest = format_text_regions_manifest(regions)
    assert "[R2]" in manifest and "left_offset=+24.0pt" in manifest and "baseline_pitch=13.00pt" in manifest


def test_page_plan_region_binding_invalid_ids_kv_and_legacy_protocol():
    figures = {"F1": Figure(path="assets/fig1.pdf", box=(10, 10, 90, 70), caption="cap")}
    regions = {
        "R1": TextRegion(
            region_id="R1",
            bbox_bp=(74.0, 200.0, 290.0, 270.0),
            left_offset_bp=24.0,
            width_bp=216.0,
            char_pitch_pt=9.0,
            font_size_pt=9.0,
            baseline_pitch_pt=13.0,
            line_count=4,
            full_line_count=3,
            evidence_line_ids=["L7", "L8", "L9", "L10"],
            style_id="quote",
            reliable=True,
            differs_from_body=True,
        )
    }

    # Contiguous paragraphs bound to R1 merge into one #text-region container
    raw = (
        "@@page-type body\n"
        "@@paragraph\nNormal body paragraph.\n"
        "@@paragraph R1\nFirst bound paragraph #mi(`x+1`).\n"
        "@@paragraph R1\nSecond bound paragraph.\n"
        "@@figure F1\n"
    )
    plan = PagePlan.compose(raw, figures, regions)
    compiled = plan.compile()
    assert compiled.count("#text-region(") == 1
    assert "left: 24.00pt, width: 216.00pt, size: 9.00pt, pitch: 13.00pt" in compiled
    assert "First bound paragraph #mi(`x+1`).\n\nSecond bound paragraph." in compiled

    ev = plan.evidence()
    assert ev["page_type"] == "body"
    assert len(ev["region_bindings"]) == 1
    assert ev["region_bindings"][0]["region_id"] == "R1"
    assert ev["region_bindings"][0]["block_ids"] == ["B2", "B3"]
    assert ev["region_bindings"][0]["evidence_line_ids"] == ["L7", "L8", "L9", "L10"]

    # Local revision (formula patch + ordinary text patch preserves R1; explicit unbind clears R1)
    patched_math = plan.patch("@@B2.M1 latex\ny+2")
    assert patched_math.regions == plan.regions and patched_math.page_type == "body"
    assert "`y+2`" in patched_math.compile()
    patched_keep = plan.patch("@@B3 paragraph\nRevised text keeps binding.")
    assert patched_keep.evidence()["region_bindings"][0]["block_ids"] == ["B2", "B3"]
    patched_blk = plan.patch("@@B3 paragraph unbind\nUnbound now.")
    assert patched_blk.compile().count("#text-region(") == 1
    assert patched_blk.evidence()["region_bindings"][0]["block_ids"] == ["B2"]

    # Non-body page with borderless multi-column kv structure (no header/footer)
    kv_plan = PagePlan.compose(
        "@@page-type copyright\n@@kv\nLabel A :: Value A || Label B :: Value B\nLabel C :: Value C",
        {},
        regions,
    )
    kv_typ = kv_plan.compile()
    assert kv_typ.startswith("#kv-grid(cols: 4, paired: true,")
    assert "#table(" not in kv_typ and "#header-slot" not in kv_typ and "#footer-slot" not in kv_typ
    cleaned_kv, _, err = enforce_page_hierarchy_constraints(
        kv_typ,
        par_indent_truth=[("测试段落", "indent_2em")],
        page_type=kv_plan.page_type,
    )
    assert err is None and "#kv-grid(cols: 4, paired: true," in cleaned_kv

    # Stage 3 slot deletion: allowed ONLY for fabricated header/footer, never body blocks
    with_slots = PagePlan.compose(
        "@@header\n#page-header([Bad], is_odd: true)\n"
        "@@paragraph\nBody text.\n"
        "@@footer\n#page-footer([99], is_odd: true)",
        {},
    )
    no_hdr = with_slots.patch("@@B1 delete")
    assert [b.role for b in no_hdr.blocks] == ["paragraph", "footer"]
    no_ftr = no_hdr.patch("@@B2 footer\n")
    assert [b.role for b in no_ftr.blocks] == ["paragraph"]
    with pytest.raises(ValueError, match="header or footer"):
        with_slots.patch("@@B2 delete")

    # Legacy protocol (no regions arg, no @@page-type) works unchanged
    legacy = PagePlan.compose("@@paragraph\nLegacy text\n@@figure F1", figures)
    assert legacy.page_type is None and "#block-figure(" in legacy.compile()

    # Invalid IDs and malformed directives must fail deterministically
    for bad in [
        "@@paragraph R9\nUnknown region",
        "@@paragraph F1\nFigure ref on paragraph",
        "@@paragraph R1 R1\nToo many region refs",
        "@@figure R1",
        "@@page-type invalid-kind\n@@paragraph\nText",
        "@@paragraph\n#text-region(left: 10pt)[manual]",
        "@@kv\nSingle column without separator",
    ]:
        with pytest.raises(ValueError):
            PagePlan.compose(bad, figures, regions).compile()


def test_real_typst_compilation_of_local_region_frame_pitch_and_borderless_kv(tmp_path: Path):
    template = BookTemplate(
        trim_width_bp=400.0,
        trim_height_bp=580.0,
        margin_inner_bp=40.0,
        margin_outer_bp=40.0,
        margin_top_bp=40.0,
        margin_bottom_bp=40.0,
        body_font_path="",
        latin_font_path="",
        math_font_path="",
        body_size_pt=10.0,
        body_leading_pt=18.0,
        heading_size_pt=14.0,
    )
    palette = build_typst_palette(template)
    program = _make_program(body_size_pt=10.0, body_leading_pt=18.0)
    theme = compile_book_theme_typst(
        BookHierarchySpec(), palette, template, program, use_mitex=False
    )

    region = TextRegion(
        region_id="R1",
        bbox_bp=(72.0, 140.0, 252.0, 260.0),
        left_offset_bp=32.0,
        width_bp=180.0,
        char_pitch_pt=8.2,
        font_size_pt=8.2,
        baseline_pitch_pt=12.0,
        line_count=5,
        full_line_count=4,
        evidence_line_ids=["L4", "L5", "L6", "L7", "L8"],
        style_id="quote",
        reliable=True,
        differs_from_body=True,
    )
    body_para = "".join(_synthetic_cjk_line(i * 10, 10) for i in range(10))
    local_p1 = "".join(_synthetic_cjk_line(400 + i * 10, 10) for i in range(6))
    local_p2 = "".join(_synthetic_cjk_line(600 + i * 10, 10) for i in range(6))
    plan = PagePlan.compose(
        f"@@paragraph\n{body_para}\n"
        f"@@paragraph R1\n{local_p1}\n"
        f"@@paragraph R1\n{local_p2}\n"
        "@@kv\nKeyOne :: ValOne || KeyTwo :: ValTwo\nKeyThree :: ValThree || KeyFour :: ValFour",
        {},
        {"R1": region},
    )
    doc = (
        theme
        + "\n#set page(width: 400pt, height: 580pt, margin: (left: 40pt, right: 40pt, top: 40pt, bottom: 40pt))\n"
        + plan.compile()
    )
    pdf_path = tmp_path / "local_region.pdf"
    pdf_path.write_bytes(
        typst.compile(doc.encode("utf-8"), format="pdf", font_paths=palette.font_dirs or None)
    )

    with pdfplumber.open(pdf_path) as pdf:
        assert len(pdf.pages) == 1
        pg = pdf.pages[0]
        # Borderless kv grid must not draw grid lines or rectangles
        assert len(pg.rects) == 0 and len(pg.lines) == 0
        lines = pg.extract_text_lines(return_chars=True)
        body_marker = _synthetic_cjk_line(0, 4)
        local_markers = (_synthetic_cjk_line(400, 4), _synthetic_cjk_line(600, 4))
        body_start = next(i for i, ln in enumerate(lines) if body_marker in ln["text"])
        local_start = next(i for i, ln in enumerate(lines) if local_markers[0] in ln["text"])
        kv_start = next(i for i, ln in enumerate(lines) if "KeyOne" in ln["text"])
        body_lines = lines[body_start:local_start]
        local_lines = lines[local_start:kv_start]
        assert len(body_lines) >= 2 and len(local_lines) >= 4

        # Verify local left offset (~+32pt relative to body left) and narrower width (<= ~185pt)
        body_x0 = min(ln["x0"] for ln in body_lines[1:])
        local_x0 = min(ln["x0"] for ln in local_lines[1:])
        assert (local_x0 - body_x0) == pytest.approx(32.0, abs=3.0)
        assert max(ln["x1"] - ln["x0"] for ln in local_lines) <= 186.0

        # Verify tighter local line pitch (~12pt) vs body line pitch (~18pt)
        body_dys = [
            body_lines[i]["top"] - body_lines[i - 1]["top"] for i in range(1, len(body_lines))
        ]
        local_dys = [
            local_lines[i]["top"] - local_lines[i - 1]["top"] for i in range(1, len(local_lines))
        ]
        assert np.median(body_dys) > np.median(local_dys) + 3.5
        assert np.median(local_dys) == pytest.approx(12.0, abs=1.0)


def test_top_heading_vs_running_header_soft_hint_and_manifest_preservation(tmp_path: Path):
    # Page with a top paragraph heading (no top rule, no consensus match, larger height)
    heading_page = {
        "width_bp": 420.0,
        "height_bp": 600.0,
        "body_size_pt": 10.0,
        "lines": [
            {
                "style_id": "body",
                "source_bbox_bp": [50.0, 42.0, 210.0, 56.0],
                "baseline_y_bp": 54.0,
                "text": "Section Heading Title",
            },
            {
                "style_id": "body",
                "source_bbox_bp": [70.0, 64.0, 360.0, 74.0],
                "baseline_y_bp": 72.5,
                "text": "First body line under top heading.",
            },
        ],
    }
    layout_boxes = [{"role": "title", "label": "paragraph_title", "bbox_bp": [48.0, 40.0, 215.0, 58.0]}]
    hint_heading = analyze_page_top_header_hint(
        heading_page,
        body_size_pt=10.0,
        body_pitch_pt=16.0,
        layout_boxes=layout_boxes,
        has_header_rule=False,
        clean_header_title="Other Running Header",
        pixel_has_header=True,
    )
    assert hint_heading["assessment"] == "likely_top_heading"
    assert hint_heading["has_top_rule"] is False
    assert hint_heading["matches_consensus"] is False

    # Manifest must NOT suppress the top heading line even though clean_header_title exists!
    manifest, _, ref_lines = _build_page_reference_manifest(
        heading_page,
        BookTypstPalette(),
        tmp_path / "assets",
        500.0,
        layout_boxes=layout_boxes,
        clean_header_title="Other Running Header",
        top_header_hint=hint_heading,
    )
    assert "Section Heading Title" in manifest
    assert any("Section Heading Title" in rl for rl in ref_lines)

    # Contrast with a true running header (rule + consensus match)
    header_page = {
        "width_bp": 420.0,
        "height_bp": 600.0,
        "body_size_pt": 10.0,
        "lines": [
            {
                "style_id": "header",
                "source_bbox_bp": [220.0, 28.0, 360.0, 36.5],
                "baseline_y_bp": 35.5,
                "text": "Running Title Text",
            },
            {
                "style_id": "body",
                "source_bbox_bp": [50.0, 62.0, 360.0, 72.0],
                "baseline_y_bp": 70.5,
                "text": "Body prose starts below header gap.",
            },
        ],
    }
    hint_hdr = analyze_page_top_header_hint(
        header_page,
        body_size_pt=10.0,
        body_pitch_pt=16.0,
        has_header_rule=True,
        clean_header_title="Running Title Text",
        pixel_has_header=True,
    )
    assert hint_hdr["assessment"] == "likely_header"
    assert hint_hdr["has_top_rule"] is True and hint_hdr["matches_consensus"] is True

    prompt = build_stage2_compose_prompt(
        pnum=5,
        is_odd=True,
        spec_summary="spec",
        bold_vec_hint="vec",
        period_hint="period",
        header_absent=False,
        expected_tables=0,
        include_blockquote=False,
        manifest_txt=manifest,
        header_hint=hint_heading,
    )
    assert "likely_top_heading" in prompt and "OMIT @@header" in prompt


def test_char_alignment_estimated_vs_measured_overflow_and_quality(tmp_path: Path):
    # Compile a real 1-page PDF and a real 2-page overflowing PDF with Typst
    lines_txt = [f"Line{i:02d}AlphaBetaGammaDelta" for i in range(1, 22)]
    one_page_typ = (
        "#set page(width: 300pt, height: 420pt, margin: 30pt)\n"
        "#set text(size: 10pt)\n"
        "#set par(leading: 6pt)\n"
        + "\\\n".join(lines_txt[:10])
    )
    overflow_typ = (
        "#set page(width: 300pt, height: 180pt, margin: 20pt)\n"
        "#set text(size: 10pt)\n"
        "#set par(leading: 8pt)\n"
        + "\\\n".join(lines_txt)
    )
    p1_pdf = tmp_path / "one.pdf"
    ov_pdf = tmp_path / "overflow.pdf"
    p1_pdf.write_bytes(typst.compile(one_page_typ.encode("utf-8"), format="pdf"))
    ov_pdf.write_bytes(typst.compile(overflow_typ.encode("utf-8"), format="pdf"))

    blank_ir = LayoutIR(extent=None, grid=None, bands=0, grid_rows=0)
    with pdfplumber.open(p1_pdf) as pdf:
        assert len(pdf.pages) == 1
        pdf_lines = pdf.pages[0].extract_text_lines(return_chars=True)
        pdf_chars = pdf.pages[0].chars

    # 1. Source with ONLY line boxes -> explicitly labeled estimated_from_line_box
    src_line_only = {
        "width_bp": 300.0,
        "lines": [
            {
                "style_id": "body",
                "source_bbox_bp": [ln["x0"], ln["top"], ln["x1"], ln["bottom"]],
                "text": ln["text"],
            }
            for ln in pdf_lines
        ],
    }
    delta_est = compare_layout(blank_ir, blank_ir, src_line_only, pdf_lines, pdf_chars)
    assert delta_est.char_pos is not None
    assert delta_est.char_pos.source_char_position_kind == "estimated_from_line_box"
    assert delta_est.char_pos.char_centers_estimated is True
    assert delta_est.char_pos.match_coverage >= 0.95
    assert delta_est.char_pos.p50_pt is not None and delta_est.char_pos.p95_pt is not None
    assert delta_est.overflow_comparable_only is False

    # 2. Source with explicit per-char boxes shifted by +16pt -> labeled measured & flags char_pos_drift
    src_measured_shifted = {
        "width_bp": 300.0,
        "lines": [
            {
                "style_id": "body",
                "source_bbox_bp": [ln["x0"] + 16.0, ln["top"], ln["x1"] + 16.0, ln["bottom"]],
                "text": ln["text"],
                "chars": [
                    {
                        "text": c["text"],
                        "bbox_bp": [c["x0"] + 16.0, c["top"], c["x1"] + 16.0, c["bottom"]],
                    }
                    for c in ln["chars"]
                ],
            }
            for ln in pdf_lines
        ],
    }
    cpos_shift = align_source_and_render_chars(src_measured_shifted, pdf_lines, pdf_chars)
    assert cpos_shift is not None
    assert cpos_shift.source_char_position_kind == "measured"
    assert cpos_shift.char_centers_estimated is False
    assert cpos_shift.p50_pt == pytest.approx(16.0, abs=0.2)
    assert cpos_shift.p95_pt == pytest.approx(16.0, abs=0.2)

    delta_shift = compare_layout(blank_ir, blank_ir, src_measured_shifted, pdf_lines, pdf_chars)
    assert "char_pos_drift" in delta_shift.review()

    # 3. Overflowing PDF (2 pages): page_count=2 remains hard failure, comparable page-1 metrics still reported!
    with pdfplumber.open(ov_pdf) as pdf:
        assert len(pdf.pages) >= 2
        ov_lines = pdf.pages[0].extract_text_lines(return_chars=True)
        ov_chars = pdf.pages[0].chars
        ov_count = len(pdf.pages)

    delta_ov = compare_layout(
        measure_layout(np.full((360, 240), 255, dtype=np.uint8)),
        measure_layout(np.full((360, 240), 255, dtype=np.uint8)),
        src_measured_shifted,
        ov_lines,
        ov_chars,
        page_count=ov_count,
    )
    assert delta_ov.overflow_comparable_only is True
    assert delta_ov.char_pos is not None and delta_ov.char_pos.matched_chars > 0

    # Quality judgment: overflow is critical ("diagnostic"), while geometric drift also raises warning
    tel_ov = RelationalPageTelemetry(
        page_number=2,
        compiled=True,
        page_count=ov_count,
        cjk_recall=1.0,
        bigram_recall=1.0,
        visual_verified=True,
        layout=delta_ov,
    )
    q_ov = assess_report({"page_telemetry": [tel_ov.model_dump()], "pages": ov_count})
    assert q_ov["state"] == "diagnostic"
    assert "分页溢出" in q_ov["diagnostic"]["2"]

    tel_drift = RelationalPageTelemetry(
        page_number=1,
        compiled=True,
        page_count=1,
        cjk_recall=1.0,
        bigram_recall=1.0,
        visual_verified=True,
        layout=delta_shift,
    )
    q_drift = assess_report({"page_telemetry": [tel_drift.model_dump()], "pages": 1})
    assert q_drift["state"] == "review"
    assert "几何位置待核" in q_drift["review"]["1"]

    # Visual QA prompt receives char_pos + overflow_comparable_only + region_ids
    qa_msg = build_stage3b_relational_qa_prompt(
        rnd=2,
        pnum=2,
        hard_issues=[f"overflow: {ov_count} pages"],
        layout_hint=delta_ov.model_dump(exclude={"source", "render"}),
        figure_ids="",
        region_ids="R1",
        cur_body="@@B1 paragraph R1\nText",
        include_blockquote=False,
    )
    assert "char_pos" in qa_msg and "overflow_comparable_only" in qa_msg and "R1" in qa_msg


def test_master_header_consensus_protects_real_headers_and_never_locks_singleton_title(tmp_path: Path):
    from bookrecon.harness.master_ornament import (
        _consensus_cluster_headers,
        extract_book_header_master_assets,
    )

    # Singleton top titles with empty cross-page consensus must NEVER enter per_page_clean_header
    per_single, dom_single = _consensus_cluster_headers({1: "Unique Section Heading", 3: "Another Heading"})
    assert dom_single is None
    assert per_single == {}

    # Disjoint very short titles must NEVER merge via edit-distance floor, while identical short headers DO match
    per_short_diff, dom_short_diff = _consensus_cluster_headers({1: "甲乙", 3: "丙丁"})
    assert dom_short_diff is None
    assert per_short_diff == {}
    per_short_same, dom_short_same = _consensus_cluster_headers({1: "甲乙", 3: "甲乙"})
    assert dom_short_same == "甲乙"
    assert per_short_same == {1: "甲乙", 3: "甲乙"}

    # Real cross-page running headers (>= 2 pages) ARE preserved
    per_real, dom_real = _consensus_cluster_headers({2: "Running Book Title", 4: "Running Book Title"})
    assert dom_real == "Running Book Title"
    assert per_real == {2: "Running Book Title", 4: "Running Book Title"}

    # Full extraction: page 1 has a top paragraph_title (no consensus), pages 2 & 4 share a real header
    program = _make_program(
        body_size_pt=10.0,
        body_leading_pt=16.0,
        pages=[
            {
                "page_number": 1,
                "width_bp": 400.0,
                "height_bp": 600.0,
                "lines": [
                    {
                        "style_id": "body",
                        "layout_label": "paragraph_title",
                        "source_bbox_bp": [40.0, 32.0, 190.0, 46.0],
                        "text": "Top Paragraph Heading",
                    }
                ],
            },
            {
                "page_number": 2,
                "width_bp": 400.0,
                "height_bp": 600.0,
                "lines": [
                    {
                        "style_id": "header",
                        "source_bbox_bp": [40.0, 26.0, 180.0, 35.0],
                        "text": "Recurring Header",
                    }
                ],
            },
            {
                "page_number": 4,
                "width_bp": 400.0,
                "height_bp": 600.0,
                "lines": [
                    {
                        "style_id": "header",
                        "source_bbox_bp": [40.0, 26.0, 180.0, 35.0],
                        "text": "Recurring Header",
                    }
                ],
            },
        ],
    )
    blank = np.full((600, 400), 255, dtype=np.uint8)
    assets = extract_book_header_master_assets(
        program,
        {1: blank, 2: blank, 4: blank},
        {
            1: [{"role": "title", "label": "paragraph_title", "bbox_bp": [38.0, 30.0, 195.0, 48.0]}],
            2: [{"role": "header", "label": "header", "bbox_bp": [38.0, 24.0, 185.0, 37.0]}],
            4: [{"role": "header", "label": "header", "bbox_bp": [38.0, 24.0, 185.0, 37.0]}],
        },
        {1: True, 2: False, 4: False},
        tmp_path / "assets",
    )
    assert 1 not in assets.per_page_clean_header
    assert assets.per_page_clean_header.get(2) == "Recurring Header"
    assert assets.per_page_clean_header.get(4) == "Recurring Header"


def test_negative_left_offset_indent_2em_noindent_and_baseline_ratio_typst_compile(tmp_path: Path):
    from bookrecon.harness.theme_cache import theme_directory

    # Theme cache version bumped from page-plan-v1 to prevent stale macro-missing hits
    assert theme_directory(tmp_path, "s", "m", True).name != ""

    # Dense non-CJK lines with a 2x paragraph gap between two paragraphs must still invert
    # local font size via median + inlier consistency ratio (not break on max-min spread).
    dense_lines = [
        {
            "line_id": "D1",
            "style_id": "small_body",
            "source_bbox_bp": [46.0, 100.0, 226.0, 108.5],  # indented +16pt vs 30pt base -> 2em
            "baseline_y_bp": 107.0,
            "text": "2024-01-01 Item Alpha 123.45",
        },
        {
            "line_id": "D2",
            "style_id": "small_body",
            "source_bbox_bp": [30.0, 112.0, 226.0, 120.5],  # shifted -14pt left of body_x0=44!
            "baseline_y_bp": 119.0,
            "text": "2024-01-02 Item Beta 678.90 end",
        },
        {
            "line_id": "D3",
            "style_id": "small_body",
            "source_bbox_bp": [30.0, 124.0, 110.0, 132.5],  # short end of paragraph 1
            "baseline_y_bp": 131.0,
            "text": "Short tail.",
        },
        {
            "line_id": "D4",
            "style_id": "small_body",
            "source_bbox_bp": [46.0, 144.0, 226.0, 152.5],  # +20pt paragraph gap!
            "baseline_y_bp": 151.0,
            "text": "2024-01-03 Item Gamma 456.78 end",
        },
        {
            "line_id": "D5",
            "style_id": "small_body",
            "source_bbox_bp": [30.0, 156.0, 226.0, 164.5],
            "baseline_y_bp": 163.0,
            "text": "2024-01-04 Item Delta 901.23 end",
        },
    ]
    regs = extract_text_regions(
        {"width_bp": 400.0, "height_bp": 580.0, "body_size_pt": 10.0, "lines": dense_lines},
        body_x0=44.0,
        body_width=312.0,
        body_size_pt=10.0,
        body_pitch_pt=15.0,
    )
    assert "R1" in regs
    r1 = regs["R1"]
    assert r1.font_size_source == "baseline_ratio"
    assert r1.font_size_pt == pytest.approx(8.0, abs=0.1)
    assert r1.baseline_pitch_pt == pytest.approx(12.0, abs=0.1)
    assert r1.first_line_indent_em == 2.0
    assert r1.reliable is True
    assert r1.left_offset_bp == pytest.approx(-14.0, abs=0.5)
    assert r1.effective_left_offset_bp() == pytest.approx(-14.0, abs=0.5)

    # Physical page boundary clamping: extreme negative offset never escapes page edge
    clamped = r1.model_copy(update={"left_offset_bp": -90.0})
    assert clamped.effective_left_offset_bp() == r1.min_left_offset_bp == -32.0
    # Unreliable region never applies negative left shift
    unrel = r1.model_copy(update={"reliable": False})
    assert unrel.effective_left_offset_bp() == 0.0

    # Real Typst compile verifying negative left offset, 2em first-line indent, #noindent exception, and paired kv-grid
    template = BookTemplate(
        trim_width_bp=400.0,
        trim_height_bp=580.0,
        margin_inner_bp=44.0,
        margin_outer_bp=44.0,
        margin_top_bp=40.0,
        margin_bottom_bp=40.0,
        body_font_path="",
        latin_font_path="",
        math_font_path="",
        body_size_pt=10.0,
        body_leading_pt=16.0,
        heading_size_pt=14.0,
    )
    palette = build_typst_palette(template)
    program = _make_program(body_size_pt=10.0, body_leading_pt=16.0)
    theme = compile_book_theme_typst(BookHierarchySpec(), palette, template, program, use_mitex=False)
    plan = PagePlan.compose(
        "@@paragraph\n" + " ".join(["BodyBaselineToken"] * 14) + "\n"
        "@@paragraph R1\n" + " ".join(["IndentedLocalToken"] * 12) + "\n"
        "@@paragraph R1\n#noindent[" + " ".join(["FlushLocalToken"] * 12) + "]\n"
        "@@kv\nK1 :: LongValueColumnAlphaBetaGamma || K2 :: LongValueColumnDeltaEpsilonZeta",
        {},
        {"R1": r1},
    )
    doc = (
        theme
        + "\n#set page(width: 400pt, height: 580pt, margin: (left: 44pt, right: 44pt, top: 40pt, bottom: 40pt))\n"
        + plan.compile()
    )
    pdf_path = tmp_path / "neg_indent_kv.pdf"
    pdf_path.write_bytes(
        typst.compile(doc.encode("utf-8"), format="pdf", font_paths=palette.font_dirs or None)
    )

    with pdfplumber.open(pdf_path) as pdf:
        pg = pdf.pages[0]
        lines = pg.extract_text_lines(return_chars=True)
        body_lns = [ln for ln in lines if "BodyBaselineToken" in ln["text"]]
        ind_lns = [ln for ln in lines if "IndentedLocalToken" in ln["text"]]
        flush_lns = [ln for ln in lines if "FlushLocalToken" in ln["text"]]
        assert len(body_lns) >= 2 and len(ind_lns) >= 2 and len(flush_lns) >= 2

        # Local wrapped line sits ~14pt LEFT of body wrapped line (44 - 14 = 30pt)
        body_x0 = body_lns[1]["x0"]
        local_wrap_x0 = ind_lns[1]["x0"]
        assert (local_wrap_x0 - body_x0) == pytest.approx(-14.0, abs=2.5)

        # First line of indented paragraph inside R1 is indented ~2em (~16pt at 8pt font) relative to line 2
        assert (ind_lns[0]["x0"] - ind_lns[1]["x0"]) == pytest.approx(16.0, abs=2.5)

        # #noindent paragraph inside R1 stays flush with wrapped line 2
        assert abs(flush_lns[0]["x0"] - flush_lns[1]["x0"]) <= 1.0

    # Standalone SINGLE-paragraph #text-region(..., indent: 2.00em)[单段] MUST still indent line 1 by ~2em!
    single_plan = PagePlan.compose(
        "@@paragraph R1\n" + " ".join(["SingleBoundParaToken"] * 12),
        {},
        {"R1": r1},
    )
    single_doc = (
        theme
        + "\n#set page(width: 400pt, height: 580pt, margin: (left: 44pt, right: 44pt, top: 40pt, bottom: 40pt))\n"
        + single_plan.compile()
    )
    single_pdf = tmp_path / "single_para_indent.pdf"
    single_pdf.write_bytes(
        typst.compile(single_doc.encode("utf-8"), format="pdf", font_paths=palette.font_dirs or None)
    )
    with pdfplumber.open(single_pdf) as pdf:
        sp_lns = [
            ln
            for ln in pdf.pages[0].extract_text_lines(return_chars=True)
            if "SingleBoundParaToken" in ln["text"]
        ]
        assert len(sp_lns) >= 2
        assert (sp_lns[0]["x0"] - sp_lns[1]["x0"]) == pytest.approx(16.0, abs=2.5)


def test_local_region_breaks_and_pitch_isolated_from_book_leading_solver():
    from bookrecon.harness.layout_fit import solve_book_leading

    # Narrow small_body region (width < 50% of page) including a short last line
    words = [
        _synthetic_cjk_line(0, 12),
        _synthetic_cjk_line(12, 12),
        _synthetic_cjk_line(24, 12),
        _synthetic_cjk_line(36, 4),  # short last line!
    ]
    page = {
        "width_bp": 420.0,
        "height_bp": 600.0,
        "body_size_pt": 10.0,
        "lines": [
            {
                "line_id": f"S{i + 1}",
                "style_id": "small_body",
                "source_bbox_bp": [60.0, 100.0 + i * 13.0, 60.0 + len(w) * 8.5, 108.5 + i * 13.0],
                "baseline_y_bp": 107.0 + i * 13.0,
                "text": w,
            }
            for i, w in enumerate(words)
        ],
    }
    pdf_lines = [
        {"text": w, "top": 100.0 + i * 14.5, "bottom": 108.5 + i * 14.5}
        for i, w in enumerate(words)
    ]
    blank_ir = LayoutIR(extent=None, grid=None, bands=0, grid_rows=0)
    delta = compare_layout(blank_ir, blank_ir, page, pdf_lines)

    # Main body pitch_delta_pt is None (narrow small_body does NOT leak into book BODY_LEADING!)
    assert delta.pitch_delta_pt is None
    assert len(delta.local_regions) == 1
    lr = delta.local_regions[0]
    assert lr.style_id == "small_body"
    # All 3 breaks including the short last line are tracked!
    assert (lr.eligible_breaks, lr.matched_breaks, lr.preserved_breaks) == (3, 3, 3)
    assert lr.pitch_delta_pt == pytest.approx(1.5, abs=0.1)
    assert "local_region_layout" in delta.review()

    # Neither local regions nor overflow pages may influence solve_book_leading
    ov_delta = delta.model_copy(update={"pitch_delta_pt": -1.5, "overflow_comparable_only": True})
    assert solve_book_leading([delta, delta], 1.0, "#let BODY_LEADING = 6.00pt") is None
    assert solve_book_leading([ov_delta, ov_delta], 1.0, "#let BODY_LEADING = 6.00pt") is None
