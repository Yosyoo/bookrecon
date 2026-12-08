"""Unit tests for universal non-text detection, OTSL->LaTeX table reconstruction, and pure-vector diagram tracing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pdfplumber

from bookrecon.nontext import (
    detect_nontext_regions,
    parse_otsl_table,
    reconstruct_vector_diagram,
    render_table_latex,
)


def test_parse_otsl_table_and_render_styles():
    otsl = (
        "<ecel><fcel>1940年<fcel>1945年<nl>"
        "<fcel>贫雇农<fcel>83%<fcel>68.01%<nl>"
        "<fcel>合计<lcel><fcel>100%<nl>"
    )
    grid = parse_otsl_table(otsl)
    assert len(grid) == 3
    assert len(grid[0]) == 3
    assert grid[0][0].text == ""
    assert grid[1][1].text == "83%"
    assert grid[2][0].colspan == 2
    assert grid[2][1].covered is True

    tex_full = render_table_latex(grid, "full_grid", caption="表1-1 测试表", note="资料来源：测试。")
    assert r"\begin{tabularx}" in tex_full
    assert "|Y|Y|Y|" in tex_full
    assert r"83\%" in tex_full
    assert r"\multicolumn{2}{|c|}{合计}" in tex_full
    assert r"\BookTableCaption{表1-1 测试表}" in tex_full
    assert r"\BookTableNote{资料来源：测试。}" in tex_full

    tex_open = render_table_latex(grid, "open_sides")
    assert "{Y|Y|Y}" in tex_open
    assert r"\toprule" in tex_open and r"\bottomrule" in tex_open


def test_detect_table_and_vector_diagram_on_synthetic_page(tmp_path: Path):
    # Create a clean 1200x1600 synthetic grayscale page with one open-sides table and one coordinate diagram
    img = np.full((1600, 1200), 250, dtype=np.uint8)
    # 1. Open-sides table in upper half (4 horizontal rules + 2 internal vertical dividers)
    for y in (320, 380, 440, 500):
        cv2.line(img, (140, y), (1060, y), 20, 3)
    for x in (450, 760):
        cv2.line(img, (x, 320), (x, 500), 25, 2)

    # 2. Vector coordinate-plane diagram in lower half (x-axis, y-axis, V-shaped |x| curve)
    cv2.line(img, (320, 1050), (880, 1050), 20, 3)
    cv2.line(img, (600, 780), (600, 1120), 20, 3)
    cv2.line(img, (400, 850), (600, 1050), 20, 3)
    cv2.line(img, (600, 1050), (800, 850), 20, 3)

    regions = detect_nontext_regions(
        img, body_pitch_px=38.0, margin_left_px=120.0, margin_right_px=1080.0, use_doclayout=False
    )
    assert len(regions) == 2
    tbl = next(r for r in regions if r.kind == "table")
    fig = next(r for r in regions if r.kind == "vector_diagram")
    assert tbl.table_style == "open_sides"
    assert tbl.n_horiz_rules == 4

    # Vectorize the diagram into a standalone PDF and verify ZERO embedded raster images
    out_pdf = tmp_path / "diag.pdf"
    rec = reconstruct_vector_diagram(img, fig, scale_pt_per_px=0.24, output_pdf_path=out_pdf, caption="图1-1")
    assert out_pdf.is_file()
    assert rec.caption == "图1-1"
    with pdfplumber.open(str(out_pdf)) as pdf:
        assert len(pdf.pages) == 1
        assert len(pdf.pages[0].images) == 0
        assert len(pdf.pages[0].curves) > 0 or len(pdf.pages[0].lines) > 0


def test_inline_wavy_underline_gaps_and_numeric_repair():
    from bookrecon.content.decoder import WordSlot
    from bookrecon.content.inline_visual import (
        detect_line_underlines,
        format_text_with_explicit_gaps,
        inject_wavy_underlines_into_text,
    )
    from bookrecon.tex.feedback import _repair_suspicious_ocr_tokens
    from bookrecon.tex.semantic import SemanticBlock, SemanticBook, SemanticPage

    # 1. Synthetic wavy underline directly under "绝对值函数"
    pitch = 40.0
    ink = np.zeros((160, 560), dtype=np.float32)
    chars = list("这函数称为绝对值函数。")
    words = [
        WordSlot(char=ch, conf=0.99, x0=20 + i * 40, y0=40, x1=56 + i * 40, y1=80)
        for i, ch in enumerate(chars)
    ]
    # Draw crisp sinusoidal wave under chars 5..9 ("绝对值函数", x in 220..416, y around 86 +- 2.2)
    for x in range(220, 418):
        y = round(87.0 + 2.2 * float(np.sin((x - 220) * 2.0 * np.pi / 22.0)))
        ink[y - 1 : y + 2, x] = 0.95

    spans = detect_line_underlines(ink, words, body_pitch_px=pitch, next_line_y0_px=130.0)
    assert len(spans) == 1
    assert spans[0].kind == "uwave"
    assert spans[0].phrase == "绝对值函数"

    injected = inject_wavy_underlines_into_text("这函数称为绝对值函数。", spans)
    assert injected == r"这函数称为\uwave{绝对值函数}。"

    # 2. Explicit wide gap re-insertion
    gapped = format_text_with_explicit_gaps("表2-21940—1949", [(4, 14.0)], min_gap_bp=6.5)
    assert gapped == "表2-2  1940—1949"

    # 3. Proportional table column widths
    grid = parse_otsl_table("<fcel>年份<fcel>人口数<fcel>增长率<nl><fcel>2008<fcel>6708<fcel>1.16<nl>")
    tex_prop = render_table_latex(grid, "open_sides", col_widths=[0.20, 0.50, 0.30])
    assert r"\hsize=1.500\hsize" in tex_prop

    # 4. Numeric OCR glitch repair outside math (preserves $I_1$ inside math!)
    sb = SemanticBook(
        pages=[
            SemanticPage(
                page_number=1,
                blocks=[SemanticBlock(kind="paragraph", text="贫农 I67I 名，且满足 $I_1 = 2$。")],
            )
        ]
    )
    fixed_sb, n_fix = _repair_suspicious_ocr_tokens(sb)
    assert n_fix == 1
    assert fixed_sb.pages[0].blocks[0].text == "贫农 1671 名，且满足 $I_1 = 2$。"


def test_2d_row_banding_offline_grid_and_equation_tag():
    from bookrecon.program import (
        BookProgram,
        BookSpecV2,
        DegradationParams,
        GridSpec,
        LeadingRule,
        SizeCode,
        StyleV2,
    )
    from bookrecon.tex.emitter import emit_book_tex
    from bookrecon.tex.semantic import extract_semantic_book
    from bookrecon.tex.template import BookTemplate

    spec = BookSpecV2(
        scale_pt_per_px=0.24,
        estimated_dpi=300.0,
        grid=GridSpec(
            n_chars=36,
            m_lines=30,
            leading_rule=LeadingRule(name="16pt", kind="half_pt", leading_pt=16.0),
        ),
        styles={
            "body": StyleV2(
                role="body",
                size=SizeCode(name="5号", size_pt=10.5, system="hao"),
            )
        },
        margins_odd_pt=(50.0, 400.0),
        margins_even_pt=(50.0, 400.0),
    )
    # Deliberately give right-column item `(2)` a slightly smaller y (234.4) than left `(1)` (235.2)
    # to prove 2D row-banded sorting prevents column inversion AND builds `grid_row` + `\tag{3-2}` offline!
    prog = BookProgram(
        source_sha256="0" * 64,
        spec=spec,
        degradation=DegradationParams(sigma_px=0.8, delta_px=0.15, ink_level=20.0, paper_level=245.0, noise_sigma=3.0),
        content={
            "pages": [
                {
                    "page_number": 1,
                    "width_bp": 450.0,
                    "height_bp": 620.0,
                    "rules": [],
                    "nontext_blocks": [],
                    "lines": [
                        {
                            "line_index": 0,
                            "style_id": "body",
                            "text": r"$$\int u\,dv = uv - \int v\,du$$",
                            "x_bp": 120.0,
                            "baseline_y_bp": 120.0,
                            "width_bp": 180.0,
                            "source_bbox_bp": [120.0, 108.0, 300.0, 128.0],
                        },
                        {
                            "line_index": 1,
                            "style_id": "body",
                            "text": "(3-2)",
                            "x_bp": 365.0,
                            "baseline_y_bp": 119.5,
                            "width_bp": 32.0,
                            "source_bbox_bp": [365.0, 110.0, 397.0, 124.0],
                        },
                        {
                            "line_index": 2,
                            "style_id": "small_body",
                            "text": "1. 写出下列数列的前五项：",
                            "x_bp": 68.0,
                            "baseline_y_bp": 190.0,
                            "width_bp": 140.0,
                            "source_bbox_bp": [68.0, 180.0, 208.0, 193.0],
                        },
                        {
                            "line_index": 3,
                            "style_id": "small_body",
                            "text": "$$(2)\\ x_n = \\frac{1}{n^2}$$",
                            "x_bp": 230.0,
                            "baseline_y_bp": 234.4,
                            "width_bp": 120.0,
                            "source_bbox_bp": [230.0, 220.0, 350.0, 244.0],
                        },
                        {
                            "line_index": 4,
                            "style_id": "small_body",
                            "text": "$$(1)\\ x_n = \\frac{1}{n}$$",
                            "x_bp": 68.0,
                            "baseline_y_bp": 235.2,
                            "width_bp": 120.0,
                            "source_bbox_bp": [68.0, 221.0, 188.0, 245.0],
                        },
                    ],
                }
            ]
        },
    )
    tmpl = BookTemplate(
        trim_width_bp=450.0,
        trim_height_bp=620.0,
        margin_inner_bp=50.0,
        margin_outer_bp=50.0,
        margin_top_bp=60.0,
        margin_bottom_bp=60.0,
        body_font_path="/System/Library/Fonts/Supplemental/Songti.ttc",
        latin_font_path="/System/Library/Fonts/Supplemental/Songti.ttc",
        math_font_path="/System/Library/Fonts/Supplemental/Songti.ttc",
        body_size_pt=10.5,
        body_leading_pt=16.0,
        heading_size_pt=12.0,
    )

    sem = extract_semantic_book(prog, tmpl)
    blks = sem.pages[0].blocks
    assert blks[0].kind == "display_math"
    assert r"\tag{3-2}" in blks[0].text
    assert blks[1].kind == "paragraph" and blks[1].level_id == "small_body"
    assert blks[2].kind == "grid_row" and blks[2].level_id == "small_body"
    # Left item (1) MUST precede right item (2) despite slight y-jitter!
    assert "(1)" in blks[2].columns[0]
    assert "(2)" in blks[2].columns[1]

    tex = emit_book_tex(sem, tmpl, page_sync=False)
    assert r"\tag{3-2}" in tex
    assert r"\begin{bookgrid}" in tex
    assert tex.index("(1)") < tex.index("(2)")


def test_table_col_alignment_weight_prior_and_visual_metrics():
    from bookrecon.glyphs.retrieve import CandidateFont, prose_weight_penalty
    from bookrecon.nontext.reconstruct import _estimate_table_col_geometry
    from bookrecon.tex.feedback import evaluate_page_pair

    # 1. Prose weight prior penalizes Bold over Regular without affecting headings
    reg = CandidateFont(
        font_id="STSong-Reg", family="Songti SC", subfamily="Regular", postscript_name="STSongti-SC-Regular", path="/tmp/a.ttc", sha256="0"
    )
    bold = CandidateFont(
        font_id="STSong-Bold", family="Songti SC", subfamily="Bold", postscript_name="STSongti-SC-Bold", path="/tmp/a.ttc", sha256="0"
    )
    assert prose_weight_penalty(reg) == 0.0
    assert prose_weight_penalty(bold) > 0.025

    # 2. Table per-column alignment detection (col 0 left, col 1 center, col 2 right)
    tbl = np.full((220, 600), 250, dtype=np.uint8)
    for y in (10, 60, 110, 160, 210):
        cv2.line(tbl, (10, y), (590, y), 20, 2)
    for x in (10, 210, 400, 590):
        cv2.line(tbl, (x, 10), (x, 210), 20, 2)
    for ry in (80, 130, 180):
        cv2.rectangle(tbl, (22, ry - 8), (80, ry + 8), 20, -1)       # col 0: left-aligned
        cv2.rectangle(tbl, (275, ry - 8), (335, ry + 8), 20, -1)     # col 1: centered
        cv2.rectangle(tbl, (520, ry - 8), (578, ry + 8), 20, -1)     # col 2: right-aligned
    widths, aligns = _estimate_table_col_geometry(tbl, 3)
    assert widths is not None and len(widths) == 3
    assert aligns == ["l", "c", "r"]
    grid = parse_otsl_table("<fcel>项目<fcel>类别<fcel>金额<nl><fcel>A<fcel>B<fcel>100<nl>")
    tex = render_table_latex(grid, "full_grid", col_alignments=aligns)
    assert "|L|Y|R|" in tex

    # 3. Visual metrics: identical synthetic text-line page yields leading_ratio ~ 1.0, ink_mass_ratio ~ 1.0
    pg = np.full((600, 420), 250, dtype=np.uint8)
    for y in range(80, 520, 28):
        cv2.rectangle(pg, (50, y), (370, y + 10), 25, -1)
    score, _hm = evaluate_page_pair(pg, pg, page_number=1)
    assert abs(score.leading_ratio - 1.0) < 0.05
    assert abs(score.ink_mass_ratio - 1.0) < 0.05
    assert score.worst_band_corr > 0.95


